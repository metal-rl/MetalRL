"""Unit tests for Terminal-Bench 4.1 (Harbor) compatibility and persistent shell sessions."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest

from metalrl.config import EnvConfig, TrainConfig
from metalrl.env.terminal_bench import (
    CommandResult,
    ContainerSandbox,
    LocalSubprocessSandbox,
    TerminalBenchEnvironment,
    _build_resource_run_flags,
    load_terminal_bench_task,
)


def test_load_terminal_bench_4_1_harbor_spec(tmp_path: Path) -> None:
    task_dir = tmp_path / "tb41_science_task"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "solution").mkdir(parents=True)

    (task_dir / "task.toml").write_text(
        'schema_version = "1.4"\n'
        'artifacts = ["/app/output.json", "/app/model.pt"]\n'
        "\n"
        "[agent]\n"
        "timeout_sec = 900\n"
        "\n"
        "[environment]\n"
        'docker_image = "python:3.12-slim"\n'
        'workdir = "/app"\n'
        "cpus = 4\n"
        'memory = "4G"\n'
        "storage_mb = 8192\n"
        "gpus = 1\n"
        "allow_internet = false\n"
        "build_timeout_sec = 450\n"
        "\n"
        "[environment.env]\n"
        'OMP_NUM_THREADS = "4"\n'
        "\n"
        "[verifier]\n"
        "timeout_sec = 180\n"
        'environment_mode = "separate"\n'
        "\n"
        "[verifier.env]\n"
        'STRICT_MODE = "1"\n',
        encoding="utf-8",
    )
    (task_dir / "instruction.md").write_text(
        "Produce /app/output.json and /app/model.pt.\n", encoding="utf-8"
    )
    (task_dir / "environment" / "Dockerfile").write_text(
        "FROM python:3.12-slim\nWORKDIR /app\n", encoding="utf-8"
    )
    (task_dir / "tests" / "Dockerfile").write_text(
        "FROM python:3.12-slim\nRUN mkdir -p /app\nCOPY . /tests/\n", encoding="utf-8"
    )
    (task_dir / "tests" / "test.sh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    (task_dir / "solution" / "solve.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")

    task = load_terminal_bench_task(task_dir)
    assert task.task_id == "tb41_science_task"
    assert task.agent_timeout_seconds == 900.0
    assert task.test_timeout_seconds == 180.0
    assert task.build_timeout_seconds == 450.0
    assert task.workdir == "/app"
    assert task.verifier_mode == "separate"
    assert task.verifier_dockerfile == (task_dir / "tests" / "Dockerfile").resolve()
    assert task.solution_script == (task_dir / "solution" / "solve.sh").resolve()
    assert task.artifacts == ("/app/output.json", "/app/model.pt")
    assert task.cpus == 4.0
    assert task.memory_mb == 4096
    assert task.storage_mb == 8192
    assert task.gpus == 1
    assert task.allow_internet is False
    assert task.env_vars == {"OMP_NUM_THREADS": "4"}
    assert task.verifier_env == {"STRICT_MODE": "1"}

    flags = _build_resource_run_flags(task)
    assert flags == (
        "--cpus",
        "4",
        "--memory",
        "4096m",
        "--network",
        "none",
        "--gpus",
        "1",
        "-e",
        "OMP_NUM_THREADS=4",
    )


def test_local_separate_verifier_isolates_artifacts_and_parses_reward_json(tmp_path: Path) -> None:
    task_dir = tmp_path / "tb41_separate_local"
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "task.toml").write_text(
        'artifacts = ["/app/result.json"]\n'
        "[environment]\n"
        'workdir = "/app"\n'
        "[verifier]\n"
        'environment_mode = "separate"\n'
        "[verifier.env]\n"
        'EXPECTED_TAG = "ok"\n',
        encoding="utf-8",
    )
    (task_dir / "instruction.md").write_text("Write result.json.\n", encoding="utf-8")
    (task_dir / "tests" / "test.sh").write_text(
        "#!/usr/bin/env bash\n"
        "set -e\n"
        'test "$EXPECTED_TAG" = "ok"\n'
        # Side-effect file from agent workspace MUST NOT leak into separate verifier!
        'if [ -f "secret_leak.txt" ]; then echo \'{"reward": 0.0}\' > "$VERIFIER_LOGS_DIR/reward.json"; exit 1; fi\n'
        'if [ -f "result.json" ] && grep -q "42" result.json; then\n'
        '  echo \'{"reward": 0.75}\' > "$VERIFIER_LOGS_DIR/reward.json"\n'
        "else\n"
        '  echo \'{"reward": 0.0}\' > "$VERIFIER_LOGS_DIR/reward.json"\n'
        "fi\n",
        encoding="utf-8",
    )

    task = load_terminal_bench_task(task_dir)
    sb = LocalSubprocessSandbox(task)
    try:
        sb.start()
        sb.exec('echo "should_not_leak" > secret_leak.txt')
        assert sb.verify(task) == 0.0
        sb.exec('echo \'{"ans": 42}\' > result.json')
        assert sb.verify(task) == 0.75
    finally:
        sb.close()


def test_container_sandbox_separate_verifier_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_dir = tmp_path / "tb41_sep_container"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "task.toml").write_text(
        'artifacts = ["/app/answer.txt"]\n'
        "[environment]\n"
        'workdir = "/app"\n'
        "cpus = 2\n"
        'memory = "2G"\n'
        "allow_internet = false\n"
        "[verifier]\n"
        'environment_mode = "separate"\n'
        "[verifier.env]\n"
        'GRADE_TOKEN = "abc"\n',
        encoding="utf-8",
    )
    (task_dir / "instruction.md").write_text("Write /app/answer.txt\n", encoding="utf-8")
    (task_dir / "environment" / "Dockerfile").write_text("FROM alpine\n", encoding="utf-8")
    (task_dir / "tests" / "Dockerfile").write_text(
        "FROM alpine\nRUN mkdir -p /app\nCOPY . /tests/\n", encoding="utf-8"
    )
    (task_dir / "tests" / "test.sh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")

    task = load_terminal_bench_task(task_dir)
    calls: list[list[str]] = []

    def fake_run(
        cmd: list[str],
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        timeout: float = 30.0,
    ) -> CommandResult:
        del cwd, env, timeout
        calls.append(list(cmd))
        sub = cmd[1]
        if sub == "build":
            return CommandResult(exit_code=0, stdout="ok", stderr="")
        if sub == "run":
            is_verifier = any("verifier" in tok for tok in cmd)
            return CommandResult(
                exit_code=0,
                stdout="verifier_cid_999\n" if is_verifier else "agent_cid_111\n",
                stderr="",
            )
        if sub == "cp":
            # Simulate copying artifact out of agent container onto host staging path
            if cmd[2].startswith("agent_cid_111:"):
                dst = Path(cmd[3])
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text("42\n", encoding="utf-8")
            return CommandResult(exit_code=0, stdout="", stderr="")
        if sub == "exec":
            cmd_str = cmd[-1]
            if "reward.txt" in cmd_str:
                return CommandResult(exit_code=0, stdout="", stderr="")
            if "reward.json" in cmd_str:
                return CommandResult(exit_code=0, stdout='{"reward": 0.9}\n', stderr="")
            return CommandResult(exit_code=0, stdout="passed\n", stderr="")
        return CommandResult(exit_code=0, stdout="", stderr="")

    removed: list[str] = []

    def fake_subprocess_run(cmd: list[str], **kwargs: Any) -> Any:
        del kwargs
        if len(cmd) >= 4 and cmd[1] == "rm":
            removed.append(cmd[3])
            calls.append(list(cmd))

        class _R:
            returncode = 0

        return _R()

    monkeypatch.setattr("metalrl.env.terminal_bench._run_subprocess_group", fake_run)
    monkeypatch.setattr("metalrl.env.terminal_bench.subprocess.run", fake_subprocess_run)

    sb = ContainerSandbox(task, runtime="podman")
    sb.start()
    # Agent run must receive resource limits from task.toml
    agent_run = next(c for c in calls if c[:2] == ["podman", "run"])
    assert "--cpus" in agent_run and "2" in agent_run
    assert "--memory" in agent_run and "2048m" in agent_run
    assert "--network" in agent_run and "none" in agent_run

    reward = sb.verify(task, timeout=60.0)
    assert reward == 0.9

    # Verify strict Harbor 4.1 order: copy out -> remove agent -> build & run verifier -> copy in -> exec test -> remove verifier
    cp_out_idx = next(i for i, c in enumerate(calls) if c[:2] == ["podman", "cp"] and "agent_cid_111:/app/answer.txt" in c[2])
    rm_agent_idx = next(i for i, c in enumerate(calls) if c[:2] == ["podman", "rm"] and "agent_cid_111" in c)
    verifier_run_idx = next(i for i, c in enumerate(calls) if c[:2] == ["podman", "run"] and any("verifier" in tok for tok in c))
    cp_in_idx = next(i for i, c in enumerate(calls) if c[:2] == ["podman", "cp"] and "verifier_cid_999:/app/answer.txt" in c[3])
    test_exec_idx = next(i for i, c in enumerate(calls) if c[:2] == ["podman", "exec"] and "verifier_cid_999" in c and "test.sh" in c[-1])
    rm_verifier_idx = next(i for i, c in enumerate(calls) if c[:2] == ["podman", "rm"] and "verifier_cid_999" in c)

    assert cp_out_idx < rm_agent_idx < verifier_run_idx < cp_in_idx < test_exec_idx < rm_verifier_idx
    assert "-e" in calls[test_exec_idx] and "GRADE_TOKEN=abc" in calls[test_exec_idx]
    assert removed == ["agent_cid_111", "verifier_cid_999"]
    sb.close()


def test_persistent_shell_preserves_state_and_recovers_from_timeout(tmp_path: Path) -> None:
    task_dir = tmp_path / "tb_persist"
    task_dir.mkdir()
    (task_dir / "instruction.md").write_text("Test persistent shell.\n", encoding="utf-8")
    task = load_terminal_bench_task(task_dir)

    sb = LocalSubprocessSandbox(task, persistent_shell=True)
    try:
        sb.start()
        r1 = sb.exec("mkdir -p sub/dir && cd sub/dir && export MY_VAR=hello_tb41")
        assert r1.exit_code == 0 and not r1.timed_out

        # CWD and exported env var must persist into the next turn!
        r2 = sb.exec("pwd && echo $MY_VAR && echo err_msg >&2")
        assert r2.exit_code == 0
        assert r2.stdout.strip().endswith("sub/dir\nhello_tb41")
        assert "err_msg" in r2.stderr

        # Non-zero exit code must be captured accurately without killing the shell
        r3 = sb.exec("false")
        assert r3.exit_code == 1 and not r3.timed_out

        # Timeout must terminate the hung command and auto-respawn on the next turn
        t0 = time.perf_counter()
        r4 = sb.exec("sleep 5", timeout=0.25)
        assert r4.timed_out is True and r4.exit_code == 124
        assert time.perf_counter() - t0 < 2.0

        r5 = sb.exec("test -d sub/dir && echo recovered")
        assert r5.exit_code == 0 and r5.stdout.strip() == "recovered"
    finally:
        sb.close()


def test_env_config_persistent_shell_roundtrip(tmp_path: Path) -> None:
    cfg = TrainConfig(
        env=EnvConfig(
            env_type="terminal_bench",
            runtime="local",
            persistent_shell=True,
        )
    )
    out = tmp_path / "cfg.json"
    cfg.to_file(out)
    loaded = TrainConfig.from_file(out)
    assert loaded.env.persistent_shell is True

    # Environment factory wires persistent_shell into LocalSubprocessSandbox
    env = TerminalBenchEnvironment(loaded.env)
    task_dir = tmp_path / "t"
    task_dir.mkdir()
    (task_dir / "instruction.md").write_text("hi\n", encoding="utf-8")
    task = load_terminal_bench_task(task_dir)
    sb = env._make_sandbox(task)
    assert isinstance(sb, LocalSubprocessSandbox) and sb.persistent_shell is True
