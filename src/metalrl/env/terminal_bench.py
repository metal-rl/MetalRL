"""Terminal-Bench (1.0, 2.0, & 4.1/Harbor) task loader, sandbox runtimes, and RL Environment."""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import queue
import re
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import uuid
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from metalrl.config import EnvConfig
from metalrl.env.base import (
    ActionParser,
    BashTagActionParser,
    Environment,
    EnvSession,
    StepResult,
)
from metalrl.types import PromptItem

DEFAULT_TERMINAL_SYSTEM_PROMPT = (
    "You are an autonomous terminal agent solving tasks inside a Unix workspace.\n"
    "On each turn, execute ONE shell command wrapped in <bash>...</bash> tags.\n"
    "After you observe the command output, continue running commands until the task is complete.\n"
    "When you have verified the solution is complete, respond with <done>summary</done>."
)


@dataclass(slots=True)
class TerminalBenchTask:
    """Self-contained Terminal-Bench task specification (TB 1.0, 2.0, and 4.1/Harbor)."""

    task_id: str
    instruction: str
    task_dir: Path | None = None
    dockerfile: Path | None = None
    docker_compose: Path | None = None
    test_script: Path | None = None
    tests_dir: Path | None = None
    solution_script: Path | None = None
    setup_script: str | None = None
    verify_script: str | None = None
    base_image: str | None = None
    workdir: str = "/workspace"
    agent_timeout_seconds: float = 600.0
    test_timeout_seconds: float = 120.0
    build_timeout_seconds: float = 300.0
    verifier_mode: Literal["shared", "separate"] = "shared"
    verifier_dockerfile: Path | None = None
    verifier_image: str | None = None
    verifier_env: dict[str, str] = field(default_factory=dict)
    artifacts: tuple[str, ...] = ()
    cpus: float | None = None
    memory_mb: int | None = None
    storage_mb: int | None = None
    gpus: int | None = None
    allow_internet: bool | None = None
    env_vars: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


_MEM_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kmgt]i?b?)?\s*$", re.I)


def _parse_memory_mb(raw: Any) -> int | None:
    """Parse Harbor memory specs like `4096`, `'4G'`, `'2048m'`, `'512MiB'` into integer MB."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return max(1, int(raw))
    m = _MEM_RE.match(str(raw))
    if m is None:
        return None
    val = float(m.group(1))
    unit = (m.group(2) or "m").lower()
    if unit.startswith("t"):
        return max(1, int(val * 1024 * 1024))
    if unit.startswith("g"):
        return max(1, int(val * 1024))
    if unit.startswith("k"):
        return max(1, int(val / 1024))
    return max(1, int(val))


def _coerce_str_dict(raw: Any) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v) for k, v in raw.items() if v is not None}


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Minimal fallback parser for flat/multiline `task.yaml` when PyYAML is unavailable."""
    try:
        import yaml

        loaded = yaml.safe_load(text)
        if isinstance(loaded, dict):
            return loaded
    except ImportError:
        pass

    result: dict[str, Any] = {}
    lines = text.splitlines()
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if not line.strip() or line.lstrip().startswith("#") or ":" not in line:
            idx += 1
            continue
        key, raw_val = line.split(":", 1)
        key = key.strip()
        val = raw_val.strip()
        if val in ("|", "|-", ">", ">-"):
            block_lines: list[str] = []
            idx += 1
            indent: int | None = None
            while idx < len(lines):
                nxt = lines[idx]
                if nxt.strip() == "":
                    block_lines.append("")
                    idx += 1
                    continue
                cur_indent = len(nxt) - len(nxt.lstrip(" "))
                if indent is None:
                    if cur_indent == 0:
                        break
                    indent = cur_indent
                if cur_indent < indent:
                    break
                block_lines.append(nxt[indent:])
                idx += 1
            result[key] = "\n".join(block_lines).strip()
            continue
        if (val.startswith('"') and val.endswith('"')) or (
            val.startswith("'") and val.endswith("'")
        ):
            val = val[1:-1]
        result[key] = val
        idx += 1
    return result


def load_terminal_bench_task(task_dir: str | Path) -> TerminalBenchTask:
    """Load a Terminal-Bench 1.0 (`task.yaml`), 2.0, or 4.1/Harbor (`task.toml`) directory."""
    root = Path(task_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Terminal-Bench task directory not found: {root}")

    meta: dict[str, Any] = {}
    instruction = ""
    agent_timeout = 600.0
    test_timeout = 120.0
    build_timeout = 300.0
    base_image: str | None = None
    workdir = "/workspace"
    verifier_mode: Literal["shared", "separate"] = "shared"
    verifier_image: str | None = None
    verifier_env: dict[str, str] = {}
    artifacts: tuple[str, ...] = ()
    cpus: float | None = None
    memory_mb: int | None = None
    storage_mb: int | None = None
    gpus: int | None = None
    allow_internet: bool | None = None
    env_vars: dict[str, str] = {}

    task_toml = root / "task.toml"
    task_yaml = root / "task.yaml"
    if task_toml.exists():
        meta = tomllib.loads(task_toml.read_text(encoding="utf-8"))
        agent_cfg = meta.get("agent", {}) if isinstance(meta.get("agent"), dict) else {}
        verifier_cfg = meta.get("verifier", {}) if isinstance(meta.get("verifier"), dict) else {}
        env_cfg = meta.get("environment", {}) if isinstance(meta.get("environment"), dict) else {}
        agent_timeout = float(agent_cfg.get("timeout_sec", meta.get("agent_timeout_sec", 600.0)))
        test_timeout = float(verifier_cfg.get("timeout_sec", meta.get("test_timeout_sec", 120.0)))
        build_timeout = float(env_cfg.get("build_timeout_sec", 300.0))
        if env_cfg.get("docker_image"):
            base_image = str(env_cfg["docker_image"])
        if env_cfg.get("workdir"):
            workdir = str(env_cfg["workdir"])
        if env_cfg.get("cpus") is not None:
            cpus = float(env_cfg["cpus"])
        if env_cfg.get("memory_mb") is not None:
            memory_mb = _parse_memory_mb(env_cfg["memory_mb"])
        elif env_cfg.get("memory") is not None:
            memory_mb = _parse_memory_mb(env_cfg["memory"])
        if env_cfg.get("storage_mb") is not None:
            storage_mb = _parse_memory_mb(env_cfg["storage_mb"])
        if env_cfg.get("gpus") is not None:
            gpus = int(env_cfg["gpus"])
        if env_cfg.get("allow_internet") is not None:
            allow_internet = bool(env_cfg["allow_internet"])
        env_vars = _coerce_str_dict(env_cfg.get("env"))

        raw_vmode = str(verifier_cfg.get("environment_mode", "shared")).strip().lower()
        if raw_vmode == "separate":
            verifier_mode = "separate"
        if verifier_cfg.get("docker_image"):
            verifier_image = str(verifier_cfg["docker_image"])
        verifier_env = _coerce_str_dict(verifier_cfg.get("env"))

        raw_artifacts = meta.get("artifacts")
        if raw_artifacts is None:
            raw_artifacts = verifier_cfg.get("artifacts")
        if isinstance(raw_artifacts, list):
            artifacts = tuple(str(a) for a in raw_artifacts if str(a).strip())
        elif isinstance(raw_artifacts, str) and raw_artifacts.strip():
            artifacts = (raw_artifacts.strip(),)

        instruction = str(meta.get("instruction", "")).strip()
    elif task_yaml.exists():
        meta = _parse_simple_yaml(task_yaml.read_text(encoding="utf-8"))
        instruction = str(meta.get("instruction", "")).strip()
        if meta.get("max_agent_timeout_sec") is not None:
            agent_timeout = float(meta["max_agent_timeout_sec"])
        if meta.get("max_test_timeout_sec") is not None:
            test_timeout = float(meta["max_test_timeout_sec"])
        if meta.get("base_image"):
            base_image = str(meta["base_image"])
        if meta.get("workdir"):
            workdir = str(meta["workdir"])

    instr_md = root / "instruction.md"
    if not instruction and instr_md.exists():
        instruction = instr_md.read_text(encoding="utf-8").strip()

    if not instruction:
        raise ValueError(
            f"No instruction found in {root} (expected task.yaml, task.toml, or instruction.md)"
        )

    dockerfile: Path | None = None
    for cand in (root / "environment" / "Dockerfile", root / "Dockerfile"):
        if cand.exists():
            dockerfile = cand
            break

    docker_compose: Path | None = None
    for cand in (
        root / "environment" / "docker-compose.yaml",
        root / "docker-compose.yaml",
        root / "docker-compose.yml",
    ):
        if cand.exists():
            docker_compose = cand
            break

    tests_dir = root / "tests" if (root / "tests").is_dir() else None
    test_script: Path | None = None
    for cand in (root / "tests" / "test.sh", root / "run-tests.sh", root / "test.sh"):
        if cand.exists():
            test_script = cand
            break

    verifier_dockerfile: Path | None = None
    for cand in (root / "tests" / "Dockerfile", root / "verifier" / "Dockerfile"):
        if cand.exists():
            verifier_dockerfile = cand
            break

    solution_script: Path | None = None
    for cand in (root / "solution" / "solve.sh", root / "solution.sh"):
        if cand.exists():
            solution_script = cand
            break

    return TerminalBenchTask(
        task_id=str(meta.get("task_id") or root.name),
        instruction=instruction,
        task_dir=root,
        dockerfile=dockerfile,
        docker_compose=docker_compose,
        test_script=test_script,
        tests_dir=tests_dir,
        solution_script=solution_script,
        base_image=base_image,
        workdir=workdir,
        agent_timeout_seconds=agent_timeout,
        test_timeout_seconds=test_timeout,
        build_timeout_seconds=build_timeout,
        verifier_mode=verifier_mode,
        verifier_dockerfile=verifier_dockerfile,
        verifier_image=verifier_image,
        verifier_env=verifier_env,
        artifacts=artifacts,
        cpus=cpus,
        memory_mb=memory_mb,
        storage_mb=storage_mb,
        gpus=gpus,
        allow_internet=allow_internet,
        env_vars=env_vars,
        metadata=meta,
    )


def load_terminal_bench_tasks(
    tasks_dir: str | Path,
    *,
    task_ids: Sequence[str] = (),
    limit: int | None = None,
) -> list[TerminalBenchTask]:
    """Discover and load Terminal-Bench tasks under `tasks_dir`."""
    root = Path(tasks_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Terminal-Bench tasks directory not found: {root}")

    wanted = set(task_ids)
    # Support passing either a parent directory of task folders or a single task folder directly.
    candidates: list[Path]
    if any((root / marker).exists() for marker in ("task.yaml", "task.toml", "instruction.md")):
        candidates = [root]
    else:
        candidates = sorted(
            p
            for p in root.iterdir()
            if p.is_dir()
            and any((p / m).exists() for m in ("task.yaml", "task.toml", "instruction.md"))
        )

    tasks: list[TerminalBenchTask] = []
    for cand in candidates:
        task = load_terminal_bench_task(cand)
        if wanted and task.task_id not in wanted and cand.name not in wanted:
            continue
        tasks.append(task)
        if limit is not None and len(tasks) >= limit:
            break
    return tasks


def builtin_terminal_bench_tasks() -> list[TerminalBenchTask]:
    """Return built-in lightweight shell tasks runnable in local or container sandboxes."""
    return [
        TerminalBenchTask(
            task_id="tb_fix_json_config",
            instruction=(
                "The file `config.json` in the current workspace has invalid JSON syntax and is "
                "missing the required key `\"mode\": \"production\"`. Fix `config.json` so it is "
                "valid JSON preserving existing keys (`port`, `workers`) and adding "
                "`\"mode\": \"production\"`."
            ),
            setup_script=(
                "cat <<'EOF' > config.json\n"
                "{\n"
                '  "port": 8080,\n'
                '  "workers": 4,\n'
                "}\n"
                "EOF\n"
            ),
            verify_script=(
                "${PYTHON_BIN:-python3} -c \""
                "import json; d = json.load(open('config.json')); "
                "assert d['port'] == 8080 and d['workers'] == 4 and d['mode'] == 'production'"
                "\""
            ),
            base_image="python:3.12-slim",
        ),
        TerminalBenchTask(
            task_id="tb_log_error_count",
            instruction=(
                "Inspect all `.log` files under `logs/`. Count the number of UNIQUE request IDs "
                "(formatted as `req=<id>`) that appear on lines containing `LEVEL=ERROR`, and "
                "write only that integer to `answer.txt`."
            ),
            setup_script=(
                "mkdir -p logs/api logs/worker\n"
                "cat <<'EOF' > logs/api/app.log\n"
                "2026-01-01 LEVEL=INFO req=r1 ok\n"
                "2026-01-01 LEVEL=ERROR req=r2 timeout\n"
                "2026-01-01 LEVEL=ERROR req=r2 retry_failed\n"
                "2026-01-01 LEVEL=ERROR req=r5 bad_gateway\n"
                "EOF\n"
                "cat <<'EOF' > logs/worker/jobs.log\n"
                "2026-01-01 LEVEL=WARN req=r3 slow\n"
                "2026-01-01 LEVEL=ERROR req=r9 oom\n"
                "2026-01-01 LEVEL=ERROR req=r5 duplicate\n"
                "EOF\n"
            ),
            verify_script=(
                "${PYTHON_BIN:-python3} -c \""
                "assert open('answer.txt').read().strip() == '3'"
                "\""
            ),
            base_image="python:3.12-slim",
        ),
        TerminalBenchTask(
            task_id="tb_fix_python_bug",
            instruction=(
                "Fix the bug in `stats.py` so `moving_average(values, window)` returns a list of "
                "floats representing the sliding window mean for every complete window of size "
                "`window` (raising `ValueError` if `window <= 0`). Do not rename the function."
            ),
            setup_script=(
                "cat <<'EOF' > stats.py\n"
                "def moving_average(values, window):\n"
                "    if window <= 0:\n"
                "        raise ValueError('window must be positive')\n"
                "    out = []\n"
                "    for i in range(len(values) - window):\n"
                "        out.append(sum(values[i : i + window]) / (window + 1))\n"
                "    return out\n"
                "EOF\n"
            ),
            verify_script=(
                "${PYTHON_BIN:-python3} -c \""
                "import stats; "
                "res = stats.moving_average([2, 4, 6, 8], 2); "
                "assert res == [3.0, 5.0, 7.0], res; "
                "assert stats.moving_average([10], 1) == [10.0]; "
                "assert stats.moving_average([1, 2], 3) == []"
                "\""
            ),
            base_image="python:3.12-slim",
        ),
        TerminalBenchTask(
            task_id="tb_csv_aggregate",
            instruction=(
                "Read `sales.csv` (columns: `category,qty,price`) and write `summary.json` "
                "mapping each category to its total integer revenue (`sum(qty * price)`)."
            ),
            setup_script=(
                "cat <<'EOF' > sales.csv\n"
                "category,qty,price\n"
                "books,2,15\n"
                "pens,5,3\n"
                "books,1,20\n"
                "pens,2,3\n"
                "EOF\n"
            ),
            verify_script=(
                "${PYTHON_BIN:-python3} -c \""
                "import json; d = json.load(open('summary.json')); "
                "assert d == {'books': 50, 'pens': 21}, d"
                "\""
            ),
            base_image="python:3.12-slim",
        ),
    ]


def format_terminal_bench_prompt(
    task: TerminalBenchTask,
    tokenizer: Any,
    *,
    system_prompt: str = DEFAULT_TERMINAL_SYSTEM_PROMPT,
    template_kwargs: dict[str, Any] | None = None,
) -> tuple[str, list[int]]:
    """Format a Terminal-Bench task into prompt text and token IDs."""
    user_content = f"Task ({task.task_id}):\n{task.instruction}"
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        kwargs = dict(template_kwargs or {})
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                **kwargs,
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        try:
            token_ids = tokenizer.encode(rendered, add_special_tokens=False)
        except TypeError:
            token_ids = tokenizer.encode(rendered)
        return rendered, [int(x) for x in token_ids]

    rendered = f"{system_prompt}\n\n{user_content}\n"
    try:
        token_ids = tokenizer.encode(rendered, add_special_tokens=False)
    except TypeError:
        token_ids = tokenizer.encode(rendered)
    return rendered, [int(x) for x in token_ids]


def tasks_to_prompts(
    tasks: Sequence[TerminalBenchTask],
    tokenizer: Any,
    *,
    system_prompt: str = DEFAULT_TERMINAL_SYSTEM_PROMPT,
    template_kwargs: dict[str, Any] | None = None,
) -> list[PromptItem]:
    """Convert Terminal-Bench tasks into `PromptItem` entries for `RLVRTrainer`."""
    prompts: list[PromptItem] = []
    for task in tasks:
        text, token_ids = format_terminal_bench_prompt(
            task,
            tokenizer,
            system_prompt=system_prompt,
            template_kwargs=template_kwargs,
        )
        prompts.append(
            PromptItem(
                prompt_id=task.task_id,
                prompt_text=text,
                prompt_tokens=token_ids,
                ground_truth=task,
                metadata={"task": task},
            )
        )
    return prompts


@dataclass(slots=True)
class CommandResult:
    """Output of one shell command executed inside a sandbox."""

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False

    def format_for_agent(self) -> str:
        parts: list[str] = []
        if self.timed_out:
            parts.append("[COMMAND TIMED OUT]")
        parts.append(f"exit_code: {self.exit_code}")
        if self.stdout:
            parts.append(f"stdout:\n{self.stdout.rstrip()}")
        if self.stderr:
            parts.append(f"stderr:\n{self.stderr.rstrip()}")
        if not self.stdout and not self.stderr:
            parts.append("(no output)")
        return "\n".join(parts)


class Sandbox(ABC):
    """Isolated command execution and verification sandbox for one episode."""

    @abstractmethod
    def start(self) -> None:
        """Provision the sandbox and run task setup."""

    @abstractmethod
    def exec(self, command: str, *, timeout: float = 30.0) -> CommandResult:
        """Execute a shell command inside the sandbox."""

    @abstractmethod
    def verify(self, task: TerminalBenchTask, *, timeout: float = 120.0) -> float:
        """Inject and execute the task's grading tests and return scalar reward."""

    @abstractmethod
    def close(self) -> None:
        """Tear down and clean up all sandbox state (must be idempotent)."""


def _probe_container_cli(binary: str) -> bool:
    if shutil.which(binary) is None:
        return False
    try:
        res = subprocess.run(
            [binary, "info"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
            check=False,
        )
        return res.returncode == 0
    except (subprocess.SubprocessError, OSError):
        return False


def detect_container_runtime(preferred: str = "auto") -> str | None:
    """Detect an operational container CLI (`podman` or `docker`), or return `None`."""
    if preferred == "local":
        return None
    if preferred in ("podman", "docker"):
        return preferred if _probe_container_cli(preferred) else None
    for candidate in ("podman", "docker"):
        if _probe_container_cli(candidate):
            return candidate
    return None


def _parse_reward_value(text: str) -> float | None:
    cleaned = text.strip()
    if not cleaned:
        return None
    try:
        return float(cleaned.splitlines()[-1].strip())
    except ValueError:
        return None


def _parse_reward_json(text: str) -> float | None:
    """Parse Harbor `reward.json` (e.g. `{"reward": 1.0}` or `{"score": 0.5}`)."""
    cleaned = text.strip()
    if not cleaned:
        return None
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    if isinstance(data, (int, float)):
        return float(data)
    if isinstance(data, dict):
        for key in ("reward", "score", "value"):
            if key in data and isinstance(data[key], (int, float)):
                return float(data[key])
        numeric_vals = [float(v) for v in data.values() if isinstance(v, (int, float))]
        if len(numeric_vals) == 1:
            return numeric_vals[0]
    return None


def _read_reward_from_dir(logs_dir: Path, *, default_exit_code: int) -> float:
    reward_txt = logs_dir / "reward.txt"
    if reward_txt.exists():
        parsed = _parse_reward_value(reward_txt.read_text(encoding="utf-8"))
        if parsed is not None:
            return parsed
    reward_json = logs_dir / "reward.json"
    if reward_json.exists():
        parsed = _parse_reward_json(reward_json.read_text(encoding="utf-8"))
        if parsed is not None:
            return parsed
    return 1.0 if default_exit_code == 0 else 0.0


def _strip_sentinel(buf: str, sentinel: str) -> tuple[str, int | None]:
    """Remove sentinel marker line from `buf`; return `(clean_text, parsed_rc_or_None)`."""
    idx = buf.find(sentinel)
    if idx < 0:
        return buf, None
    before = buf[:idx]
    if before.endswith("\n"):
        before = before[:-1]
    after = buf[idx + len(sentinel) :]
    rc: int | None = None
    if after.startswith(":"):
        line = after[1:].splitlines()[0] if after[1:].splitlines() else ""
        try:
            rc = int(line.strip())
        except ValueError:
            rc = None
    return before, rc


class _PersistentShell:
    """Stateful shell process preserving `cd`, env vars, and shell state across turns."""

    def __init__(
        self,
        cmd: list[str],
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self._cmd = list(cmd)
        self._cwd = cwd
        self._env = env
        self._proc: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()

    def _ensure_started(self) -> subprocess.Popen[bytes]:
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                self._cmd,
                cwd=str(self._cwd) if self._cwd is not None else None,
                env=self._env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
                start_new_session=True,
            )
        return self._proc

    def _kill_proc(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=2.0)
        except (subprocess.TimeoutExpired, OSError):
            pass

    def exec(self, command: str, *, timeout: float = 30.0) -> CommandResult:
        with self._lock:
            proc = self._ensure_started()
            assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
            sentinel = f"__METALRL_SENT_{uuid.uuid4().hex}__"
            payload = (
                f"{command}\n"
                "__metalrl_rc=$?\n"
                f"printf '\\n{sentinel}:%s\\n' \"$__metalrl_rc\"\n"
                f"printf '\\n{sentinel}\\n' >&2\n"
            ).encode("utf-8")
            try:
                proc.stdin.write(payload)
                proc.stdin.flush()
            except BrokenPipeError:
                self._kill_proc()
                proc = self._ensure_started()
                assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
                proc.stdin.write(payload)
                proc.stdin.flush()

            sel = selectors.DefaultSelector()
            sel.register(proc.stdout, selectors.EVENT_READ, data="out")
            sel.register(proc.stderr, selectors.EVENT_READ, data="err")
            out_chunks: list[bytes] = []
            err_chunks: list[bytes] = []
            out_done = False
            err_done = False
            out_buf = ""
            err_buf = ""
            deadline = time.monotonic() + timeout
            sentinel_bytes = sentinel.encode("utf-8")

            try:
                while not (out_done and err_done):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self._kill_proc()
                        return CommandResult(
                            exit_code=124,
                            stdout=b"".join(out_chunks).decode("utf-8", errors="replace"),
                            stderr=b"".join(err_chunks).decode("utf-8", errors="replace"),
                            timed_out=True,
                        )
                    events = sel.select(timeout=min(remaining, 0.1))
                    if not events:
                        if proc.poll() is not None:
                            break
                        continue
                    for key, _ in events:
                        chunk = os.read(key.fileobj.fileno(), 65536)
                        if not chunk:
                            sel.unregister(key.fileobj)
                            if key.data == "out":
                                out_done = True
                            else:
                                err_done = True
                            continue
                        if key.data == "out":
                            out_chunks.append(chunk)
                            if sentinel_bytes in b"".join(out_chunks[-2:]):
                                out_buf = b"".join(out_chunks).decode("utf-8", errors="replace")
                                pos = out_buf.find(sentinel)
                                if pos >= 0 and "\n" in out_buf[pos:]:
                                    out_done = True
                                    sel.unregister(key.fileobj)
                        else:
                            err_chunks.append(chunk)
                            if sentinel_bytes in b"".join(err_chunks[-2:]):
                                err_buf = b"".join(err_chunks).decode("utf-8", errors="replace")
                                pos = err_buf.find(sentinel)
                                if pos >= 0 and "\n" in err_buf[pos:]:
                                    err_done = True
                                    sel.unregister(key.fileobj)
            finally:
                sel.close()

            if not out_buf:
                out_buf = b"".join(out_chunks).decode("utf-8", errors="replace")
            if not err_buf:
                err_buf = b"".join(err_chunks).decode("utf-8", errors="replace")
            clean_out, parsed_rc = _strip_sentinel(out_buf, sentinel)
            clean_err, _ = _strip_sentinel(err_buf, sentinel)
            rc = parsed_rc if parsed_rc is not None else int(proc.returncode or 0)
            return CommandResult(
                exit_code=rc,
                stdout=clean_out,
                stderr=clean_err,
                timed_out=False,
            )

    def close(self) -> None:
        with self._lock:
            self._kill_proc()


def _run_subprocess_group(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> CommandResult:
    """Run a command in its own process group so timeouts cleanly kill child trees."""
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        return CommandResult(
            exit_code=int(proc.returncode or 0),
            stdout=stdout,
            stderr=stderr,
            timed_out=False,
        )
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = proc.communicate()
        return CommandResult(
            exit_code=124,
            stdout=stdout,
            stderr=stderr,
            timed_out=True,
        )


class LocalSubprocessSandbox(Sandbox):
    """Lightweight isolated temporary-directory sandbox for local shell/Python tasks and CI."""

    def __init__(
        self,
        task: TerminalBenchTask,
        *,
        setup_timeout: float = 60.0,
        cleanup: bool = True,
        persistent_shell: bool = False,
    ) -> None:
        self.task = task
        self.setup_timeout = setup_timeout
        self.cleanup = cleanup
        self.persistent_shell = persistent_shell
        self._root_dir: Path | None = None
        self._work_dir: Path | None = None
        self._shell: _PersistentShell | None = None
        self._closed = False

    @property
    def workdir(self) -> Path:
        if self._work_dir is None:
            raise RuntimeError("LocalSubprocessSandbox has not been started")
        return self._work_dir

    def _base_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env.update(self.task.env_vars)
        env["PYTHON_BIN"] = sys.executable
        py_dir = str(Path(sys.executable).parent)
        env["PATH"] = f"{py_dir}:{env.get('PATH', '')}"
        if self._work_dir is not None:
            env["HOME"] = str(self._work_dir)
            env["WORKSPACE"] = str(self._work_dir)
        return env

    def start(self) -> None:
        safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in self.task.task_id)
        self._root_dir = Path(tempfile.mkdtemp(prefix=f"metalrl_tb_{safe_id}_"))
        self._work_dir = self._root_dir / "workspace"
        self._work_dir.mkdir(parents=True, exist_ok=True)
        if self.task.setup_script:
            res = _run_subprocess_group(
                ["sh", "-c", self.task.setup_script],
                cwd=self._work_dir,
                env=self._base_env(),
                timeout=self.setup_timeout,
            )
            if res.exit_code != 0:
                raise RuntimeError(
                    f"Setup script failed for {self.task.task_id} (rc={res.exit_code}): "
                    f"{res.stderr or res.stdout}"
                )
        if self.persistent_shell:
            shell_bin = shutil.which("bash") or "sh"
            cmd = [shell_bin, "--norc", "--noprofile"] if shell_bin.endswith("bash") else [shell_bin]
            self._shell = _PersistentShell(cmd, cwd=self._work_dir, env=self._base_env())

    def exec(self, command: str, *, timeout: float = 30.0) -> CommandResult:
        if self._shell is not None:
            return self._shell.exec(command, timeout=timeout)
        return _run_subprocess_group(
            ["sh", "-c", command],
            cwd=self.workdir,
            env=self._base_env(),
            timeout=timeout,
        )

    def _stage_local_artifact(self, artifact: str, src_work: Path, dst_work: Path) -> None:
        """Copy a declared Harbor artifact from agent workspace to separate verifier workspace."""
        rel = artifact.lstrip("/")
        candidates = [src_work / rel]
        # Strip leading workdir prefix (e.g. `/workspace/out.json` -> `out.json`, `/app/out.json`)
        wd_prefix = self.task.workdir.strip("/")
        if wd_prefix and rel.startswith(wd_prefix + "/"):
            candidates.insert(0, src_work / rel[len(wd_prefix) + 1 :])
        src: Path | None = None
        for cand in candidates:
            if cand.exists():
                src = cand
                break
        if src is None:
            return
        rel_out = src.relative_to(src_work)
        dst = dst_work / rel_out
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)

    def verify(self, task: TerminalBenchTask, *, timeout: float = 120.0) -> float:
        if self._root_dir is None or self._work_dir is None:
            return 0.0
        env = self._base_env()
        env.update(task.verifier_env)
        logs_dir = self._root_dir / "logs" / "verifier"
        logs_dir.mkdir(parents=True, exist_ok=True)
        env["VERIFIER_LOGS_DIR"] = str(logs_dir)

        verify_cwd = self._work_dir
        sep_dir: Path | None = None
        if task.verifier_mode == "separate":
            if self._shell is not None:
                self._shell.close()
                self._shell = None
            sep_dir = Path(tempfile.mkdtemp(prefix=f"metalrl_tb_verify_{task.task_id}_"))
            verify_cwd = sep_dir / "workspace"
            verify_cwd.mkdir(parents=True, exist_ok=True)
            for art in task.artifacts:
                self._stage_local_artifact(art, self._work_dir, verify_cwd)
            env["HOME"] = str(verify_cwd)
            env["WORKSPACE"] = str(verify_cwd)

        try:
            if task.verify_script is not None:
                res = _run_subprocess_group(
                    ["sh", "-c", task.verify_script],
                    cwd=verify_cwd,
                    env=env,
                    timeout=timeout,
                )
                return _read_reward_from_dir(logs_dir, default_exit_code=res.exit_code)

            if task.test_script is not None:
                tests_copy = (sep_dir or self._root_dir) / "tests"
                if task.tests_dir is not None and task.tests_dir.is_dir():
                    shutil.copytree(task.tests_dir, tests_copy, dirs_exist_ok=True)
                else:
                    tests_copy.mkdir(parents=True, exist_ok=True)
                script_dst = tests_copy / task.test_script.name
                shutil.copy2(task.test_script, script_dst)
                env["TEST_DIR"] = str(tests_copy)
                res = _run_subprocess_group(
                    ["bash", str(script_dst)],
                    cwd=verify_cwd,
                    env=env,
                    timeout=timeout,
                )
                return _read_reward_from_dir(logs_dir, default_exit_code=res.exit_code)

            return 0.0
        finally:
            if sep_dir is not None and sep_dir.exists():
                shutil.rmtree(sep_dir, ignore_errors=True)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._shell is not None:
            self._shell.close()
            self._shell = None
        if self.cleanup and self._root_dir is not None and self._root_dir.exists():
            shutil.rmtree(self._root_dir, ignore_errors=True)


_IMAGE_LOCKS_GUARD = threading.Lock()
_IMAGE_BUILD_LOCKS: dict[str, threading.Lock] = {}
_BUILT_IMAGES: set[str] = set()


def _image_lock(tag: str) -> threading.Lock:
    with _IMAGE_LOCKS_GUARD:
        lock = _IMAGE_BUILD_LOCKS.get(tag)
        if lock is None:
            lock = threading.Lock()
            _IMAGE_BUILD_LOCKS[tag] = lock
        return lock


def _build_resource_run_flags(task: TerminalBenchTask) -> tuple[str, ...]:
    """Translate Harbor `task.toml` `[environment]` resource limits into container CLI flags."""
    flags: list[str] = []
    if task.cpus is not None and task.cpus > 0:
        flags.extend(["--cpus", f"{task.cpus:g}"])
    if task.memory_mb is not None and task.memory_mb > 0:
        flags.extend(["--memory", f"{task.memory_mb}m"])
    if task.allow_internet is False:
        flags.extend(["--network", "none"])
    if task.gpus is not None and task.gpus > 0:
        flags.extend(["--gpus", str(task.gpus)])
    for k in sorted(task.env_vars):
        flags.extend(["-e", f"{k}={task.env_vars[k]}"])
    return tuple(flags)


class ContainerPool:
    """Thread-safe standby pool of pre-started Podman/Docker containers per `(image, workdir, flags)`.

    Eliminates container cold-start latency during concurrent Agentic RL rollouts by keeping
    `pool_size` idle containers ready and replenishing asynchronously after checkout.
    """

    def __init__(
        self,
        runtime: str,
        *,
        pool_size: int = 2,
        setup_timeout: float = 120.0,
    ) -> None:
        self.runtime = runtime
        self.pool_size = max(0, int(pool_size))
        self.setup_timeout = setup_timeout
        self._lock = threading.Lock()
        self._queues: dict[tuple[str, str, tuple[str, ...]], queue.Queue[str]] = {}
        self._closed = False
        atexit.register(self.close)

    def _spawn_container(
        self,
        image: str,
        workdir: str,
        extra_run_flags: tuple[str, ...] = (),
    ) -> str:
        res = _run_subprocess_group(
            [
                self.runtime,
                "run",
                "-d",
                "--rm",
                *extra_run_flags,
                image,
                "sh",
                "-c",
                f"mkdir -p {workdir} && sleep infinity",
            ],
            timeout=self.setup_timeout,
        )
        if res.exit_code != 0 or not res.stdout.strip():
            raise RuntimeError(
                f"{self.runtime} run failed for image {image!r}: {res.stderr or res.stdout}"
            )
        return res.stdout.strip().splitlines()[-1].strip()

    def _queue_for(
        self,
        image: str,
        workdir: str,
        extra_run_flags: tuple[str, ...] = (),
    ) -> queue.Queue[str]:
        key = (image, workdir, tuple(extra_run_flags))
        with self._lock:
            q = self._queues.get(key)
            if q is None:
                q = queue.Queue()
                self._queues[key] = q
            return q

    def _call_spawn(
        self,
        image: str,
        workdir: str,
        extra_run_flags: tuple[str, ...] = (),
    ) -> str:
        if extra_run_flags:
            return self._spawn_container(image, workdir, extra_run_flags)
        return self._spawn_container(image, workdir)

    def _replenish_async(
        self,
        image: str,
        workdir: str,
        extra_run_flags: tuple[str, ...] = (),
    ) -> None:
        if self._closed or self.pool_size <= 0:
            return
        q = self._queue_for(image, workdir, extra_run_flags)
        if q.qsize() >= self.pool_size:
            return

        def _worker() -> None:
            if self._closed or q.qsize() >= self.pool_size:
                return
            try:
                cid = self._call_spawn(image, workdir, extra_run_flags)
            except Exception:  # noqa: BLE001
                return
            if self._closed:
                self._force_rm(cid)
            else:
                q.put(cid)

        threading.Thread(target=_worker, daemon=True).start()

    def warm(
        self,
        image: str,
        workdir: str,
        count: int | None = None,
        *,
        extra_run_flags: tuple[str, ...] = (),
    ) -> int:
        """Synchronously pre-start up to `count` (default `pool_size`) standby containers."""
        if self._closed:
            return 0
        target = self.pool_size if count is None else max(0, int(count))
        q = self._queue_for(image, workdir, extra_run_flags)
        created = 0
        while q.qsize() < target and not self._closed:
            cid = self._call_spawn(image, workdir, extra_run_flags)
            if self._closed:
                self._force_rm(cid)
                break
            q.put(cid)
            created += 1
        return created

    def acquire(
        self,
        image: str,
        workdir: str,
        *,
        extra_run_flags: tuple[str, ...] = (),
    ) -> str:
        """Check out a warm standby container if available, else start one on demand."""
        q = self._queue_for(image, workdir, extra_run_flags)
        try:
            cid = q.get_nowait()
            self._replenish_async(image, workdir, extra_run_flags)
            return cid
        except queue.Empty:
            cid = self._call_spawn(image, workdir, extra_run_flags)
            self._replenish_async(image, workdir, extra_run_flags)
            return cid

    def _force_rm(self, cid: str) -> None:
        try:
            subprocess.run(
                [self.runtime, "rm", "-f", cid],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15.0,
                check=False,
            )
        except (subprocess.SubprocessError, OSError):
            pass

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            queues = list(self._queues.values())
            self._queues.clear()
        for q in queues:
            while True:
                try:
                    cid = q.get_nowait()
                except queue.Empty:
                    break
                self._force_rm(cid)


class ContainerSandbox(Sandbox):
    """Podman/Docker container sandbox for Terminal-Bench 1.0, 2.0, & 4.1/Harbor tasks."""

    def __init__(
        self,
        task: TerminalBenchTask,
        *,
        runtime: str = "podman",
        image_override: str | None = None,
        workdir: str | None = None,
        setup_timeout: float = 120.0,
        cleanup: bool = True,
        pool: ContainerPool | None = None,
        persistent_shell: bool = False,
    ) -> None:
        self.task = task
        self.runtime = runtime
        self.image_override = image_override
        self.workdir = workdir or task.workdir or "/workspace"
        self.setup_timeout = setup_timeout
        self.cleanup = cleanup
        self.persistent_shell = persistent_shell
        self._pool = pool
        self._container_id: str | None = None
        self._shell: _PersistentShell | None = None
        self._closed = False

    def _build_dockerfile(self, dockerfile: Path, *, suffix: str = "") -> str:
        ctx_dir = dockerfile.parent
        digest = hashlib.sha1(str(dockerfile).encode("utf-8")).hexdigest()[:10]
        safe_id = "".join(c if c.isalnum() or c in "-_" else "-" for c in self.task.task_id)
        tag = f"metalrl-tb-{safe_id.lower()}{suffix}:{digest}"
        with _image_lock(tag):
            if tag not in _BUILT_IMAGES:
                res = _run_subprocess_group(
                    [
                        self.runtime,
                        "build",
                        "-t",
                        tag,
                        "-f",
                        str(dockerfile),
                        str(ctx_dir),
                    ],
                    timeout=max(self.setup_timeout, self.task.build_timeout_seconds),
                )
                if res.exit_code != 0:
                    raise RuntimeError(
                        f"{self.runtime} build failed for {self.task.task_id} ({dockerfile}): "
                        f"{res.stderr or res.stdout}"
                    )
                _BUILT_IMAGES.add(tag)
        return tag

    def _ensure_image(self) -> str:
        if self.image_override:
            return self.image_override
        if self.task.dockerfile is not None:
            return self._build_dockerfile(self.task.dockerfile)
        return self.task.base_image or "python:3.12-slim"

    def _ensure_verifier_image(self, task: TerminalBenchTask) -> str:
        if task.verifier_image:
            return task.verifier_image
        if task.verifier_dockerfile is not None:
            return self._build_dockerfile(task.verifier_dockerfile, suffix="-verifier")
        return self._ensure_image()

    def _run_flags(self) -> tuple[str, ...]:
        return _build_resource_run_flags(self.task)

    def start(self) -> None:
        image = self._ensure_image()
        run_flags = self._run_flags()
        if self._pool is not None:
            self._container_id = self._pool.acquire(
                image,
                self.workdir,
                extra_run_flags=run_flags,
            )
        else:
            res = _run_subprocess_group(
                [
                    self.runtime,
                    "run",
                    "-d",
                    "--rm",
                    *run_flags,
                    image,
                    "sh",
                    "-c",
                    f"mkdir -p {self.workdir} && sleep infinity",
                ],
                timeout=self.setup_timeout,
            )
            if res.exit_code != 0 or not res.stdout.strip():
                raise RuntimeError(
                    f"{self.runtime} run failed for {self.task.task_id}: "
                    f"{res.stderr or res.stdout}"
                )
            self._container_id = res.stdout.strip().splitlines()[-1].strip()
        if self.task.setup_script:
            setup_res = self._exec_in(
                self._container_id, self.task.setup_script, timeout=self.setup_timeout
            )
            if setup_res.exit_code != 0:
                raise RuntimeError(
                    f"Setup script failed in container for {self.task.task_id}: "
                    f"{setup_res.stderr or setup_res.stdout}"
                )
        if self.persistent_shell:
            self._shell = _PersistentShell(
                [self.runtime, "exec", "-i", "-w", self.workdir, self._container_id, "sh"]
            )

    def _exec_in(
        self,
        container_id: str,
        command: str,
        *,
        timeout: float = 30.0,
        env_vars: dict[str, str] | None = None,
        workdir: str | None = None,
    ) -> CommandResult:
        cmd = [self.runtime, "exec"]
        wd = workdir or self.workdir
        if wd:
            cmd.extend(["-w", wd])
        if env_vars:
            for k in sorted(env_vars):
                cmd.extend(["-e", f"{k}={env_vars[k]}"])
        cmd.extend([container_id, "sh", "-c", command])
        return _run_subprocess_group(cmd, timeout=timeout)

    def exec(self, command: str, *, timeout: float = 30.0) -> CommandResult:
        if not self._container_id:
            raise RuntimeError("ContainerSandbox has not been started")
        if self._shell is not None:
            return self._shell.exec(command, timeout=timeout)
        return self._exec_in(self._container_id, command, timeout=timeout)

    def _copy_in(self, src: Path, dst: str, *, container_id: str | None = None) -> None:
        cid = container_id or self._container_id
        assert cid is not None
        res = _run_subprocess_group(
            [self.runtime, "cp", str(src), f"{cid}:{dst}"],
            timeout=30.0,
        )
        if res.exit_code != 0:
            raise RuntimeError(f"{self.runtime} cp failed ({src} -> {dst}): {res.stderr}")

    def _copy_out(self, src: str, dst: Path, *, container_id: str | None = None) -> bool:
        cid = container_id or self._container_id
        assert cid is not None
        dst.parent.mkdir(parents=True, exist_ok=True)
        res = _run_subprocess_group(
            [self.runtime, "cp", f"{cid}:{src}", str(dst)],
            timeout=30.0,
        )
        return res.exit_code == 0

    def _force_rm_container(self, container_id: str) -> None:
        try:
            subprocess.run(
                [self.runtime, "rm", "-f", container_id],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15.0,
                check=False,
            )
        except (subprocess.SubprocessError, OSError):
            pass

    def _verify_separate(self, task: TerminalBenchTask, *, timeout: float = 120.0) -> float:
        """Harbor 4.1 `environment_mode = 'separate'` isolated verifier execution."""
        assert self._container_id is not None
        if self._shell is not None:
            self._shell.close()
            self._shell = None

        stage_root = Path(tempfile.mkdtemp(prefix=f"metalrl_tb_art_{task.task_id}_"))
        verifier_cid: str | None = None
        try:
            # 1. Extract declared artifacts from the agent container before tearing it down.
            staged_artifacts: list[tuple[Path, str]] = []
            for idx, artifact in enumerate(task.artifacts):
                art_path = artifact.strip()
                if not art_path:
                    continue
                if not art_path.startswith("/"):
                    art_path = f"{self.workdir.rstrip('/')}/{art_path}"
                host_dst = stage_root / f"art_{idx}" / Path(art_path).name
                if self._copy_out(art_path, host_dst, container_id=self._container_id):
                    staged_artifacts.append((host_dst, art_path))

            # 2. Halt and remove agent container prior to verification (Harbor isolation).
            if self.cleanup:
                self._force_rm_container(self._container_id)
                self._container_id = None

            # 3. Provision pristine verifier container from `tests/Dockerfile` or verifier image.
            verifier_image = self._ensure_verifier_image(task)
            res = _run_subprocess_group(
                [
                    self.runtime,
                    "run",
                    "-d",
                    "--rm",
                    verifier_image,
                    "sh",
                    "-c",
                    "mkdir -p /tests /logs/verifier && sleep infinity",
                ],
                timeout=self.setup_timeout,
            )
            if res.exit_code != 0 or not res.stdout.strip():
                raise RuntimeError(
                    f"{self.runtime} run failed for verifier {task.task_id}: "
                    f"{res.stderr or res.stdout}"
                )
            verifier_cid = res.stdout.strip().splitlines()[-1].strip()

            # 4. Upload staged artifacts to their exact absolute paths in the verifier container.
            for host_src, target_abs in staged_artifacts:
                parent_dir = str(Path(target_abs).parent)
                self._exec_in(verifier_cid, f"mkdir -p '{parent_dir}'", timeout=15.0)
                self._copy_in(host_src, target_abs, container_id=verifier_cid)

            # 5. If no dedicated verifier Dockerfile baked `/tests/`, copy tests in.
            if task.verifier_dockerfile is None and task.tests_dir is not None and task.tests_dir.is_dir():
                for child in task.tests_dir.iterdir():
                    self._copy_in(child, "/tests/", container_id=verifier_cid)

            # 6. Execute verifier script and parse reward.txt / reward.json.
            v_env = dict(task.verifier_env)
            if task.verify_script is not None:
                run_res = self._exec_in(
                    verifier_cid, task.verify_script, timeout=timeout, env_vars=v_env
                )
                return self._read_container_reward(
                    default_exit_code=run_res.exit_code, container_id=verifier_cid
                )

            if task.test_script is not None:
                if task.verifier_dockerfile is None:
                    self._copy_in(
                        task.test_script,
                        f"/tests/{task.test_script.name}",
                        container_id=verifier_cid,
                    )
                v_env.setdefault("TEST_DIR", "/tests")
                run_res = self._exec_in(
                    verifier_cid,
                    f"bash /tests/{task.test_script.name}",
                    timeout=timeout,
                    env_vars=v_env,
                )
                return self._read_container_reward(
                    default_exit_code=run_res.exit_code, container_id=verifier_cid
                )

            return 0.0
        finally:
            if verifier_cid is not None:
                self._force_rm_container(verifier_cid)
            if stage_root.exists():
                shutil.rmtree(stage_root, ignore_errors=True)

    def verify(self, task: TerminalBenchTask, *, timeout: float = 120.0) -> float:
        if not self._container_id:
            return 0.0
        if task.verifier_mode == "separate":
            return self._verify_separate(task, timeout=timeout)

        self._exec_in(self._container_id, "mkdir -p /tests /logs/verifier", timeout=15.0)
        v_env = dict(task.verifier_env)

        if task.verify_script is not None:
            res = self._exec_in(
                self._container_id, task.verify_script, timeout=timeout, env_vars=v_env
            )
            return self._read_container_reward(default_exit_code=res.exit_code)

        if task.tests_dir is not None and task.tests_dir.is_dir():
            for child in task.tests_dir.iterdir():
                self._copy_in(child, "/tests/")

        if task.test_script is not None:
            self._copy_in(task.test_script, f"/tests/{task.test_script.name}")
            v_env.setdefault("TEST_DIR", "/tests")
            res = self._exec_in(
                self._container_id,
                f"bash /tests/{task.test_script.name}",
                timeout=timeout,
                env_vars=v_env,
            )
            return self._read_container_reward(default_exit_code=res.exit_code)

        return 0.0

    def _read_container_reward(
        self,
        *,
        default_exit_code: int,
        container_id: str | None = None,
    ) -> float:
        cid = container_id or self._container_id
        if not cid:
            return 1.0 if default_exit_code == 0 else 0.0
        chk_txt = self._exec_in(
            cid, "cat /logs/verifier/reward.txt 2>/dev/null || true", timeout=10.0
        )
        parsed = _parse_reward_value(chk_txt.stdout)
        if parsed is not None:
            return parsed
        chk_json = self._exec_in(
            cid, "cat /logs/verifier/reward.json 2>/dev/null || true", timeout=10.0
        )
        parsed_json = _parse_reward_json(chk_json.stdout)
        if parsed_json is not None:
            return parsed_json
        return 1.0 if default_exit_code == 0 else 0.0

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._shell is not None:
            self._shell.close()
            self._shell = None
        if self.cleanup and self._container_id:
            self._force_rm_container(self._container_id)
            self._container_id = None


class TerminalBenchSession(EnvSession):
    """Single isolated Terminal-Bench episode backed by a `Sandbox`."""

    def __init__(
        self,
        task: TerminalBenchTask,
        sandbox: Sandbox,
        *,
        parser: ActionParser,
        command_timeout: float = 30.0,
        verify_timeout: float = 120.0,
        semaphore: threading.Semaphore | None = None,
    ) -> None:
        self.task = task
        self.sandbox = sandbox
        self.parser = parser
        self.command_timeout = command_timeout
        self.verify_timeout = verify_timeout
        self._semaphore = semaphore
        self._acquired = False
        self._started = False
        self._closed = False
        self._commands_executed = 0

    def reset(self) -> str:
        if self._semaphore is not None and not self._acquired:
            self._semaphore.acquire()
            self._acquired = True
        self.sandbox.start()
        self._started = True
        return ""

    def step(self, action_text: str) -> StepResult:
        if not self._started:
            self.reset()
        parsed = self.parser.parse(action_text)
        if parsed.kind == "done":
            return StepResult(
                observation="",
                reward=0.0,
                done=True,
                info={"status": "finished", "commands": self._commands_executed},
            )
        if parsed.kind == "noop":
            return StepResult(
                observation=(
                    "Invalid action format. Wrap a shell command inside <bash>...</bash> "
                    "or finish with <done>summary</done>."
                ),
                reward=0.0,
                done=False,
                info={"status": "invalid_format", "commands": self._commands_executed},
            )

        self._commands_executed += 1
        cmd_res = self.sandbox.exec(parsed.command, timeout=self.command_timeout)
        return StepResult(
            observation=cmd_res.format_for_agent(),
            reward=0.0,
            done=False,
            info={
                "status": "timeout" if cmd_res.timed_out else "ok",
                "exit_code": cmd_res.exit_code,
                "commands": self._commands_executed,
            },
        )

    def evaluate(self) -> float:
        if not self._started:
            return 0.0
        timeout = min(self.verify_timeout, self.task.test_timeout_seconds)
        return float(self.sandbox.verify(self.task, timeout=timeout))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.sandbox.close()
        finally:
            if self._semaphore is not None and self._acquired:
                self._acquired = False
                self._semaphore.release()


class TerminalBenchEnvironment(Environment):
    """MetalRL `Environment` factory for Terminal-Bench 1.0 & 2.0/Harbor tasks."""

    def __init__(
        self,
        env_config: EnvConfig | None = None,
        *,
        tasks: Sequence[TerminalBenchTask] | None = None,
        parser: ActionParser | None = None,
    ) -> None:
        self.config = env_config if env_config is not None else EnvConfig(env_type="terminal_bench")
        self.parser: ActionParser = parser if parser is not None else BashTagActionParser()
        self.stop_strings = self.parser.stop_strings
        self._semaphore = threading.Semaphore(max(1, self.config.max_concurrent_sandboxes))
        self._tasks_by_id: dict[str, TerminalBenchTask] = {}
        if tasks is not None:
            for t in tasks:
                self._tasks_by_id[t.task_id] = t
        elif self.config.tasks_dir:
            for t in load_terminal_bench_tasks(
                self.config.tasks_dir,
                task_ids=self.config.task_ids,
            ):
                self._tasks_by_id[t.task_id] = t

        self._resolved_container_runtime = detect_container_runtime(self.config.runtime)
        self._container_pool: ContainerPool | None = (
            ContainerPool(
                self._resolved_container_runtime,
                pool_size=self.config.prewarm_containers,
                setup_timeout=self.config.setup_timeout_seconds,
            )
            if self._resolved_container_runtime is not None and self.config.prewarm_containers > 0
            else None
        )

    def prewarm(self, tasks: Sequence[TerminalBenchTask] | None = None) -> int:
        """Build agent/verifier images and pre-warm standby containers for the given tasks."""
        if self._container_pool is None:
            return 0
        target_tasks = list(tasks) if tasks is not None else list(self._tasks_by_id.values())
        warmed = 0
        seen: set[tuple[str, str, tuple[str, ...]]] = set()
        for task in target_tasks:
            sb = ContainerSandbox(
                task,
                runtime=self._container_pool.runtime,
                image_override=self.config.image_override,
                workdir=self.config.workdir,
                setup_timeout=self.config.setup_timeout_seconds,
                persistent_shell=self.config.persistent_shell,
            )
            img = sb._ensure_image()
            if task.verifier_mode == "separate" and task.verifier_dockerfile is not None:
                sb._ensure_verifier_image(task)
            run_flags = sb._run_flags()
            key = (img, sb.workdir, run_flags)
            if key in seen:
                continue
            seen.add(key)
            warmed += self._container_pool.warm(img, sb.workdir, extra_run_flags=run_flags)
        return warmed

    def close(self) -> None:
        """Tear down any idle pre-warmed standby containers."""
        if self._container_pool is not None:
            self._container_pool.close()

    @property
    def resolved_runtime(self) -> str:
        """Resolved execution backend: `'podman'`, `'docker'`, or `'local'`."""
        if self.config.runtime == "local":
            return "local"
        if self._resolved_container_runtime is not None:
            return self._resolved_container_runtime
        return "local"

    def _resolve_task(self, prompt: PromptItem) -> TerminalBenchTask:
        if isinstance(prompt.ground_truth, TerminalBenchTask):
            return prompt.ground_truth
        meta_task = prompt.metadata.get("task")
        if isinstance(meta_task, TerminalBenchTask):
            return meta_task
        if prompt.prompt_id in self._tasks_by_id:
            return self._tasks_by_id[prompt.prompt_id]
        raise KeyError(
            f"No TerminalBenchTask registered for prompt_id={prompt.prompt_id!r}. "
            "Pass tasks to TerminalBenchEnvironment or attach TerminalBenchTask to PromptItem."
        )

    def _make_sandbox(self, task: TerminalBenchTask) -> Sandbox:
        req_runtime = self.config.runtime
        if req_runtime == "local":
            return LocalSubprocessSandbox(
                task,
                setup_timeout=self.config.setup_timeout_seconds,
                cleanup=self.config.cleanup,
                persistent_shell=self.config.persistent_shell,
            )

        if req_runtime in ("podman", "docker"):
            if self._resolved_container_runtime is None:
                raise RuntimeError(
                    f"Requested container runtime {req_runtime!r} is not available/running. "
                    "Start Podman/Docker or set env.runtime='local'."
                )
            return ContainerSandbox(
                task,
                runtime=self._resolved_container_runtime,
                image_override=self.config.image_override,
                workdir=self.config.workdir,
                setup_timeout=self.config.setup_timeout_seconds,
                cleanup=self.config.cleanup,
                pool=self._container_pool,
                persistent_shell=self.config.persistent_shell,
            )

        # runtime == "auto": prefer container when available, fall back to local for inline tasks
        if self._resolved_container_runtime is not None:
            return ContainerSandbox(
                task,
                runtime=self._resolved_container_runtime,
                image_override=self.config.image_override,
                workdir=self.config.workdir,
                setup_timeout=self.config.setup_timeout_seconds,
                cleanup=self.config.cleanup,
                pool=self._container_pool,
                persistent_shell=self.config.persistent_shell,
            )
        if task.dockerfile is not None:
            raise RuntimeError(
                f"Task {task.task_id!r} requires a Dockerfile ({task.dockerfile}), "
                "but neither Podman nor Docker is running. Start Podman/Docker or set "
                "env.runtime='local' for local-compatible tasks."
            )
        return LocalSubprocessSandbox(
            task,
            setup_timeout=self.config.setup_timeout_seconds,
            cleanup=self.config.cleanup,
            persistent_shell=self.config.persistent_shell,
        )

    def create_session(self, prompt: PromptItem, episode_index: int = 0) -> EnvSession:
        del episode_index
        task = self._resolve_task(prompt)
        sandbox = self._make_sandbox(task)
        return TerminalBenchSession(
            task,
            sandbox,
            parser=self.parser,
            command_timeout=self.config.command_timeout_seconds,
            verify_timeout=self.config.verify_timeout_seconds,
            semaphore=self._semaphore,
        )
