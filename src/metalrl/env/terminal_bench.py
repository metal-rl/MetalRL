"""Terminal-Bench (1.0 & 2.0/Harbor) task loader, sandbox runtimes, and RL Environment."""

from __future__ import annotations

import atexit
import hashlib
import os
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import tomllib
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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
    """Self-contained Terminal-Bench task specification (supports TB 1.0 and TB 2.0/Harbor)."""

    task_id: str
    instruction: str
    task_dir: Path | None = None
    dockerfile: Path | None = None
    docker_compose: Path | None = None
    test_script: Path | None = None
    tests_dir: Path | None = None
    setup_script: str | None = None
    verify_script: str | None = None
    base_image: str | None = None
    workdir: str = "/workspace"
    agent_timeout_seconds: float = 600.0
    test_timeout_seconds: float = 120.0
    metadata: dict[str, Any] = field(default_factory=dict)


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
    """Load a single Terminal-Bench 1.0 (`task.yaml`) or 2.0/Harbor (`task.toml`) directory."""
    root = Path(task_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Terminal-Bench task directory not found: {root}")

    meta: dict[str, Any] = {}
    instruction = ""
    agent_timeout = 600.0
    test_timeout = 120.0
    base_image: str | None = None
    workdir = "/workspace"

    task_toml = root / "task.toml"
    task_yaml = root / "task.yaml"
    if task_toml.exists():
        meta = tomllib.loads(task_toml.read_text(encoding="utf-8"))
        agent_cfg = meta.get("agent", {}) if isinstance(meta.get("agent"), dict) else {}
        verifier_cfg = meta.get("verifier", {}) if isinstance(meta.get("verifier"), dict) else {}
        env_cfg = meta.get("environment", {}) if isinstance(meta.get("environment"), dict) else {}
        agent_timeout = float(agent_cfg.get("timeout_sec", meta.get("agent_timeout_sec", 600.0)))
        test_timeout = float(verifier_cfg.get("timeout_sec", meta.get("test_timeout_sec", 120.0)))
        if env_cfg.get("docker_image"):
            base_image = str(env_cfg["docker_image"])
        if env_cfg.get("workdir"):
            workdir = str(env_cfg["workdir"])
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

    return TerminalBenchTask(
        task_id=str(meta.get("task_id") or root.name),
        instruction=instruction,
        task_dir=root,
        dockerfile=dockerfile,
        docker_compose=docker_compose,
        test_script=test_script,
        tests_dir=tests_dir,
        base_image=base_image,
        workdir=workdir,
        agent_timeout_seconds=agent_timeout,
        test_timeout_seconds=test_timeout,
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
    ) -> None:
        self.task = task
        self.setup_timeout = setup_timeout
        self.cleanup = cleanup
        self._root_dir: Path | None = None
        self._work_dir: Path | None = None
        self._closed = False

    @property
    def workdir(self) -> Path:
        if self._work_dir is None:
            raise RuntimeError("LocalSubprocessSandbox has not been started")
        return self._work_dir

    def _base_env(self) -> dict[str, str]:
        env = dict(os.environ)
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

    def exec(self, command: str, *, timeout: float = 30.0) -> CommandResult:
        return _run_subprocess_group(
            ["sh", "-c", command],
            cwd=self.workdir,
            env=self._base_env(),
            timeout=timeout,
        )

    def verify(self, task: TerminalBenchTask, *, timeout: float = 120.0) -> float:
        if self._root_dir is None or self._work_dir is None:
            return 0.0
        env = self._base_env()
        logs_dir = self._root_dir / "logs" / "verifier"
        logs_dir.mkdir(parents=True, exist_ok=True)
        env["VERIFIER_LOGS_DIR"] = str(logs_dir)

        if task.verify_script is not None:
            res = _run_subprocess_group(
                ["sh", "-c", task.verify_script],
                cwd=self._work_dir,
                env=env,
                timeout=timeout,
            )
            reward_file = logs_dir / "reward.txt"
            if reward_file.exists():
                parsed = _parse_reward_value(reward_file.read_text(encoding="utf-8"))
                if parsed is not None:
                    return parsed
            return 1.0 if res.exit_code == 0 else 0.0

        if task.test_script is not None:
            tests_copy = self._root_dir / "tests"
            if task.tests_dir is not None and task.tests_dir.is_dir():
                shutil.copytree(task.tests_dir, tests_copy, dirs_exist_ok=True)
            else:
                tests_copy.mkdir(parents=True, exist_ok=True)
            script_dst = tests_copy / task.test_script.name
            shutil.copy2(task.test_script, script_dst)
            env["TEST_DIR"] = str(tests_copy)
            res = _run_subprocess_group(
                ["bash", str(script_dst)],
                cwd=self._work_dir,
                env=env,
                timeout=timeout,
            )
            reward_file = logs_dir / "reward.txt"
            if reward_file.exists():
                parsed = _parse_reward_value(reward_file.read_text(encoding="utf-8"))
                if parsed is not None:
                    return parsed
            return 1.0 if res.exit_code == 0 else 0.0

        return 0.0

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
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


class ContainerPool:
    """Thread-safe standby pool of pre-started Podman/Docker containers per `(image, workdir)`.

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
        self._queues: dict[tuple[str, str], queue.Queue[str]] = {}
        self._closed = False
        atexit.register(self.close)

    def _spawn_container(self, image: str, workdir: str) -> str:
        res = _run_subprocess_group(
            [
                self.runtime,
                "run",
                "-d",
                "--rm",
                "-w",
                workdir,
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

    def _queue_for(self, image: str, workdir: str) -> queue.Queue[str]:
        key = (image, workdir)
        with self._lock:
            q = self._queues.get(key)
            if q is None:
                q = queue.Queue()
                self._queues[key] = q
            return q

    def _replenish_async(self, image: str, workdir: str) -> None:
        if self._closed or self.pool_size <= 0:
            return
        q = self._queue_for(image, workdir)
        if q.qsize() >= self.pool_size:
            return

        def _worker() -> None:
            if self._closed or q.qsize() >= self.pool_size:
                return
            try:
                cid = self._spawn_container(image, workdir)
            except Exception:  # noqa: BLE001
                return
            if self._closed:
                self._force_rm(cid)
            else:
                q.put(cid)

        threading.Thread(target=_worker, daemon=True).start()

    def warm(self, image: str, workdir: str, count: int | None = None) -> int:
        """Synchronously pre-start up to `count` (default `pool_size`) standby containers."""
        if self._closed:
            return 0
        target = self.pool_size if count is None else max(0, int(count))
        q = self._queue_for(image, workdir)
        created = 0
        while q.qsize() < target and not self._closed:
            cid = self._spawn_container(image, workdir)
            if self._closed:
                self._force_rm(cid)
                break
            q.put(cid)
            created += 1
        return created

    def acquire(self, image: str, workdir: str) -> str:
        """Check out a warm standby container if available, else start one on demand."""
        q = self._queue_for(image, workdir)
        try:
            cid = q.get_nowait()
            self._replenish_async(image, workdir)
            return cid
        except queue.Empty:
            cid = self._spawn_container(image, workdir)
            self._replenish_async(image, workdir)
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
    """Podman/Docker container sandbox for real Terminal-Bench 1.0 & 2.0/Harbor tasks."""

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
    ) -> None:
        self.task = task
        self.runtime = runtime
        self.image_override = image_override
        self.workdir = workdir or task.workdir or "/workspace"
        self.setup_timeout = setup_timeout
        self.cleanup = cleanup
        self._pool = pool
        self._container_id: str | None = None
        self._closed = False

    def _ensure_image(self) -> str:
        if self.image_override:
            return self.image_override
        if self.task.dockerfile is not None:
            ctx_dir = self.task.dockerfile.parent
            digest = hashlib.sha1(str(self.task.dockerfile).encode("utf-8")).hexdigest()[:10]
            safe_id = "".join(c if c.isalnum() or c in "-_" else "-" for c in self.task.task_id)
            tag = f"metalrl-tb-{safe_id.lower()}:{digest}"
            with _image_lock(tag):
                if tag not in _BUILT_IMAGES:
                    res = _run_subprocess_group(
                        [
                            self.runtime,
                            "build",
                            "-t",
                            tag,
                            "-f",
                            str(self.task.dockerfile),
                            str(ctx_dir),
                        ],
                        timeout=max(self.setup_timeout, 300.0),
                    )
                    if res.exit_code != 0:
                        raise RuntimeError(
                            f"{self.runtime} build failed for {self.task.task_id}: "
                            f"{res.stderr or res.stdout}"
                        )
                    _BUILT_IMAGES.add(tag)
            return tag
        return self.task.base_image or "python:3.12-slim"

    def start(self) -> None:
        image = self._ensure_image()
        if self._pool is not None:
            self._container_id = self._pool.acquire(image, self.workdir)
        else:
            res = _run_subprocess_group(
                [
                    self.runtime,
                    "run",
                    "-d",
                    "--rm",
                    "-w",
                    self.workdir,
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
            setup_res = self.exec(self.task.setup_script, timeout=self.setup_timeout)
            if setup_res.exit_code != 0:
                raise RuntimeError(
                    f"Setup script failed in container for {self.task.task_id}: "
                    f"{setup_res.stderr or setup_res.stdout}"
                )

    def exec(self, command: str, *, timeout: float = 30.0) -> CommandResult:
        if not self._container_id:
            raise RuntimeError("ContainerSandbox has not been started")
        return _run_subprocess_group(
            [self.runtime, "exec", "-w", self.workdir, self._container_id, "sh", "-c", command],
            timeout=timeout,
        )

    def _copy_in(self, src: Path, dst: str) -> None:
        assert self._container_id is not None
        res = _run_subprocess_group(
            [self.runtime, "cp", str(src), f"{self._container_id}:{dst}"],
            timeout=30.0,
        )
        if res.exit_code != 0:
            raise RuntimeError(f"{self.runtime} cp failed ({src} -> {dst}): {res.stderr}")

    def verify(self, task: TerminalBenchTask, *, timeout: float = 120.0) -> float:
        if not self._container_id:
            return 0.0
        self.exec("mkdir -p /tests /logs/verifier", timeout=15.0)

        if task.verify_script is not None:
            res = self.exec(task.verify_script, timeout=timeout)
            return self._read_container_reward(default_exit_code=res.exit_code)

        if task.tests_dir is not None and task.tests_dir.is_dir():
            for child in task.tests_dir.iterdir():
                self._copy_in(child, "/tests/")

        if task.test_script is not None:
            self._copy_in(task.test_script, f"/tests/{task.test_script.name}")
            res = self.exec(
                f"TEST_DIR=/tests bash /tests/{task.test_script.name}",
                timeout=timeout,
            )
            return self._read_container_reward(default_exit_code=res.exit_code)

        return 0.0

    def _read_container_reward(self, *, default_exit_code: int) -> float:
        chk = self.exec("cat /logs/verifier/reward.txt 2>/dev/null || true", timeout=10.0)
        parsed = _parse_reward_value(chk.stdout)
        if parsed is not None:
            return parsed
        return 1.0 if default_exit_code == 0 else 0.0

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.cleanup and self._container_id:
            try:
                subprocess.run(
                    [self.runtime, "rm", "-f", self._container_id],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=15.0,
                    check=False,
                )
            except (subprocess.SubprocessError, OSError):
                pass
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
        """Build images and pre-warm standby containers for the given tasks."""
        if self._container_pool is None:
            return 0
        target_tasks = list(tasks) if tasks is not None else list(self._tasks_by_id.values())
        warmed = 0
        seen: set[tuple[str, str]] = set()
        for task in target_tasks:
            sb = ContainerSandbox(
                task,
                runtime=self._container_pool.runtime,
                image_override=self.config.image_override,
                workdir=self.config.workdir,
                setup_timeout=self.config.setup_timeout_seconds,
            )
            img = sb._ensure_image()
            key = (img, sb.workdir)
            if key in seen:
                continue
            seen.add(key)
            warmed += self._container_pool.warm(img, sb.workdir)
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
