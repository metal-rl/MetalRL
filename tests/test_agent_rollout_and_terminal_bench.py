import threading
import time
from collections.abc import Sequence
from pathlib import Path

import pytest

from metalrl.config import EnvConfig, OptimizerConfig, RolloutConfig, TrainConfig
from metalrl.env import (
    BashTagActionParser,
    Environment,
    EnvSession,
    LocalSubprocessSandbox,
    StepResult,
    TerminalBenchEnvironment,
    builtin_terminal_bench_tasks,
    load_terminal_bench_tasks,
    tasks_to_prompts,
)
from metalrl.models.inkling2_mini import Inkling2MiniLearner, Inkling2MiniRolloutEngine
from metalrl.optim import HybridMuonAdamW
from metalrl.rollout import (
    AgentRolloutEngine,
    MLXTurnGenerator,
    TurnGenerator,
    TurnOutput,
    TurnRequest,
    truncate_observation,
)
from metalrl.trainer import RLVRTrainer
from metalrl.types import PromptItem
from metalrl.verifier import EnvRewardVerifier


class _SimpleWordTokenizer:
    eos_token_id = 119

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [1 + (b % 110) for b in text.encode("utf-8")[:64]] or [1]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return " ".join(str(i) for i in ids)


def test_bash_tag_action_parser() -> None:
    parser = BashTagActionParser()

    a1 = parser.parse("Let's inspect:\n<bash>ls -la</bash>")
    assert a1.kind == "command" and a1.command == "ls -la"

    a2 = parser.parse("```bash\necho hi\n```")
    assert a2.kind == "command" and a2.command == "echo hi"

    a3 = parser.parse("<done>Fixed config.json</done>")
    assert a3.kind == "done"

    a4 = parser.parse("All done! TASK_COMPLETE")
    assert a4.kind == "done"

    a5 = parser.parse("I am thinking about the problem without a command.")
    assert a5.kind == "noop"


def test_load_terminal_bench_v1_and_v2_task_layouts(tmp_path: Path) -> None:
    # Terminal-Bench 1.0 layout
    tb1 = tmp_path / "task_v1"
    (tb1 / "tests").mkdir(parents=True)
    (tb1 / "task.yaml").write_text(
        "instruction: |\n  Create hello.txt with 'world'.\n"
        "max_agent_timeout_sec: 120\nmax_test_timeout_sec: 30\n",
        encoding="utf-8",
    )
    (tb1 / "Dockerfile").write_text("FROM python:3.12-slim\n", encoding="utf-8")
    (tb1 / "run-tests.sh").write_text(
        '#!/usr/bin/env bash\nset -e\ntest "$(cat hello.txt)" = "world"\n',
        encoding="utf-8",
    )

    # Terminal-Bench 2.0 / Harbor layout
    tb2 = tmp_path / "task_v2"
    (tb2 / "environment").mkdir(parents=True)
    (tb2 / "tests").mkdir(parents=True)
    (tb2 / "task.toml").write_text(
        '[agent]\ntimeout_sec = 240\n[verifier]\ntimeout_sec = 45\n'
        '[environment]\nworkdir = "/app"\n',
        encoding="utf-8",
    )
    (tb2 / "instruction.md").write_text("Write 42 to answer.txt\n", encoding="utf-8")
    (tb2 / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n", encoding="utf-8")
    (tb2 / "tests" / "test.sh").write_text(
        "#!/usr/bin/env bash\n"
        'if [ "$(cat answer.txt)" = "42" ]; then echo 1.0 > "$VERIFIER_LOGS_DIR/reward.txt"; '
        'else echo 0.25 > "$VERIFIER_LOGS_DIR/reward.txt"; fi\n',
        encoding="utf-8",
    )

    tasks = load_terminal_bench_tasks(tmp_path)
    assert [t.task_id for t in tasks] == ["task_v1", "task_v2"]
    assert tasks[0].agent_timeout_seconds == 120.0
    assert tasks[0].test_timeout_seconds == 30.0
    assert tasks[0].dockerfile == (tb1 / "Dockerfile").resolve()
    assert tasks[0].test_script == (tb1 / "run-tests.sh").resolve()

    assert tasks[1].workdir == "/app"
    assert tasks[1].dockerfile == (tb2 / "environment" / "Dockerfile").resolve()
    assert tasks[1].test_script == (tb2 / "tests" / "test.sh").resolve()

    # Verify reward.txt float reward parsing in LocalSubprocessSandbox
    sb = LocalSubprocessSandbox(tasks[1])
    try:
        sb.start()
        sb.exec("echo 99 > answer.txt")
        assert sb.verify(tasks[1]) == 0.25
        sb.exec("echo 42 > answer.txt")
        assert sb.verify(tasks[1]) == 1.0
    finally:
        sb.close()


def test_builtin_terminal_bench_tasks_solve_and_cleanup() -> None:
    tasks = {t.task_id: t for t in builtin_terminal_bench_tasks()}
    solutions = {
        "tb_fix_json_config": (
            '<bash>${PYTHON_BIN} -c "import json; '
            "json.dump({'port': 8080, 'workers': 4, 'mode': 'production'}, "
            "open('config.json', 'w'))\"</bash>"
        ),
        "tb_log_error_count": (
            '<bash>${PYTHON_BIN} -c "import glob, re; '
            "ids = set(); "
            "[ids.update(re.findall(r'req=(\\w+)', line)) "
            "for p in glob.glob('logs/**/*.log', recursive=True) "
            "for line in open(p) if 'LEVEL=ERROR' in line]; "
            "open('answer.txt', 'w').write(str(len(ids)))\"</bash>"
        ),
        "tb_fix_python_bug": (
            "<bash>cat <<'EOF' > stats.py\n"
            "def moving_average(values, window):\n"
            "    if window <= 0:\n"
            "        raise ValueError('window must be positive')\n"
            "    return [sum(values[i:i+window])/window for i in range(len(values)-window+1)]\n"
            "EOF\n</bash>"
        ),
        "tb_csv_aggregate": (
            '<bash>${PYTHON_BIN} -c "import csv, json; from collections import defaultdict; '
            "acc = defaultdict(int); "
            "[acc.__setitem__(r['category'], acc[r['category']] + int(r['qty'])*int(r['price'])) "
            "for r in csv.DictReader(open('sales.csv'))]; "
            "json.dump(dict(acc), open('summary.json', 'w'))\"</bash>"
        ),
    }

    env = TerminalBenchEnvironment(EnvConfig(env_type="terminal_bench", runtime="local"))
    for tid, task in tasks.items():
        prompt = tasks_to_prompts([task], _SimpleWordTokenizer())[0]
        session = env.create_session(prompt)
        try:
            session.reset()
            # Before solving, verification must fail.
            assert session.evaluate() == 0.0
            step_res = session.step(solutions[tid])
            assert not step_res.done
            assert step_res.info["exit_code"] == 0
            done_res = session.step("<done>solved</done>")
            assert done_res.done
            assert session.evaluate() == 1.0
        finally:
            work_root = session.sandbox._root_dir  # type: ignore[attr-defined]
            session.close()
            assert work_root is not None and not work_root.exists()


def test_local_sandbox_enforces_command_timeout() -> None:
    task = builtin_terminal_bench_tasks()[0]
    sb = LocalSubprocessSandbox(task)
    try:
        sb.start()
        t0 = time.perf_counter()
        res = sb.exec("sleep 5", timeout=0.25)
        elapsed = time.perf_counter() - t0
        assert res.timed_out is True
        assert res.exit_code == 124
        assert elapsed < 2.0
    finally:
        sb.close()


class _SleepSession(EnvSession):
    def __init__(self, delay: float, closed_log: list[int], idx: int) -> None:
        self.delay = delay
        self.closed_log = closed_log
        self.idx = idx
        self.turns = 0

    def reset(self) -> str:
        return ""

    def step(self, action_text: str) -> StepResult:
        self.turns += 1
        time.sleep(self.delay)
        if "<done>" in action_text:
            return StepResult(observation="", reward=0.0, done=True)
        return StepResult(observation=f"obs_{self.idx}_turn_{self.turns}", done=False)

    def evaluate(self) -> float:
        return 1.0 if self.idx % 2 == 0 else 0.0

    def close(self) -> None:
        self.closed_log.append(self.idx)


class _SleepEnv(Environment):
    def __init__(self, delay: float) -> None:
        self.delay = delay
        self.closed_log: list[int] = []
        self._counter = 0
        self._lock = threading.Lock()

    def create_session(self, prompt: PromptItem) -> EnvSession:
        del prompt
        with self._lock:
            idx = self._counter
            self._counter += 1
        return _SleepSession(self.delay, self.closed_log, idx)


class _ScriptedTurnGen(TurnGenerator):
    def __init__(self, script: Sequence[str]) -> None:
        self.script = list(script)
        self.turn_counts: dict[str, int] = {}

    def generate_turn(
        self,
        requests: Sequence[TurnRequest],
        config: RolloutConfig,
    ) -> list[TurnOutput]:
        del config
        outputs: list[TurnOutput] = []
        for req in requests:
            turn = self.turn_counts.get(req.episode_id, 0)
            self.turn_counts[req.episode_id] = turn + 1
            text = self.script[min(turn, len(self.script) - 1)]
            toks = [10 + turn, 20 + turn, 30 + turn][: req.max_new_tokens]
            lps = [-0.4] * len(toks)
            outputs.append(TurnOutput(tokens=toks, logprobs=lps, text=text, finished=True))
        return outputs


def test_agent_rollout_concurrency_masking_and_truncation() -> None:
    env = _SleepEnv(delay=0.2)
    tok = _SimpleWordTokenizer()
    gen = _ScriptedTurnGen(["<bash>echo 1</bash>", "<done>ok</done>"])
    engine = AgentRolloutEngine(gen, env, tok)

    prompt = PromptItem(prompt_id="p0", prompt_text="solve", prompt_tokens=[1, 2, 3, 4])
    cfg = RolloutConfig(
        group_size=4,
        max_new_tokens=16,
        max_total_tokens=256,
        max_turns=4,
        max_concurrent_envs=4,
    )

    t0 = time.perf_counter()
    trajs = engine.generate([prompt], cfg)
    elapsed = time.perf_counter() - t0

    # 4 episodes x 2 turns x 0.2s serially = 1.6s; concurrent 4 workers should be ~0.4-0.9s.
    assert elapsed < 1.2
    assert len(trajs) == 4
    assert len(env.closed_log) == 4
    assert sorted(float(tr.env_reward or 0.0) for tr in trajs) == [0.0, 0.0, 1.0, 1.0]
    for tr in trajs:
        assert tr.num_turns == 2
        assert tr.finished is True
        assert tr.truncated is False
        assert tr.loss_mask is not None
        assert len(tr.loss_mask) == len(tr.completion_tokens) == len(tr.old_logprobs)
        # Assistant turns had 3 + 3 = 6 trainable tokens; obs tokens in between have mask 0.0
        assert tr.trainable_tokens == 6
        assert any(m == 0.0 for m in tr.loss_mask)

    # Verify max_turns truncation + overlong_penalty
    gen_trunc = _ScriptedTurnGen(["<bash>echo loop</bash>"])
    engine_trunc = AgentRolloutEngine(gen_trunc, _SleepEnv(delay=0.01), tok)
    trajs_t = engine_trunc.generate(
        [prompt],
        RolloutConfig(group_size=2, max_turns=2, max_concurrent_envs=2, overlong_penalty=0.25),
    )
    assert all(t.truncated and not t.finished and t.num_turns == 2 for t in trajs_t)
    assert sorted(float(t.env_reward or 0.0) for t in trajs_t) == pytest.approx([-0.25, 0.75])

    # Verify head+tail observation truncation helper
    long_obs = "A" * 500 + "MIDDLE" + "Z" * 500
    clipped = truncate_observation(long_obs, 120)
    assert len(clipped) <= 120
    assert clipped.startswith("AAA") and clipped.endswith("ZZZ")


def test_inkling2_multiturn_kv_cache_and_learner_consistency() -> None:
    from test_inkling2_mini import _make_tiny_inkling2_loop

    model = _make_tiny_inkling2_loop()
    tok = _SimpleWordTokenizer()
    tasks = builtin_terminal_bench_tasks()[:1]
    env = TerminalBenchEnvironment(
        EnvConfig(env_type="terminal_bench", runtime="local", max_concurrent_sandboxes=2),
        tasks=tasks,
    )
    turn_gen = MLXTurnGenerator(
        model,
        tok,
        stop_strings=env.stop_strings,
        eos_token_ids={119},
        reuse_kv_cache=True,
    )
    rollout = AgentRolloutEngine(turn_gen, env, tok)

    cfg = TrainConfig(
        num_steps=1,
        logprob_chunk_size=4,
        gradient_checkpointing=True,
        max_train_seq_len=128,
        verifier_workers=1,
        rollout=RolloutConfig(
            group_size=2,
            max_new_tokens=4,
            max_total_tokens=96,
            max_turns=2,
            max_concurrent_envs=2,
            prefill_chunk_size=4,
            temperature=1.0,
            top_p=1.0,
        ),
        env=env.config,
        optimizer=OptimizerConfig(muon_lr=1e-3, adamw_lr=5e-4, state_bits=8),
    )
    opt = HybridMuonAdamW(cfg.optimizer)
    learner = Inkling2MiniLearner(model, opt)

    # Force distinct rewards across the 2 episodes so advantages are non-zero and backward runs!
    class _SplitVerifier(EnvRewardVerifier):
        def __init__(self) -> None:
            super().__init__()
            self._calls = 0

        def score(self, prompt: PromptItem, trajectory) -> float:
            del prompt, trajectory
            self._calls += 1
            return 1.0 if self._calls % 2 == 1 else 0.0

    trainer = RLVRTrainer(cfg, rollout, _SplitVerifier(), learner)
    prompts = tasks_to_prompts(tasks, tok)
    # Keep prompt compact for tiny test model
    prompts[0].prompt_tokens = prompts[0].prompt_tokens[:10]

    history = trainer.train(lambda _step: prompts)
    assert len(history) == 1
    m = history[0]
    assert m.extra["mean_turns"] == 2.0
    assert m.extra["active_trajs"] == 2.0
    assert m.extra["mean_trainable_tokens"] > 0.0
    assert "p50_traj_seconds" in m.extra
    assert "straggler_ratio" in m.extra
    # Bit-exact consistency check: incremental multi-turn KV cache old_logprobs must match
    # fresh masked forward new_logprobs on step 1!
    assert abs(m.extra["ratio_mean"] - 1.0) < 0.05
    assert m.extra["approx_kl"] < 0.02
    assert m.extra["grad_norm"] > 0.0


def test_inkling2_rollout_subbatch_and_chunked_prefill() -> None:
    from test_inkling2_mini import _make_tiny_inkling2_loop

    model = _make_tiny_inkling2_loop()
    tok = _SimpleWordTokenizer()
    engine = Inkling2MiniRolloutEngine(model, tok)
    prompt = PromptItem(prompt_id="p0", prompt_text="test", prompt_tokens=[1, 2, 3, 4, 5, 6])

    trajs = engine.generate(
        [prompt],
        RolloutConfig(
            group_size=4,
            max_batch_size=2,
            prefill_chunk_size=2,
            max_new_tokens=5,
            max_total_tokens=9,
        ),
    )
    assert len(trajs) == 4
    # max_total_tokens=9 with prompt_len=6 => at most 3 completion tokens per trajectory
    assert all(len(t.completion_tokens) <= 3 for t in trajs)
