from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import pytest

from metalrl.benchmark import (
    compare_benchmarks,
    format_summary_markdown,
    load_benchmark_result,
    save_benchmark_result,
    summarize_benchmark_metrics,
)
from metalrl.config import EnvConfig, OptimizerConfig, RolloutConfig, TrainConfig
from metalrl.env import (
    TerminalBenchEnvironment,
    TRLEnvironmentAdapter,
    builtin_terminal_bench_tasks,
    tasks_to_prompts,
)
from metalrl.models.mlx_lm_model import MLXLMLearner, MLXLMRolloutEngine
from metalrl.optim import HybridMuonAdamW
from metalrl.rollout import AgentRolloutEngine, MLXTurnGenerator
from metalrl.trainer import RLVRTrainer
from metalrl.types import PromptItem, TrainMetrics
from metalrl.verifier import EnvRewardVerifier, Verifier


@dataclass
class _TinyMiniCPMArgs:
    hidden_size: int = 32
    dim_model_base: int = 16  # triggers muP logit_scale = 0.5 like MiniCPM5
    scale_emb: float = 2.0
    vocab_size: int = 128


class _SimpleKVCache:
    def __init__(self) -> None:
        self.keys: mx.array | None = None
        self.values: mx.array | None = None

    def update_and_fetch(self, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
        if self.keys is None:
            self.keys, self.values = k, v
        else:
            assert self.values is not None
            self.keys = mx.concatenate([self.keys, k], axis=2)
            self.values = mx.concatenate([self.values, v], axis=2)
        return self.keys, self.values


class _TinyCausalBlock(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.norm2 = nn.RMSNorm(d)
        self.mlp_up = nn.Linear(d, d * 2, bias=False)
        self.mlp_down = nn.Linear(d * 2, d, bias=False)

    def __call__(
        self,
        x: mx.array,
        mask: Any = None,
        cache: _SimpleKVCache | None = None,
    ) -> mx.array:
        b, l_q, d = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).reshape(b, l_q, 2, d // 2).transpose(0, 2, 1, 3)
        k = self.k_proj(h).reshape(b, l_q, 2, d // 2).transpose(0, 2, 1, 3)
        v = self.v_proj(h).reshape(b, l_q, 2, d // 2).transpose(0, 2, 1, 3)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        l_k = k.shape[2]
        scores = (q @ k.transpose(0, 1, 3, 2)) * ((d // 2) ** -0.5)
        if l_q > 1:
            q_pos = mx.arange(l_k - l_q, l_k)[:, None]
            k_pos = mx.arange(l_k)[None, :]
            causal = k_pos <= q_pos
            scores = mx.where(causal[None, None, :, :], scores, mx.array(-1e9, dtype=scores.dtype))
        probs = mx.softmax(scores, axis=-1)
        attn_out = (probs @ v).transpose(0, 2, 1, 3).reshape(b, l_q, d)
        x = x + self.o_proj(attn_out)
        x = x + self.mlp_down(nn.silu(self.mlp_up(self.norm2(x))))
        return x


class _TinyBackbone(nn.Module):
    def __init__(self, args: _TinyMiniCPMArgs) -> None:
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [_TinyCausalBlock(args.hidden_size) for _ in range(2)]
        self.norm = nn.RMSNorm(args.hidden_size)

    def __call__(self, inputs: mx.array, cache: list[_SimpleKVCache] | None = None) -> mx.array:
        h = self.embed_tokens(inputs) * self.args.scale_emb
        for idx, layer in enumerate(self.layers):
            c = cache[idx] if cache is not None else None
            h = layer(h, mask="causal", cache=c)
        return self.norm(h)


class _TinyMiniCPM5Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.args = _TinyMiniCPMArgs()
        self.model = _TinyBackbone(self.args)
        self.lm_head = nn.Linear(self.args.hidden_size, self.args.vocab_size, bias=False)

    def make_cache(self) -> list[_SimpleKVCache]:
        return [_SimpleKVCache() for _ in self.model.layers]

    def __call__(self, inputs: mx.array, cache: list[_SimpleKVCache] | None = None) -> mx.array:
        h = self.model(inputs, cache=cache)
        scale_width = self.args.hidden_size / self.args.dim_model_base
        return self.lm_head(h / scale_width)


class _TinyTokenizer:
    eos_token_id = 127

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [1 + (b % 120) for b in text.encode("utf-8")[:32]] or [1]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return " ".join(str(i) for i in ids)


class _AlternatingVerifier(Verifier):
    def __init__(self) -> None:
        self._i = 0

    def score(self, prompt: PromptItem, trajectory) -> float:
        del prompt, trajectory
        self._i += 1
        return 1.0 if self._i % 2 == 1 else 0.0


@pytest.mark.parametrize("grad_ckpt", [False, True])
def test_mlx_lm_single_turn_and_mup_scaling_consistency(grad_ckpt: bool) -> None:
    mx.random.seed(9)
    model = _TinyMiniCPM5Model()
    mx.eval(model.parameters())

    cfg = TrainConfig(
        num_steps=1,
        logprob_chunk_size=3,
        gradient_checkpointing=grad_ckpt,
        verifier_workers=1,
        rollout=RolloutConfig(
            group_size=4,
            max_batch_size=2,
            max_new_tokens=6,
            prefill_chunk_size=3,
            temperature=1.0,
            top_p=1.0,
        ),
        optimizer=OptimizerConfig(muon_lr=1e-3, adamw_lr=5e-4, state_bits=8),
    )
    rollout = MLXLMRolloutEngine(model, _TinyTokenizer())
    opt = HybridMuonAdamW(cfg.optimizer)
    learner = MLXLMLearner(model, opt)
    trainer = RLVRTrainer(cfg, rollout, _AlternatingVerifier(), learner)

    prompt = PromptItem(prompt_id="p0", prompt_text="hello", prompt_tokens=[1, 2, 3, 4, 5])
    history = trainer.train(lambda _s: [prompt])
    m = history[0]
    assert m.extra["active_trajs"] == 4.0
    assert abs(m.extra["ratio_mean"] - 1.0) < 1e-3
    assert m.extra["approx_kl"] < 1e-4
    assert m.extra["grad_norm"] > 0.0


def test_mlx_lm_multiturn_terminal_bench_with_kv_reuse() -> None:
    mx.random.seed(11)
    model = _TinyMiniCPM5Model()
    mx.eval(model.parameters())
    tok = _TinyTokenizer()
    tasks = builtin_terminal_bench_tasks()[:1]
    env = TerminalBenchEnvironment(
        EnvConfig(env_type="terminal_bench", runtime="local", max_concurrent_sandboxes=2),
        tasks=tasks,
    )
    turn_gen = MLXTurnGenerator(
        model, tok, stop_strings=env.stop_strings, eos_token_ids={127}, reuse_kv_cache=True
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
        ),
        env=env.config,
        optimizer=OptimizerConfig(muon_lr=1e-3, adamw_lr=5e-4, state_bits=8),
    )
    opt = HybridMuonAdamW(cfg.optimizer)
    learner = MLXLMLearner(model, opt)

    class _SplitEnvVerifier(EnvRewardVerifier):
        def __init__(self) -> None:
            super().__init__()
            self._n = 0

        def score(self, prompt: PromptItem, trajectory) -> float:
            del prompt, trajectory
            self._n += 1
            return 1.0 if self._n % 2 == 1 else 0.0

    trainer = RLVRTrainer(cfg, rollout, _SplitEnvVerifier(), learner)
    prompts = tasks_to_prompts(tasks, tok)
    prompts[0].prompt_tokens = prompts[0].prompt_tokens[:8]

    history = trainer.train(lambda _s: prompts)
    m = history[0]
    assert m.extra["mean_turns"] == 2.0
    assert abs(m.extra["ratio_mean"] - 1.0) < 1e-3
    assert m.extra["approx_kl"] < 1e-4
    assert m.extra["grad_norm"] > 0.0


def test_trl_environment_factory_adapter() -> None:
    closed: list[bool] = []

    class _GymLikeEnv:
        def __init__(self) -> None:
            self.steps = 0

        def reset(self) -> tuple[str, dict[str, Any]]:
            return "welcome", {}

        def step(self, action: str) -> tuple[str, float, bool, bool, dict[str, Any]]:
            self.steps += 1
            if self.steps >= 2:
                return f"done:{action}", 1.0, True, False, {"ok": True}
            return f"obs:{action}", 0.0, False, False, {}

        def close(self) -> None:
            closed.append(True)

    adapter = TRLEnvironmentAdapter(lambda: _GymLikeEnv())
    prompt = PromptItem(prompt_id="p0", prompt_text="go", prompt_tokens=[1, 2])
    with adapter.create_session(prompt) as sess:
        assert sess.reset() == "welcome"
        r1 = sess.step("cmd1")
        assert r1.observation == "obs:cmd1" and not r1.done
        r2 = sess.step("cmd2")
        assert r2.done and r2.reward == 1.0
    assert closed == [True]


def test_all_verl_benchmark_configs_valid_and_comparable(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    bench_dir = repo_root / "configs" / "benchmarks"
    yaml_files = sorted(bench_dir.glob("*.yaml"))
    assert len(yaml_files) == 11

    for path in yaml_files:
        cfg = TrainConfig.from_file(path, validate=True)
        assert cfg.env.extra.get("benchmark_id") == path.stem
        assert cfg.env.extra.get("model_family") in ("mlx_lm", "inkling2", "qwen4")

    # Verify aggregation, veRL metric keys, JSON persistence, and Markdown diff
    cfg = TrainConfig.from_file(yaml_files[0])
    h_base = [
        TrainMetrics(
            step=1,
            loss=0.1,
            mean_reward=0.25,
            mean_completion_tokens=100.0,
            rollout_seconds=10.0,
            verify_seconds=0.5,
            update_seconds=5.0,
            extra={
                "mean_trainable_tokens": 60.0,
                "mean_turns": 3.0,
                "straggler_ratio": 1.8,
                "peak_mem_gb": 22.0,
                "ratio_mean": 1.0,
                "approx_kl": 0.001,
                "active_trajs": 4.0,
            },
        ),
        TrainMetrics(
            step=2,
            loss=0.05,
            mean_reward=0.5,
            mean_completion_tokens=120.0,
            rollout_seconds=8.0,
            verify_seconds=0.4,
            update_seconds=4.0,
            extra={
                "mean_trainable_tokens": 80.0,
                "mean_turns": 3.0,
                "straggler_ratio": 1.6,
                "peak_mem_gb": 22.5,
                "ratio_mean": 1.01,
                "approx_kl": 0.002,
                "active_trajs": 4.0,
            },
        ),
    ]
    base_res = summarize_benchmark_metrics("bench_demo", cfg, h_base, warmup_steps=1)
    assert base_res["gates"]["on_policy_ratio_ok"] is True
    assert base_res["gates"]["on_policy_kl_ok"] is True
    assert base_res["verl_metrics"]["timing_s/gen"] == pytest.approx(8.0)
    assert base_res["verl_metrics"]["timing_s/update_actor"] == pytest.approx(4.0)
    assert base_res["verl_metrics"]["perf/max_memory_allocated_gb"] == pytest.approx(22.5)
    assert "### Benchmark: `bench_demo`" in format_summary_markdown(base_res)

    cand_res = dict(base_res)
    cand_res["summary"] = dict(base_res["summary"])
    cand_res["summary"]["step_s"] = base_res["summary"]["step_s"] * 0.7
    cand_res["summary"]["e2e_train_tok_s"] = base_res["summary"]["e2e_train_tok_s"] * 1.4

    p_base = save_benchmark_result(base_res, tmp_path / "base.json")
    p_cand = save_benchmark_result(cand_res, tmp_path / "cand.json")
    diff_md = compare_benchmarks(load_benchmark_result(p_base), load_benchmark_result(p_cand))
    assert "### Benchmark Comparison:" in diff_md
    assert "(better)" in diff_md
