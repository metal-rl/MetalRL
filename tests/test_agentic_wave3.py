import time
from collections.abc import Sequence

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten

from metalrl.config import OptimizerConfig, RolloutConfig, TrainConfig
from metalrl.env import ContainerPool, Environment, EnvSession, StepResult
from metalrl.rollout import (
    AgentRolloutEngine,
    RolloutEngine,
    TurnGenerator,
    TurnOutput,
    TurnRequest,
)
from metalrl.trainer import Learner, RLVRTrainer
from metalrl.types import PromptItem, RolloutBatch, Trajectory
from metalrl.verifier import Verifier


class _DummyWordTok:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [1 + (b % 64) for b in text.encode("utf-8")[:16]] or [1]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return " ".join(str(i) for i in ids)


class _StaggeredStragglerSession(EnvSession):
    """Ep 0 sleeps 0.35s on turn 1; Ep 1 sleeps 0.35s on turn 2; others are fast."""

    def __init__(self, idx: int, closed: list[int], evaluated: list[int]) -> None:
        self.idx = idx
        self.closed = closed
        self.evaluated = evaluated
        self.turn = 0

    def reset(self) -> str:
        return ""

    def step(self, action_text: str) -> StepResult:
        del action_text
        self.turn += 1
        if (self.idx == 0 and self.turn == 1) or (self.idx == 1 and self.turn == 2):
            time.sleep(0.35)
        else:
            time.sleep(0.01)
        if self.turn >= 2:
            return StepResult(observation="", reward=0.0, done=True)
        return StepResult(observation=f"ep{self.idx}_t{self.turn}", done=False)

    def evaluate(self) -> float:
        self.evaluated.append(self.idx)
        return 1.0 if self.idx % 2 == 0 else 0.0

    def close(self) -> None:
        self.closed.append(self.idx)


class _StaggeredEnv(Environment):
    def __init__(self) -> None:
        self.closed: list[int] = []
        self.evaluated: list[int] = []
        self._n = 0

    def create_session(self, prompt: PromptItem) -> EnvSession:
        del prompt
        idx = self._n
        self._n += 1
        return _StaggeredStragglerSession(idx, self.closed, self.evaluated)


class _FastGen(TurnGenerator):
    def generate_turn(
        self,
        requests: Sequence[TurnRequest],
        config: RolloutConfig,
    ) -> list[TurnOutput]:
        del config
        return [
            TurnOutput(tokens=[5, 6], logprobs=[-0.3, -0.3], text="<bash>ok</bash>", finished=True)
            for _ in requests
        ]


def test_event_driven_continuous_rollout_breaks_wave_barrier() -> None:
    env = _StaggeredEnv()
    engine = AgentRolloutEngine(
        _FastGen(), env, _DummyWordTok(), batch_coalesce_seconds=0.01
    )
    prompt = PromptItem(prompt_id="p0", prompt_text="go", prompt_tokens=[1, 2, 3])
    cfg = RolloutConfig(group_size=4, max_turns=2, max_concurrent_envs=4, max_new_tokens=8)

    t0 = time.perf_counter()
    trajs = engine.generate([prompt], cfg)
    elapsed = time.perf_counter() - t0

    # Wave barrier would serialize turn1 (0.35s) + turn2 (0.35s) >= 0.70s.
    # Event-driven continuous loop overlaps Ep 1's turn 2 with Ep 0's turn 1 -> ~0.37-0.50s.
    assert elapsed < 0.62
    assert len(trajs) == 4
    assert sorted(env.evaluated) == [0, 1, 2, 3]
    assert sorted(env.closed) == [0, 1, 2, 3]
    assert all(t.num_turns == 2 and t.finished for t in trajs)


def test_inkling2_sliding_window_chunked_attention_matches_exact() -> None:
    pytest.importorskip("mlx_vlm")
    from test_inkling2_mini import _make_tiny_inkling2_loop

    from metalrl.models.inkling2_mini import _differentiable_inkling2

    model = _make_tiny_inkling2_loop()
    lm = model.language_model
    ids = mx.array([[(i % 100) + 1 for i in range(24)]], dtype=mx.int32)
    mx.random.seed(33)
    weights = mx.random.normal((1, 24, lm.config.hidden_size)).astype(mx.float32)

    # 1. Exact forward match across the entire looped backbone (sliding + global layers)
    with _differentiable_inkling2(lm, attn_query_chunk_size=8, min_chunk_seq_len=9999):
        h_full = lm.model(ids, cache=None, skip_final_norm=False)
        mx.eval(h_full)
    with _differentiable_inkling2(lm, attn_query_chunk_size=8, min_chunk_seq_len=8):
        h_chunk = lm.model(ids, cache=None, skip_final_norm=False)
        mx.eval(h_chunk)
    assert mx.max(mx.abs(h_full - h_chunk)).item() < 1e-5

    # 2. Exact per-layer backward gradient match on both sliding-window (0) and global (5) layers
    x = mx.random.normal((1, 24, lm.config.hidden_size)).astype(mx.float32)
    for layer_idx in (0, 5):
        attn = lm.model.layers[layer_idx].self_attn

        def _attn_loss(xx: mx.array, _attn=attn) -> mx.array:
            return mx.sum(_attn(xx) * weights)

        with _differentiable_inkling2(lm, attn_query_chunk_size=8, min_chunk_seq_len=9999):
            g_full = mx.grad(_attn_loss)(x)
            mx.eval(g_full)
        with _differentiable_inkling2(lm, attn_query_chunk_size=8, min_chunk_seq_len=8):
            g_chunk = mx.grad(_attn_loss)(x)
            mx.eval(g_chunk)
        assert mx.allclose(g_full, g_chunk, atol=1e-5, rtol=1e-5).item()

    # 3. Full looped backbone value_and_grad parity
    def _loss_fn(lang_m) -> mx.array:
        h = lang_m.model(ids, cache=None, skip_final_norm=False)
        return mx.sum(h.astype(mx.float32) * weights)

    with _differentiable_inkling2(lm, attn_query_chunk_size=8, min_chunk_seq_len=9999):
        l_full, grads_full = nn.value_and_grad(lm, _loss_fn)(lm)
        mx.eval(l_full, grads_full)
    with _differentiable_inkling2(lm, attn_query_chunk_size=8, min_chunk_seq_len=8):
        l_chunk, grads_chunk = nn.value_and_grad(lm, _loss_fn)(lm)
        mx.eval(l_chunk, grads_chunk)

    assert abs(float(l_full.item()) - float(l_chunk.item())) < 1e-3
    flat_full = dict(tree_flatten(grads_full))
    flat_chunk = dict(tree_flatten(grads_chunk))
    assert set(flat_full.keys()) == set(flat_chunk.keys())
    for k in flat_full:
        a = flat_full[k].astype(mx.float32).reshape(-1)
        b = flat_chunk[k].astype(mx.float32).reshape(-1)
        denom = float((mx.linalg.norm(a) * mx.linalg.norm(b)).item())
        if denom > 1e-6:
            cos = float(mx.sum(a * b).item()) / denom
            assert cos > 0.9999, f"grad cosine mismatch on {k}: {cos}"


def test_trainer_dynamic_sampling_filters_zero_var_and_resamples() -> None:
    class _SelectiveRollout(RolloutEngine):
        def generate(
            self, prompts: Sequence[PromptItem], config: RolloutConfig
        ) -> list[Trajectory]:
            out: list[Trajectory] = []
            for p in prompts:
                for i in range(config.group_size):
                    text = "good" if (p.ground_truth == "mixed" and i % 2 == 0) else "bad"
                    out.append(
                        Trajectory(
                            prompt_id=p.prompt_id,
                            prompt_tokens=p.prompt_tokens,
                            completion_tokens=[10 + i],
                            completion_text=text,
                            old_logprobs=[-0.5],
                        )
                    )
            return out

    class _ExactV(Verifier):
        def score(self, prompt: PromptItem, trajectory: Trajectory) -> float:
            del prompt
            return 1.0 if trajectory.completion_text == "good" else 0.0

    seen_batches: list[RolloutBatch] = []

    class _CaptureLearner(Learner):
        def update(self, batch: RolloutBatch, config: TrainConfig, dist) -> float:
            del config, dist
            seen_batches.append(batch)
            return 0.0

    cfg = TrainConfig(
        num_steps=1,
        prompts_per_step=1,
        verifier_workers=1,
        dynamic_sampling=True,
        max_dynamic_resample_rounds=2,
        rollout=RolloutConfig(group_size=4),
        optimizer=OptimizerConfig(),
    )
    trainer = RLVRTrainer(cfg, _SelectiveRollout(), _ExactV(), _CaptureLearner())

    p_zero = PromptItem(
        prompt_id="zero_var", prompt_text="z", prompt_tokens=[1], ground_truth="all_bad"
    )
    p_good = PromptItem(
        prompt_id="active_g", prompt_text="g", prompt_tokens=[2], ground_truth="mixed"
    )

    def _provider(step: int) -> list[PromptItem]:
        return [p_zero] if step == 1 else [p_good]

    history = trainer.train(_provider)
    m = history[0]
    assert m.extra["filtered_zero_var_groups"] == 1.0
    assert m.extra["dynamic_resample_rounds"] == 1.0
    assert m.extra["active_group_frac"] == pytest.approx(0.5)
    # Learner must ONLY receive the informative `active_g` group!
    assert len(seen_batches) == 1
    assert {t.prompt_id for t in seen_batches[0].trajectories} == {"active_g"}


def test_container_pool_warm_acquire_replenish_and_close() -> None:
    spawned: list[str] = []
    removed: list[str] = []

    class _MockContainerPool(ContainerPool):
        def _spawn_container(self, image: str, workdir: str) -> str:
            cid = f"cid_{len(spawned)}_{image}"
            spawned.append(cid)
            return cid

        def _force_rm(self, cid: str) -> None:
            removed.append(cid)

    pool = _MockContainerPool("podman", pool_size=2)
    assert pool.warm("python:3.12-slim", "/workspace") == 2
    assert len(spawned) == 2

    c1 = pool.acquire("python:3.12-slim", "/workspace")
    assert c1 == "cid_0_python:3.12-slim"
    # Wait briefly for async replenishment thread
    deadline = time.perf_counter() + 1.0
    while len(spawned) < 3 and time.perf_counter() < deadline:
        time.sleep(0.01)
    assert len(spawned) >= 3

    pool.close()
    # Remaining standby containers must be torn down cleanly
    assert len(removed) >= 1
    assert c1 not in removed
