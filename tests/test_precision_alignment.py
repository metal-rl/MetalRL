"""Tests for train-inference precision alignment diagnostics, MIS masking, and parity."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
import pytest

from metalrl.config import OptimizerConfig, RolloutConfig, TrainConfig
from metalrl.distributed import init_distributed
from metalrl.loss import chunked_rlvr_head_backward, rlvr_policy_loss_with_metrics
from metalrl.models.mlx_lm_model import MLXLMLearner, MLXLMRolloutEngine
from metalrl.optim import HybridMuonAdamW
from metalrl.types import PromptItem, RolloutBatch


def test_rlvr_policy_loss_mis_token_masking_and_diagnostics() -> None:
    # Ratios: exp(0)=1.0, exp(2.0)~7.389 (above max), exp(-2.5)~0.082 (below min), exp(0.1)~1.105
    old_lp = mx.array([-1.0, -3.0, -1.0, -1.5], dtype=mx.float32)
    new_lp = mx.array([-1.0, -1.0, -3.5, -1.4], dtype=mx.float32)
    adv = mx.array([1.0, -1.0, 1.0, 1.0], dtype=mx.float32)
    mask = mx.array([1.0, 1.0, 1.0, 1.0], dtype=mx.float32)

    def _loss_only(nl: mx.array) -> mx.array:
        loss, _ = rlvr_policy_loss_with_metrics(
            nl,
            old_lp,
            adv,
            mask,
            clip_low=0.2,
            clip_high=0.28,
            tis_max_ratio=2.0,
            mis_ratio_min=0.2,
            mis_ratio_max=3.0,
        )
        return loss

    loss, metrics = rlvr_policy_loss_with_metrics(
        new_lp,
        old_lp,
        adv,
        mask,
        clip_low=0.2,
        clip_high=0.28,
        tis_max_ratio=2.0,
        mis_ratio_min=0.2,
        mis_ratio_max=3.0,
    )
    grad_nl = mx.grad(_loss_only)(new_lp)
    mx.eval(loss, grad_nl, *metrics.values())

    # 2 out of 4 tokens are outside [0.2, 3.0]
    assert abs(metrics["mis_mask_frac"].item() - 0.5) < 1e-6
    # Outlier tokens must have strictly zero gradient
    assert abs(grad_nl[1].item()) < 1e-7
    assert abs(grad_nl[2].item()) < 1e-7
    # In-bounds tokens retain non-zero gradient
    assert abs(grad_nl[0].item()) > 0.1
    assert abs(grad_nl[3].item()) > 0.1
    # Alignment diagnostics reflect raw unclipped train-infer discrepancy
    assert abs(metrics["ratio_min"].item() - math.exp(-2.5)) < 1e-4
    assert abs(metrics["ratio_max"].item() - math.exp(2.0)) < 1e-3
    assert abs(metrics["logp_abs_diff_max"].item() - 2.5) < 1e-5
    assert abs(metrics["logp_abs_diff_mean"].item() - ((0.0 + 2.0 + 2.5 + 0.1) / 4.0)) < 1e-5


def test_rlvr_policy_loss_decoupled_rollout_logprobs() -> None:
    # 3-policy mode: rollout != old, new == old (first step after stale/quantized rollout)
    rollout_lp = mx.array([-2.0, -4.0], dtype=mx.float32)
    old_lp = mx.array([-1.5, -1.0], dtype=mx.float32)
    new_lp = mx.array([-1.5, -1.0], dtype=mx.float32)
    adv = mx.array([1.0, 1.0], dtype=mx.float32)
    mask = mx.array([1.0, 1.0], dtype=mx.float32)

    loss, metrics = rlvr_policy_loss_with_metrics(
        new_lp,
        old_lp,
        adv,
        mask,
        clip_low=0.2,
        clip_high=0.28,
        tis_max_ratio=2.0,
        mis_ratio_max=5.0,
        rollout_logprobs=rollout_lp,
    )
    mx.eval(loss, *metrics.values())

    # Token 0: exp(0.5)~1.6487 (kept, weight=exp(0.5)), Token 1: exp(3.0)~20.085 (MIS-masked)
    expected_loss = -(math.exp(0.5) * 1.0) / 2.0
    assert abs(loss.item() - expected_loss) < 1e-5
    assert abs(metrics["mis_mask_frac"].item() - 0.5) < 1e-6
    assert abs(metrics["tis_clip_frac"].item() - 0.5) < 1e-6
    assert abs(metrics["ratio_min"].item() - math.exp(0.5)) < 1e-4


def test_chunked_rlvr_head_backward_seq_mis_rejection() -> None:
    mx.random.seed(123)
    hidden = mx.random.normal((6, 8)).astype(mx.float32)
    lm_head = mx.random.normal((16, 8)).astype(mx.float32)
    targets = mx.array([0, 1, 2, 3, 4, 5], dtype=mx.int32)
    # Artificially shift old_lps far away so seq geometric-mean ratio exceeds 1.5
    old_lps = mx.full((6,), -10.0, dtype=mx.float32)

    loss, grad_h, grad_w, metrics = chunked_rlvr_head_backward(
        hidden,
        lm_head,
        targets,
        old_lps,
        advantage=1.0,
        chunk_size=2,
        mis_seq_ratio_max=1.5,
        compute_weight_grad=True,
    )
    assert loss == 0.0
    assert metrics["seq_mis_rejected"] == 1.0
    assert metrics["seq_geo_ratio"] > 1.5
    assert mx.max(mx.abs(grad_h)).item() == 0.0
    assert grad_w is not None and mx.max(mx.abs(grad_w)).item() == 0.0


class _SimpleKVCache:
    """Minimal KV cache matching mlx-lm cache semantics for alignment testing."""

    def __init__(self) -> None:
        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.offset: int = 0

    def update_and_fetch(self, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
        if self.keys is None:
            self.keys, self.values = k, v
        else:
            self.keys = mx.concatenate([self.keys, k], axis=2)
            self.values = mx.concatenate([self.values, v], axis=2)
        self.offset = int(self.keys.shape[2])
        return self.keys, self.values


class _TinyCausalLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 2) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.RMSNorm(d_model)
        self.mlp1 = nn.Linear(d_model, d_model * 2, bias=False)
        self.mlp2 = nn.Linear(d_model * 2, d_model, bias=False)

    def __call__(
        self, x: mx.array, mask: object = None, cache: _SimpleKVCache | None = None
    ) -> mx.array:
        b, l_q, d = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).reshape(b, l_q, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(h).reshape(b, l_q, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(h).reshape(b, l_q, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        l_k = int(k.shape[2])
        scale = self.head_dim**-0.5
        scores = (q.astype(mx.float32) @ k.astype(mx.float32).transpose(0, 1, 3, 2)) * scale
        if l_q > 1:
            q_pos = mx.arange(l_k - l_q, l_k)[:, None]
            k_pos = mx.arange(l_k)[None, :]
            causal = k_pos > q_pos
            scores = mx.where(causal[None, None, :, :], mx.array(-1e9, dtype=mx.float32), scores)
        probs = mx.softmax(scores, axis=-1).astype(v.dtype)
        attn = (probs @ v).transpose(0, 2, 1, 3).reshape(b, l_q, d)
        x = x + self.o_proj(attn)
        x = x + self.mlp2(nn.silu(self.mlp1(self.norm2(x))))
        return x


class _TinyBackbone(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = [_TinyCausalLayer(d_model) for _ in range(n_layers)]
        self.norm = nn.RMSNorm(d_model)

    def __call__(self, inputs: mx.array, cache: list[_SimpleKVCache] | None = None) -> mx.array:
        h = self.embed_tokens(inputs)
        for idx, layer in enumerate(self.layers):
            layer_cache = cache[idx] if cache is not None else None
            h = layer(h, mask="causal", cache=layer_cache)
        return self.norm(h)


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 32, d_model: int = 16, n_layers: int = 2) -> None:
        super().__init__()
        self.model = _TinyBackbone(vocab_size, d_model, n_layers)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def make_cache(self) -> list[_SimpleKVCache]:
        return [_SimpleKVCache() for _ in self.model.layers]

    def __call__(self, inputs: mx.array, cache: list[_SimpleKVCache] | None = None) -> mx.array:
        return self.lm_head(self.model(inputs, cache=cache))


class _DummyTokenizer:
    eos_token_id = 31

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(i) for i in ids)


def test_zero_update_train_infer_alignment() -> None:
    """With identical weights, rollout logprobs and learner logprobs must closely align."""
    mx.random.seed(0)
    model = _TinyCausalLM(vocab_size=32, d_model=16, n_layers=2)
    mx.eval(model.parameters())

    tokenizer = _DummyTokenizer()
    rollout_engine = MLXLMRolloutEngine(model, tokenizer)
    rollout_cfg = RolloutConfig(
        group_size=2,
        max_new_tokens=12,
        temperature=1.0,
        top_p=1.0,
        prefill_chunk_size=3,
    )
    prompts = [PromptItem(prompt_id="p0", prompt_text="test", prompt_tokens=[1, 2, 3, 4, 5, 6])]
    trajectories = rollout_engine.generate(prompts, rollout_cfg)
    assert len(trajectories) == 2
    trajectories[0].advantage = 1.0
    trajectories[1].advantage = -1.0

    # Zero learning rate so update_with_metrics measures exact step-0 train-infer alignment.
    opt = HybridMuonAdamW(OptimizerConfig(muon_lr=0.0, adamw_lr=0.0))
    learner = MLXLMLearner(model, opt)
    train_cfg = TrainConfig(
        logprob_chunk_size=4,
        gradient_checkpointing=True,
        mis_ratio_min=0.5,
        mis_ratio_max=2.0,
        mis_seq_ratio_max=1.5,
    )
    _, metrics = learner.update_with_metrics(
        RolloutBatch(step=1, trajectories=trajectories),
        train_cfg,
        init_distributed("auto"),
    )

    assert metrics["logp_abs_diff_mean"] < 1e-3
    assert metrics["logp_abs_diff_max"] < 5e-3
    assert metrics["approx_kl"] < 1e-5
    assert 0.995 <= metrics["ratio_min"] <= metrics["ratio_max"] <= 1.005
    assert metrics["mis_mask_frac"] == 0.0
    assert metrics["seq_mis_reject_frac"] == 0.0


def test_config_mis_validation_and_verl_roundtrip() -> None:
    cfg = TrainConfig(
        tis_max_ratio=2.0,
        mis_ratio_min=0.2,
        mis_ratio_max=3.0,
        mis_seq_ratio_max=1.8,
    )
    cfg.validate()
    verl_dict = cfg.to_verl_dict()
    restored = TrainConfig.from_verl(verl_dict)
    assert restored.mis_ratio_min == 0.2
    assert restored.mis_ratio_max == 3.0
    assert restored.mis_seq_ratio_max == 1.8

    with pytest.raises(ValueError, match="mis_ratio_min"):
        TrainConfig(mis_ratio_min=3.0, mis_ratio_max=2.0).validate()

    with pytest.raises(ValueError, match="mis_seq_ratio_max"):
        TrainConfig(mis_seq_ratio_max=1.0).validate()
