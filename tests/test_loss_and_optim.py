import mlx.core as mx
import mlx.nn as nn

from metalrl.config import OptimizerConfig
from metalrl.loss import chunked_logprobs, rlvr_policy_loss
from metalrl.optim import (
    HybridMuonAdamW,
    classify_parameters,
    dequantize_int8_block,
    newton_schulz_orthogonalize,
    quantize_int8_block,
    stochastic_round,
)


def test_chunked_logprobs_matches_full_projection() -> None:
    mx.random.seed(0)
    hidden = mx.random.normal((10, 16)).astype(mx.float16)
    lm_head = mx.random.normal((32, 16)).astype(mx.float16)
    targets = mx.array([0, 3, 7, 15, 31, 2, 4, 8, 9, 1], dtype=mx.int32)

    chunked = chunked_logprobs(hidden, lm_head, targets, chunk_size=3)
    full_logits = (hidden @ lm_head.T).astype(mx.float32)
    full_lp = full_logits - mx.logsumexp(full_logits, axis=-1, keepdims=True)
    expected = mx.take_along_axis(full_lp, targets[:, None], axis=-1).squeeze(-1)

    mx.eval(chunked, expected)
    assert mx.allclose(chunked, expected, atol=1e-5).item()


def test_rlvr_policy_loss_respects_tis_cap() -> None:
    old_lp = mx.array([-2.0, -2.0], dtype=mx.float32)
    new_lp = mx.array([0.0, -2.0], dtype=mx.float32)
    adv = mx.array([1.0, 1.0], dtype=mx.float32)
    mask = mx.array([1.0, 1.0], dtype=mx.float32)

    loss_capped = rlvr_policy_loss(
        new_lp, old_lp, adv, mask, clip_low=0.2, clip_high=10.0, tis_max_ratio=2.0
    )
    mx.eval(loss_capped)
    # Token 0 ratio exp(2)=7.389 is capped to 2.0; token 1 ratio is 1.0 -> mean loss = -1.5
    assert abs(loss_capped.item() - (-1.5)) < 1e-5


def test_classify_parameters_muon_adamw_frozen() -> None:
    params = {
        "layers.0.attn.q_proj.weight": mx.zeros((64, 64)),
        "layers.0.moe.switch_mlp.fc1.weight": mx.zeros((64, 128, 64)),
        "layers.0.moe.router.weight": mx.zeros((8, 64)),
        "layers.0.norm.weight": mx.zeros((64,)),
        "embed_tokens.weight": mx.zeros((1000, 64)),
        "ngram_table.weight": mx.zeros((2000, 64)),
    }
    groups = classify_parameters(params)
    assert set(groups.muon) == {
        "layers.0.attn.q_proj.weight",
        "layers.0.moe.switch_mlp.fc1.weight",
    }
    assert set(groups.adamw) == {
        "layers.0.moe.router.weight",
        "layers.0.norm.weight",
        "embed_tokens.weight",
    }
    assert groups.frozen == ["ngram_table.weight"]


def test_hybrid_muon_adamw_updates_2d_3d_and_1d() -> None:
    class TinyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(8, 8, bias=True)
            self.experts = mx.random.normal((4, 8, 8)).astype(mx.bfloat16)

        def __call__(self, x: mx.array) -> mx.array:
            return self.linear(x) + mx.sum(self.experts, axis=0) @ x.T

    mx.random.seed(42)
    model = TinyBlock()
    opt = HybridMuonAdamW(OptimizerConfig(muon_lr=1e-2, adamw_lr=1e-2))

    x = mx.ones((8, 8), dtype=mx.float32)

    def loss_fn(m: TinyBlock) -> mx.array:
        return mx.mean(m(x) ** 2)

    loss_before, grads = nn.value_and_grad(model, loss_fn)(model)
    opt.update(model, grads)
    loss_after = loss_fn(model)
    mx.eval(loss_before, loss_after)

    assert loss_after.item() < loss_before.item()
    ortho = newton_schulz_orthogonalize(mx.random.normal((3, 8, 8)))
    mx.eval(ortho)
    assert ortho.shape == (3, 8, 8)


def test_int8_block_quantization_and_stochastic_rounding() -> None:
    mx.random.seed(7)
    x = mx.random.normal((300,)).astype(mx.float32)
    qt = quantize_int8_block(x, block_size=128)
    recon = dequantize_int8_block(qt)
    mx.eval(qt.data, qt.scales, recon)
    assert qt.data.dtype == mx.int8
    assert qt.scales.dtype == mx.float16
    assert mx.max(mx.abs(x - recon)).item() < 0.05

    # Small 1e-4 update on 1.0 underflows deterministic BF16 (ULP=1/128~7.8e-3),
    # but stochastic rounding preserves the unbiased expectation across elements.
    base = mx.ones((20000,), dtype=mx.float32) + 1e-3
    det_mean = mx.mean(base.astype(mx.bfloat16).astype(mx.float32)).item()
    sr_mean = mx.mean(stochastic_round(base, mx.bfloat16).astype(mx.float32)).item()
    assert abs(det_mean - 1.0) < 1e-6
    assert abs(sr_mean - 1.001) < 5e-4
