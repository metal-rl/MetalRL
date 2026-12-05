from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from metalrl.checkpoint import latest_checkpoint, load_checkpoint, save_checkpoint
from metalrl.config import OptimizerConfig
from metalrl.kernels import (
    metal_dequantize_int8_block,
    metal_quantize_int8_block,
    metal_stochastic_round,
)
from metalrl.loss import chunked_logprobs, chunked_rlvr_head_backward, rlvr_policy_loss
from metalrl.optim import HybridMuonAdamW, clip_grad_norm


def test_metal_stochastic_rounding_bf16_and_fp16() -> None:
    base_bf16 = mx.ones((100_000,), dtype=mx.float32) + 1e-3
    sr_bf16 = metal_stochastic_round(base_bf16, mx.bfloat16, seed=123)
    mx.eval(sr_bf16)
    assert sr_bf16.dtype == mx.bfloat16
    assert abs(mx.mean(sr_bf16.astype(mx.float32)).item() - 1.001) < 3e-4

    base_fp16 = mx.ones((100_000,), dtype=mx.float32) + 2e-4
    sr_fp16 = metal_stochastic_round(base_fp16, mx.float16, seed=456)
    mx.eval(sr_fp16)
    assert sr_fp16.dtype == mx.float16
    assert abs(mx.mean(sr_fp16.astype(mx.float32)).item() - 1.0002) < 1e-4


def test_metal_int8_block_roundtrip_arbitrary_shape() -> None:
    mx.random.seed(9)
    x = mx.random.normal((7, 53)).astype(mx.float32)
    qt = metal_quantize_int8_block(x, block_size=128)
    recon = metal_dequantize_int8_block(qt, dtype=mx.float32)
    mx.eval(qt.data, qt.scales, recon)
    assert recon.shape == x.shape
    assert qt.data.dtype == mx.int8
    assert qt.scales.dtype == mx.float16
    assert mx.max(mx.abs(x - recon)).item() < 0.05


def test_chunked_rlvr_head_backward_matches_exact_autograd() -> None:
    mx.random.seed(11)
    seq_len, dim, vocab, unpadded = 19, 16, 40, 35
    h = mx.random.normal((seq_len, dim)).astype(mx.bfloat16)
    w = mx.random.normal((vocab, dim)).astype(mx.bfloat16)
    targets = mx.random.randint(0, unpadded, shape=(seq_len,), dtype=mx.int32)
    old_lps = mx.full((seq_len,), -3.5, dtype=mx.float32)
    mx.eval(h, w, targets, old_lps)

    def ref_loss(hh: mx.array, ww: mx.array) -> mx.array:
        lps = chunked_logprobs(
            hh,
            ww,
            targets,
            chunk_size=seq_len,
            softcap=30.0,
            unpadded_vocab_size=unpadded,
            promote_head_f32=True,
            checkpoint=False,
        )
        return rlvr_policy_loss(
            lps,
            old_lps,
            mx.full((seq_len,), 0.75, dtype=mx.float32),
            mx.ones((seq_len,), dtype=mx.float32),
            clip_low=0.2,
            clip_high=0.28,
            tis_max_ratio=2.0,
        )

    l_ref, (gh_ref, gw_ref) = mx.value_and_grad(ref_loss, argnums=(0, 1))(h, w)
    mx.eval(l_ref, gh_ref, gw_ref)

    l_new, gh_new, gw_new, metrics = chunked_rlvr_head_backward(
        h,
        w,
        targets,
        old_lps,
        0.75,
        chunk_size=5,
        softcap=30.0,
        unpadded_vocab_size=unpadded,
        promote_head_f32=True,
        clip_low=0.2,
        clip_high=0.28,
        tis_max_ratio=2.0,
    )
    assert gw_new is not None
    assert abs(l_ref.item() - l_new) < 1e-4
    assert mx.allclose(gh_ref.astype(mx.float32), gh_new.astype(mx.float32), atol=1e-3).item()
    assert mx.allclose(gw_ref.astype(mx.float32), gw_new.astype(mx.float32), atol=1e-3).item()
    assert "clip_frac" in metrics and "approx_kl" in metrics


def test_clip_grad_norm_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    class TinyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(8, 8, bias=True)

        def __call__(self, x: mx.array) -> mx.array:
            return self.proj(x)

    mx.random.seed(5)
    net = TinyNet()
    opt = HybridMuonAdamW(OptimizerConfig(muon_lr=1e-2, adamw_lr=1e-2, grad_clip_norm=0.5))

    x = mx.ones((4, 8), dtype=mx.float32)
    _, grads = nn.value_and_grad(net, lambda m: mx.sum(m(x) ** 2))(net)
    clipped, raw_norm = clip_grad_norm(grads, max_norm=0.5)
    mx.eval(clipped)
    assert raw_norm > 0.5

    gnorm = opt.update(net, grads)
    assert gnorm > 0.5
    assert opt.step_count == 1

    saved = save_checkpoint(tmp_path, step=7, model=net, optimizer=opt, trainable_only=True)
    assert latest_checkpoint(tmp_path) == saved

    net2 = TinyNet()
    opt2 = HybridMuonAdamW(OptimizerConfig(muon_lr=1e-2, adamw_lr=1e-2, grad_clip_norm=0.5))
    meta = load_checkpoint(saved, net2, opt2)
    assert meta["step"] == 7
    assert opt2.step_count == 1
    assert mx.array_equal(net.proj.weight, net2.proj.weight).item()
    assert set(opt._muon_buf.keys()) == set(opt2._muon_buf.keys())
    assert set(opt._adam_v.keys()) == set(opt2._adam_v.keys())


def test_metal_banded_mask_vjp_matches_reference() -> None:
    import pytest

    pytest.importorskip("mlx_vlm")
    import mlx_vlm.models.inkling2.language as ink2_lang

    from metalrl.models.inkling2_mini import (
        _diff_banded_additive_mask,
        _make_fast_diff_banded_mask,
    )

    mx.random.seed(21)
    b, lq, s_len, h, d_rel, rel_extent, sliding = 2, 12, 16, 4, 8, 6, 8
    q_offset = s_len - lq
    rel = mx.random.normal((b, lq, h, d_rel)).astype(mx.float32)
    proj = mx.random.normal((d_rel, rel_extent)).astype(mx.float32)
    weight = mx.random.normal((b, h, lq, s_len)).astype(mx.float32)
    shape_ref = mx.zeros((b, 2, s_len, 4), dtype=mx.float32)

    fast_fn = _make_fast_diff_banded_mask(ink2_lang.banded_additive_mask)

    def _ref_loss(r: mx.array, p: mx.array) -> mx.array:
        m = _diff_banded_additive_mask(r, p, q_offset, s_len, sliding, rel_extent)
        return mx.sum(mx.where(m > -1e20, m, 0.0) * weight)

    def _fast_loss(r: mx.array, p: mx.array) -> mx.array:
        m = fast_fn(r, p, q_offset, s_len, sliding, rel_extent, shape_ref=shape_ref)
        return mx.sum(mx.where(m > -1e20, m, 0.0) * weight)

    l_ref, (gr_ref, gp_ref) = mx.value_and_grad(_ref_loss, argnums=(0, 1))(rel, proj)
    l_fast, (gr_fast, gp_fast) = mx.value_and_grad(_fast_loss, argnums=(0, 1))(rel, proj)
    mx.eval(l_ref, gr_ref, gp_ref, l_fast, gr_fast, gp_fast)

    assert abs(float(l_ref.item()) - float(l_fast.item())) < 0.1
    assert mx.allclose(gr_ref, gr_fast, atol=1e-5).item()
    assert mx.allclose(gp_ref, gp_fast, atol=1e-5).item()
