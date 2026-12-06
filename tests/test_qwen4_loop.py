"""Unit tests for Looped-Qwen4 Open-Channel v4 sidecar and AdaptiveDepthRouter."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from metalrl.models.qwen4_loop import (
    AdaptiveDepthRouter,
    LoopAdapterConfig,
    PassLoRALinear,
    Qwen4CrossPassMixer,
    Qwen4LoopSidecar,
    Qwen4WorkspaceEntry,
)


def test_workspace_entry_and_mixer_zero_init_identity_and_grad() -> None:
    entry = Qwen4WorkspaceEntry(hc_count=4, hidden_size=16, rank=8, max_extra_passes=2)
    mixer = Qwen4CrossPassMixer(hc_count=4, hidden_size=16, rank=8, max_extra_passes=2)
    # Give small non-zero projection weights so gate gradients are non-zero
    entry.entry_a_t = mx.random.normal(entry.entry_a_t.shape).astype(mx.bfloat16) * 0.05
    entry.entry_b_t = mx.random.normal(entry.entry_b_t.shape).astype(mx.bfloat16) * 0.05
    mixer.mix_a_t = mx.random.normal(mixer.mix_a_t.shape).astype(mx.bfloat16) * 0.05
    mixer.mix_b_t = mx.random.normal(mixer.mix_b_t.shape).astype(mx.bfloat16) * 0.05

    anchor = mx.random.normal((1, 5, 64)).astype(mx.bfloat16)
    s_prev = mx.random.normal((1, 5, 64)).astype(mx.bfloat16)

    # At zero init (gs_tanh=0, gm_tanh=0), entry returns anchor exactly
    out_entry = entry(anchor, s_prev, pass_idx=1)
    mx.eval(out_entry)
    assert float(mx.max(mx.abs(out_entry - anchor)).item()) < 1e-4

    # At zero init (gamma_tanh=0, one_plus_dkappa_tanh=1), mixer returns x exactly
    out_mix = mixer(anchor, s_prev, pass_idx=1)
    mx.eval(out_mix)
    assert float(mx.max(mx.abs(out_mix - anchor)).item()) < 1e-4

    # Gradients flow cleanly into sidecar gates
    sidecar = Qwen4LoopSidecar(
        LoopAdapterConfig(num_passes=3, hc_count=4, hidden_size=16, mixer_layers=(15,), rank=8)
    )
    sidecar.workspace_entry = entry
    sidecar.mixers["l15"] = mixer

    def loss_fn(sc: Qwen4LoopSidecar) -> mx.array:
        y = sc.workspace_entry(anchor, s_prev, pass_idx=1)
        z = sc.mixers["l15"](y, s_prev, pass_idx=2)
        return mx.mean(z.astype(mx.float32) ** 2)

    val, grads = nn.value_and_grad(sidecar, loss_fn)(sidecar)
    mx.eval(val, grads)
    ge = grads["workspace_entry"]
    gm = grads["mixers"]["l15"]
    assert float(mx.abs(ge["gs_tanh"]).sum().item()) > 0.0
    assert float(mx.abs(ge["gm_tanh"]).sum().item()) > 0.0
    assert float(mx.abs(gm["gamma_tanh"]).sum().item()) > 0.0
    assert float(mx.abs(gm["one_plus_dkappa_tanh"]).sum().item()) > 0.0


def test_adaptive_depth_router_sampling_and_grad() -> None:
    router = AdaptiveDepthRouter(stream_dim=64, hidden_dim=16, depths=(1, 2, 3))
    anchor = mx.random.normal((1, 8, 64)).astype(mx.bfloat16)

    depth, lp, probs = router.choose_depth(anchor, greedy=False)
    assert depth in (1, 2, 3)
    assert len(probs) == 3
    assert abs(sum(probs) - 1.0) < 1e-4
    assert lp <= 0.0

    def pg_loss(r: AdaptiveDepthRouter) -> mx.array:
        return -1.5 * r.depth_log_prob(anchor, 3)

    val, grads = nn.value_and_grad(router, pg_loss)(router)
    mx.eval(val, grads)
    assert float(mx.abs(grads["fc2"]["bias"]).sum().item()) > 0.0


def test_load_real_mlx_sidecar_if_present() -> None:
    sidecar_dir = Path("/Users/indenscale/.models/Looped-Qwen4-35B-A3B/mlx/default_t3")
    if not sidecar_dir.exists():
        return
    sidecar = Qwen4LoopSidecar.from_dir(sidecar_dir)
    assert sidecar.cfg.num_passes == 3
    assert sidecar.cfg.core_start == 12
    assert sidecar.cfg.core_end == 28
    assert sidecar.cfg.mixer_layers == (15, 19, 23, 27)
    assert sidecar.workspace_entry.entry_a_t.shape == (16384, 128)
    assert sidecar.workspace_entry.gs_tanh.shape == (2, 4, 2048)
    assert sidecar.mixers["l15"].mix_a_t.shape == (8192, 128)
    assert sidecar.mixers["l27"].gamma_tanh.shape == (2, 4, 2048)


def test_pass_lora_linear_bit_exact_pass0_and_slot_isolated_grad() -> None:
    base = nn.Linear(32, 16, bias=False)
    pl = PassLoRALinear(base, rank=4, alpha=8.0, max_extra_passes=2)
    x = mx.random.normal((2, 5, 32)).astype(mx.bfloat16)

    # Zero-init B -> identity even on pass 1
    pl._active_pass_idx = 1
    y_init = pl(x)
    y_base = base(x)
    mx.eval(y_init, y_base)
    assert float(mx.max(mx.abs(y_init - y_base)).item()) < 1e-5

    # Perturb lora_b for pass 1 & pass 2 differently
    pl.lora_b = mx.random.normal(pl.lora_b.shape, dtype=mx.float32) * 0.2
    mx.eval(pl.lora_b)

    # Pass 0 MUST stay 100% bit-exact to frozen base!
    pl._active_pass_idx = 0
    y_p0 = pl(x)
    mx.eval(y_p0)
    assert float(mx.max(mx.abs(y_p0 - y_base)).item()) == 0.0

    # Pass 1 and Pass 2 MUST differ from base and from each other
    pl._active_pass_idx = 1
    y_p1 = pl(x)
    pl._active_pass_idx = 2
    y_p2 = pl(x)
    mx.eval(y_p1, y_p2)
    assert float(mx.max(mx.abs(y_p1 - y_base)).item()) > 1e-3
    assert float(mx.max(mx.abs(y_p2 - y_p1)).item()) > 1e-3

    # Gradients flow ONLY into active pass slot (pass 2 -> slot 1), NOT base or slot 0
    def loss_p2(m: PassLoRALinear) -> mx.array:
        m._active_pass_idx = 2
        return mx.mean(m(x).astype(mx.float32) ** 2)

    _, grads = nn.value_and_grad(pl, loss_p2)(pl)
    mx.eval(grads)
    assert not grads.get("base")
    assert float(mx.abs(grads["lora_b"][0]).sum().item()) == 0.0
    assert float(mx.abs(grads["lora_b"][1]).sum().item()) > 0.0

    # Verify gradients survive nn.utils.checkpoint (mx.checkpoint alone drops closure params!)
    def ckpt_loss(m: PassLoRALinear) -> mx.array:
        def _fn(h: mx.array) -> mx.array:
            m._active_pass_idx = 2
            return m(h)

        return mx.mean(nn.utils.checkpoint(m, _fn)(x).astype(mx.float32) ** 2)

    _, ckpt_grads = nn.value_and_grad(pl, ckpt_loss)(pl)
    mx.eval(ckpt_grads)
    assert float(mx.abs(ckpt_grads["lora_b"][0]).sum().item()) == 0.0
    assert float(mx.abs(ckpt_grads["lora_b"][1]).sum().item()) > 0.0
