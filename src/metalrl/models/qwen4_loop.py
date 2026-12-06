"""Looped-Qwen4-35B-A3B (Open-Channel v4 Sidecar + Adaptive Depth) for MetalRL.

Implements bit-exact Open-Channel v4 (`delta_rms_match=True`, `s_hat_mode="rms_match"`)
recurrent depth looping compatible with `sliderforthewin/Looped-Qwen4-35B-A3B`
(`mlx/default_t3` / `mlx/default_t2` sidecars), paired with a lightweight trainable
`AdaptiveDepthRouter` for turn/episode-level depth selection (`T in {1, 2, 3}`) under RLVR.
"""

from __future__ import annotations

import gc
import json
import math
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as mx_optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from metalrl.config import TrainConfig
from metalrl.distributed import DistContext
from metalrl.loss import chunked_rlvr_head_backward
from metalrl.models.qwen4_moe import _differentiable_qwen4, load_qwen4_35b
from metalrl.optim import HybridMuonAdamW
from metalrl.rollout.decoding import slice_trajectory_for_training
from metalrl.trainer import Learner
from metalrl.types import RolloutBatch, Trajectory

RMS_EPS = 1e-6


def rms_match(src: mx.array, ref: mx.array, eps: float = RMS_EPS) -> mx.array:
    """Match per-stream RMS of `src` to `ref` along the last axis in FP32."""
    src_f = src.astype(mx.float32)
    ref_f = ref.astype(mx.float32)
    src_rms = mx.sqrt(mx.mean(src_f * src_f, axis=-1, keepdims=True) + eps)
    ref_rms = mx.sqrt(mx.mean(ref_f * ref_f, axis=-1, keepdims=True) + eps)
    return src_f * (ref_rms / src_rms)


@dataclass(frozen=True)
class LoopAdapterConfig:
    """Configuration parsed from `loop_adapter_mlx.json`."""

    num_passes: int = 3
    core_start: int = 12
    core_end: int = 28
    hc_count: int = 4
    hidden_size: int = 2048
    mixer_layers: tuple[int, ...] = (15, 19, 23, 27)
    mixer_source: str = "core_exit"
    s_hat_mode: str = "rms_match"
    delta_rms_match: bool = True
    rank: int = 128

    @property
    def core_len(self) -> int:
        return self.core_end - self.core_start

    @property
    def stream_dim(self) -> int:
        return self.hc_count * self.hidden_size

    @classmethod
    def from_json(cls, path: Path) -> LoopAdapterConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            num_passes=int(raw.get("num_passes", 3)),
            core_start=int(raw.get("core_start", 12)),
            core_end=int(raw.get("core_end", 28)),
            hc_count=int(raw.get("hc_count", 4)),
            hidden_size=int(raw.get("hidden_size", 2048)),
            mixer_layers=tuple(int(x) for x in raw.get("mixer_layers", [15, 19, 23, 27])),
            mixer_source=str(raw.get("mixer_source", "core_exit")),
            s_hat_mode=str(raw.get("s_hat_mode", "rms_match")),
            delta_rms_match=bool(raw.get("delta_rms_match", True)),
            rank=int(raw.get("rank", 128)),
        )


class GroupedRMSNorm(nn.Module):
    """Per-stream grouped RMSNorm matching `Qwen4ExpTextRMSNorm` (`1.0 + weight`)."""

    def __init__(self, hc_count: int, hidden_size: int, eps: float = RMS_EPS) -> None:
        super().__init__()
        self.weight = mx.zeros((hc_count, hidden_size), dtype=mx.float32)
        self.eps = eps

    def __call__(self, x4: mx.array) -> mx.array:
        xf = x4.astype(mx.float32)
        inv_rms = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + self.eps)
        return xf * inv_rms * (1.0 + self.weight.astype(mx.float32))


class Qwen4WorkspaceEntry(nn.Module):
    """Open-Channel v4 4-stream recurrent entry gate at `core_start`."""

    def __init__(
        self,
        hc_count: int = 4,
        hidden_size: int = 2048,
        rank: int = 128,
        max_extra_passes: int = 2,
        s_hat_mode: str = "rms_match",
        delta_rms_match: bool = True,
    ) -> None:
        super().__init__()
        self.hc_count = hc_count
        self.hidden_size = hidden_size
        self.stream_dim = hc_count * hidden_size
        self.rank = rank
        self.max_extra_passes = max_extra_passes
        self.s_hat_mode = s_hat_mode
        self.delta_rms_match = delta_rms_match

        self.norm_a = GroupedRMSNorm(hc_count, hidden_size)
        self.norm_s = GroupedRMSNorm(hc_count, hidden_size)
        self.entry_a_t = mx.zeros((2 * self.stream_dim, rank), dtype=mx.bfloat16)
        self.entry_b_t = mx.zeros((rank, self.stream_dim), dtype=mx.bfloat16)
        # Pre-folded per-pass tanh gates indexed by (pass_idx - 1) in [0, max_extra_passes - 1]
        self.gs_tanh = mx.zeros((max_extra_passes, hc_count, hidden_size), dtype=mx.float32)
        self.gm_tanh = mx.zeros((max_extra_passes, hc_count, hidden_size), dtype=mx.float32)

    def __call__(self, anchor: mx.array, s_prev: mx.array, pass_idx: int) -> mx.array:
        slot = min(max(pass_idx - 1, 0), self.max_extra_passes - 1)
        orig_dtype = anchor.dtype
        prefix = anchor.shape[:-1]
        af = anchor.reshape(*prefix, self.hc_count, self.hidden_size).astype(mx.float32)
        sf = s_prev.reshape(*prefix, self.hc_count, self.hidden_size).astype(mx.float32)
        ref_af = mx.stop_gradient(af) if self.delta_rms_match else af

        na = self.norm_a(af)
        ns = self.norm_s(sf)
        if self.s_hat_mode == "mul_ref_rms":
            s_hat = ns * mx.sqrt(mx.mean(ref_af * ref_af, axis=-1, keepdims=True) + RMS_EPS)
        else:
            s_hat = rms_match(ns, ref_af, eps=RMS_EPS)

        cat_flat = mx.concatenate(
            [ns.reshape(*prefix, self.stream_dim), na.reshape(*prefix, self.stream_dim)], axis=-1
        ).astype(self.entry_a_t.dtype)
        delta = ((cat_flat @ self.entry_a_t) @ self.entry_b_t).astype(mx.float32)
        delta4 = delta.reshape(*prefix, self.hc_count, self.hidden_size)

        gs_eff = self.gs_tanh[slot].astype(mx.float32)
        gm_eff = self.gm_tanh[slot].astype(mx.float32)
        if self.delta_rms_match:
            delta_scaled = rms_match(delta4, ref_af, eps=RMS_EPS)
            out = af + gs_eff * (s_hat - af) + gm_eff * delta_scaled
        else:
            out = af + gs_eff * (s_hat - af) + gm_eff * delta4
        return out.reshape(*prefix, self.stream_dim).astype(orig_dtype)


class Qwen4CrossPassMixer(nn.Module):
    """Open-Channel v4 4-stream cross-pass residual bridge at QSA macro-block boundaries."""

    def __init__(
        self,
        hc_count: int = 4,
        hidden_size: int = 2048,
        rank: int = 128,
        max_extra_passes: int = 2,
        delta_rms_match: bool = True,
    ) -> None:
        super().__init__()
        self.hc_count = hc_count
        self.hidden_size = hidden_size
        self.stream_dim = hc_count * hidden_size
        self.rank = rank
        self.max_extra_passes = max_extra_passes
        self.delta_rms_match = delta_rms_match

        self.norm = GroupedRMSNorm(hc_count, hidden_size)
        self.mix_a_t = mx.zeros((self.stream_dim, rank), dtype=mx.bfloat16)
        self.mix_b_t = mx.zeros((rank, self.stream_dim), dtype=mx.bfloat16)
        self.gamma_tanh = mx.zeros((max_extra_passes, hc_count, hidden_size), dtype=mx.float32)
        self.one_plus_dkappa_tanh = mx.ones(
            (max_extra_passes, hc_count, hidden_size), dtype=mx.float32
        )

    def __call__(self, x: mx.array, m_prev: mx.array, pass_idx: int) -> mx.array:
        slot = min(max(pass_idx - 1, 0), self.max_extra_passes - 1)
        orig_dtype = x.dtype
        prefix = x.shape[:-1]
        m4 = m_prev.reshape(*prefix, self.hc_count, self.hidden_size)
        u_flat = self.norm(m4).reshape(*prefix, self.stream_dim).astype(self.mix_a_t.dtype)
        delta4 = ((u_flat @ self.mix_a_t) @ self.mix_b_t).astype(mx.float32).reshape(
            *prefix, self.hc_count, self.hidden_size
        )
        x4 = x.reshape(*prefix, self.hc_count, self.hidden_size).astype(mx.float32)
        g_eff = self.gamma_tanh[slot].astype(mx.float32)
        scale_eff = self.one_plus_dkappa_tanh[slot].astype(mx.float32)
        if self.delta_rms_match:
            delta_scaled = rms_match(delta4, mx.stop_gradient(x4), eps=RMS_EPS)
            out = scale_eff * x4 + g_eff * delta_scaled
        else:
            out = scale_eff * x4 + g_eff * delta4
        return out.reshape(*prefix, self.stream_dim).astype(orig_dtype)


class Qwen4LoopSidecar(nn.Module):
    """Complete Open-Channel v4 sidecar for Qwen4-35B-A3B (`mlx/default_t3`)."""

    def __init__(self, cfg: LoopAdapterConfig) -> None:
        super().__init__()
        self.cfg = cfg
        max_extra = max(1, cfg.num_passes - 1)
        self.workspace_entry = Qwen4WorkspaceEntry(
            hc_count=cfg.hc_count,
            hidden_size=cfg.hidden_size,
            rank=cfg.rank,
            max_extra_passes=max_extra,
            s_hat_mode=cfg.s_hat_mode,
            delta_rms_match=cfg.delta_rms_match,
        )
        self.mixers: dict[str, Qwen4CrossPassMixer] = {
            f"l{lid}": Qwen4CrossPassMixer(
                hc_count=cfg.hc_count,
                hidden_size=cfg.hidden_size,
                rank=cfg.rank,
                max_extra_passes=max_extra,
                delta_rms_match=cfg.delta_rms_match,
            )
            for lid in cfg.mixer_layers
        }

    @classmethod
    def from_dir(cls, sidecar_dir: str | Path) -> Qwen4LoopSidecar:
        root = Path(sidecar_dir)
        cfg_path = root / "loop_adapter_mlx.json"
        weights_path = root / "loop_adapter_mlx.safetensors"
        cfg = LoopAdapterConfig.from_json(cfg_path)
        w = mx.load(str(weights_path))
        # Infer rank directly from entry_a_t if present
        if "workspace_entry.entry_a_t" in w:
            rank = int(w["workspace_entry.entry_a_t"].shape[1])
            cfg = LoopAdapterConfig(
                num_passes=cfg.num_passes,
                core_start=cfg.core_start,
                core_end=cfg.core_end,
                hc_count=cfg.hc_count,
                hidden_size=cfg.hidden_size,
                mixer_layers=cfg.mixer_layers,
                mixer_source=cfg.mixer_source,
                s_hat_mode=cfg.s_hat_mode,
                delta_rms_match=cfg.delta_rms_match,
                rank=rank,
            )
        sidecar = cls(cfg)
        sidecar.load_sidecar_weights(w)
        return sidecar

    def load_sidecar_weights(self, weights: dict[str, mx.array]) -> None:
        max_extra = max(1, self.cfg.num_passes - 1)
        we = self.workspace_entry
        we.norm_a.weight = weights["workspace_entry.norm_a.weight"].astype(mx.float32)
        we.norm_s.weight = weights["workspace_entry.norm_s.weight"].astype(mx.float32)
        we.entry_a_t = weights["workspace_entry.entry_a_t"].astype(mx.bfloat16)
        we.entry_b_t = weights["workspace_entry.entry_b_t"].astype(mx.bfloat16)

        gs_list = []
        gm_list = []
        for p in range(1, max_extra + 1):
            gs_list.append(weights[f"pass.{p}.workspace_entry.gs_tanh"].astype(mx.float32))
            gm_key = f"pass.{p}.workspace_entry.gm_tanh"
            if gm_key in weights:
                gm_list.append(weights[gm_key].astype(mx.float32))
            else:
                gm_list.append(mx.tanh(weights[f"pass.{p}.workspace_entry.gm"].astype(mx.float32)))
        we.gs_tanh = mx.stack(gs_list, axis=0)
        we.gm_tanh = mx.stack(gm_list, axis=0)

        for lid in self.cfg.mixer_layers:
            m = self.mixers[f"l{lid}"]
            m.norm.weight = weights[f"mixer.{lid}.norm.weight"].astype(mx.float32)
            m.mix_a_t = weights[f"mixer.{lid}.mix_a_t"].astype(mx.bfloat16)
            m.mix_b_t = weights[f"mixer.{lid}.mix_b_t"].astype(mx.bfloat16)
            g_list = []
            dk_list = []
            for p in range(1, max_extra + 1):
                g_key = f"pass.{p}.mixer.{lid}.gamma_tanh"
                if g_key in weights:
                    g_list.append(weights[g_key].astype(mx.float32))
                else:
                    g_list.append(
                        mx.tanh(weights[f"pass.{p}.mixer.{lid}.gamma"].astype(mx.float32))
                    )
                dk_key = f"pass.{p}.mixer.{lid}.one_plus_dkappa_tanh"
                if dk_key in weights:
                    dk_list.append(weights[dk_key].astype(mx.float32))
                else:
                    raw_dk = weights[f"pass.{p}.mixer.{lid}.one_plus_dkappa"].astype(mx.float32)
                    dk_list.append(1.0 + mx.tanh(raw_dk - 1.0))
            m.gamma_tanh = mx.stack(g_list, axis=0)
            m.one_plus_dkappa_tanh = mx.stack(dk_list, axis=0)


class AdaptiveDepthRouter(nn.Module):
    """Lightweight RLVR-trainable router choosing reasoning depth `T in depths` from prelude state."""

    def __init__(
        self,
        stream_dim: int = 8192,
        hidden_dim: int = 256,
        depths: Sequence[int] = (1, 2, 3),
    ) -> None:
        super().__init__()
        self.depths = tuple(int(d) for d in depths)
        self.hidden_dim = int(hidden_dim)
        self.norm = nn.RMSNorm(stream_dim, eps=RMS_EPS)
        self.fc1 = nn.Linear(stream_dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, len(self.depths), bias=True)
        # Small non-zero weight init so fc1 receives prompt-discriminative gradients from Step 1
        # while keeping initial depth probabilities near-uniform (~[0.33, 0.33, 0.33]).
        self.fc2.weight = mx.random.normal(self.fc2.weight.shape, dtype=mx.float32) * 0.05
        self.fc2.bias = mx.zeros_like(self.fc2.bias)

    def logits_from_anchor(self, anchor: mx.array) -> mx.array:
        """Compute depth logits `[B, len(depths)]` from prelude `anchor` `[B, S, stream_dim]`."""
        # Combine full-prompt mean pooling + causal final token, then L2-normalize to unit sphere
        # (||pooled||_2 == 1 and ||h||_2 <= 1) so AdamW updates are muP-stable regardless of stream_dim=8192.
        anc = mx.stop_gradient(anchor).astype(mx.float32)
        pooled = 0.5 * mx.mean(anc, axis=1) + 0.5 * anc[:, -1, :]
        pooled = self.norm(pooled)
        pooled = pooled / (mx.sqrt(mx.sum(pooled * pooled, axis=-1, keepdims=True)) + 1e-6)
        h = nn.silu(self.fc1(pooled))
        h = h / (mx.sqrt(mx.sum(h * h, axis=-1, keepdims=True)) + 1e-6)
        return self.fc2(h)

    def choose_depth(
        self,
        anchor: mx.array,
        *,
        greedy: bool = False,
        temperature: float = 1.0,
    ) -> tuple[int, float, list[float]]:
        """Sample or argmax a depth `T` for a single episode (`B=1`)."""
        logits = self.logits_from_anchor(anchor)[0]
        scaled = logits / max(temperature, 1e-4)
        log_probs = scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)
        probs = mx.exp(log_probs)
        mx.eval(probs, log_probs)
        probs_list = [float(x) for x in probs.tolist()]
        if greedy:
            idx = int(mx.argmax(logits).item())
        else:
            idx = int(mx.random.categorical(scaled).item())
        return self.depths[idx], float(log_probs[idx].item()), probs_list

    def depth_log_prob(self, anchor: mx.array, chosen_depth: int) -> mx.array:
        """Differentiable scalar log-probability of `chosen_depth` for RLVR policy gradient."""
        idx = self.depths.index(int(chosen_depth))
        logits = self.logits_from_anchor(anchor)[0]
        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        return log_probs[idx]


class PassLoRALinear(nn.Module):
    """Per-pass low-rank adapter that is 100% bypassed on `pass_idx == 0` (`T=1`).

    Guarantees bit-exact zero forgetting on Pass 0 while giving `L12..27` layers dedicated
    weights for `pass_idx >= 1` (`T=2, 3, ...`) so recurrent states can be processed without
    OOD collapse and loop gates can genuinely open.
    """

    def __init__(
        self,
        base_linear: nn.Module,
        *,
        rank: int = 16,
        alpha: float = 32.0,
        max_extra_passes: int = 2,
    ) -> None:
        super().__init__()
        self.base = base_linear
        self.base.freeze()
        w = base_linear.weight
        out_dim, in_dim = int(w.shape[0]), int(w.shape[1])
        self.rank = int(rank)
        self.scale = float(alpha) / max(1, self.rank)
        self.max_extra_passes = int(max_extra_passes)
        self._active_pass_idx = 0
        std = 1.0 / math.sqrt(in_dim)
        self.lora_a = (
            mx.random.normal((self.max_extra_passes, in_dim, self.rank), dtype=mx.float32) * std
        )
        self.lora_b = mx.zeros((self.max_extra_passes, self.rank, out_dim), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        base_out = self.base(x)
        if self._active_pass_idx <= 0:
            return base_out
        slot = min(self._active_pass_idx - 1, self.max_extra_passes - 1)
        x_f = x.astype(mx.float32)
        delta = (x_f @ self.lora_a[slot]) @ self.lora_b[slot]
        return base_out + (delta * self.scale).astype(base_out.dtype)


# Out-of-band registry mapping id(core_decoder_layer) -> wrapped PassLoRALinear modules.
# Avoids registering duplicate child references inside MLX nn.Module parameter trees
# (nn.Module inherits from dict in MLX and is unhashable).
_PASS_LORA_CACHE: dict[int, tuple[PassLoRALinear, ...]] = {}


def _set_layer_pass_idx(layer: nn.Module, pass_idx: int) -> None:
    mods = _PASS_LORA_CACHE.get(id(layer))
    if mods:
        for m in mods:
            m._active_pass_idx = pass_idx


def attach_pass_lora_to_core(
    base_inner: Any,
    cfg: LoopAdapterConfig,
    *,
    rank: int = 16,
    alpha: float = 32.0,
    max_extra_passes: int = 2,
) -> tuple[int, int]:
    """Wrap core `L12..27` attention, shared-expert, and MoE-router projections with `PassLoRALinear`."""
    wrapped_count = 0
    total_params = 0
    for lid in range(cfg.core_start, cfg.core_end):
        layer = base_inner.layers[lid]
        layer_mods: list[PassLoRALinear] = []

        def _wrap(parent: Any, attr: str) -> None:
            nonlocal wrapped_count, total_params
            if parent is None or not hasattr(parent, attr):
                return
            orig = getattr(parent, attr)
            if isinstance(orig, PassLoRALinear):
                layer_mods.append(orig)
                return
            if not hasattr(orig, "weight") or getattr(orig, "weight", None) is None:
                return
            pl = PassLoRALinear(
                orig, rank=rank, alpha=alpha, max_extra_passes=max_extra_passes
            )
            setattr(parent, attr, pl)
            layer_mods.append(pl)
            wrapped_count += 1
            total_params += pl.lora_a.size + pl.lora_b.size

        if getattr(layer, "is_linear", False):
            lin = getattr(layer, "linear_attn", None)
            for attr in ("in_proj_qkv", "in_proj_z", "out_proj"):
                _wrap(lin, attr)
        else:
            attn = getattr(layer, "self_attn", None)
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                _wrap(attn, attr)

        mlp = getattr(layer, "mlp", None)
        _wrap(mlp, "gate")  # 256-expert MoE router: enables per-pass expert specialization
        shared = getattr(mlp, "shared_expert", None)
        for attr in ("gate_proj", "up_proj", "down_proj"):
            _wrap(shared, attr)

        if layer_mods:
            _PASS_LORA_CACHE[id(layer)] = tuple(layer_mods)

    return wrapped_count, total_params


def unlock_sidecar_gates(
    sidecar: Qwen4LoopSidecar,
    *,
    gs_scale: float = 12.0,
    gamma_scale: float = 20.0,
    max_abs: float = 0.85,
) -> dict[str, float]:
    """Scale near-closed (~1.5% / ~0.1%) sidecar gates so Pass >= 1 receives real recurrent signal."""
    if gs_scale > 1.0:
        sidecar.workspace_entry.gs_tanh = mx.clip(
            sidecar.workspace_entry.gs_tanh.astype(mx.float32) * float(gs_scale),
            -max_abs,
            max_abs,
        )
    if gamma_scale > 1.0:
        for mixer in sidecar.mixers.values():
            mixer.gamma_tanh = mx.clip(
                mixer.gamma_tanh.astype(mx.float32) * float(gamma_scale),
                -max_abs,
                max_abs,
            )
    mx.eval(sidecar.parameters())
    return {
        "gs_abs_mean": float(mx.mean(mx.abs(sidecar.workspace_entry.gs_tanh)).item()),
        "gamma_abs_mean": float(
            sum(float(mx.mean(mx.abs(m.gamma_tanh)).item()) for m in sidecar.mixers.values())
            / max(1, len(sidecar.mixers))
        ),
    }


def sidecar_gate_stats(lm: LoopedQwen4LanguageModel) -> dict[str, float]:
    """Return live gate opening magnitudes & Pass-LoRA norms for audit telemetry."""
    sc = lm.model.sidecar
    gs_mean = float(mx.mean(mx.abs(sc.workspace_entry.gs_tanh.astype(mx.float32))).item())
    gm_mean = float(mx.mean(mx.abs(sc.workspace_entry.gm_tanh.astype(mx.float32))).item())
    gamma_mean = sum(
        float(mx.mean(mx.abs(m.gamma_tanh.astype(mx.float32))).item()) for m in sc.mixers.values()
    ) / max(1, len(sc.mixers))
    lora_b_sq = 0.0
    lora_b_cnt = 0
    for lid in range(sc.cfg.core_start, sc.cfg.core_end):
        mods = _PASS_LORA_CACHE.get(id(lm.model.base.layers[lid]))
        if mods:
            for m in mods:
                lora_b_sq += float(mx.sum(m.lora_b.astype(mx.float32) ** 2).item())
                lora_b_cnt += m.lora_b.size
    return {
        "gs_abs_mean": round(gs_mean, 5),
        "gm_abs_mean": round(gm_mean, 5),
        "gamma_abs_mean": round(gamma_mean, 5),
        "straight_through_pct": round((1.0 - gs_mean) * 100.0, 2),
        "pass_lora_b_rms": round((lora_b_sq / max(1, lora_b_cnt)) ** 0.5, 6),
    }


def save_loop_checkpoint(lm: LoopedQwen4LanguageModel, path: str | Path) -> Path:
    """Save compact safetensors checkpoint containing Sidecar, DepthRouter, and any PassLoRA weights."""
    save_dict: dict[str, mx.array] = {}
    for k, v in tree_flatten(lm.model.sidecar.parameters()):
        save_dict[f"sidecar.{k}"] = v
    if lm.depth_router is not None:
        for k, v in tree_flatten(lm.depth_router.parameters()):
            save_dict[f"depth_router.{k}"] = v
    cfg = lm.model.sidecar.cfg
    for lid in range(cfg.core_start, cfg.core_end):
        layer = lm.model.base.layers[lid]
        for name, mod in layer.named_modules():
            if isinstance(mod, PassLoRALinear):
                save_dict[f"pass_lora.l{lid}.{name}.lora_a"] = mod.lora_a
                save_dict[f"pass_lora.l{lid}.{name}.lora_b"] = mod.lora_b
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out_path), save_dict)
    return out_path


def load_loop_checkpoint(lm: LoopedQwen4LanguageModel, path: str | Path) -> None:
    """Load Sidecar, DepthRouter, and PassLoRA weights saved by `save_loop_checkpoint`."""
    loaded = mx.load(str(path))
    sc_items = [(k[len("sidecar.") :], v) for k, v in loaded.items() if k.startswith("sidecar.")]
    dr_items = [
        (k[len("depth_router.") :], v) for k, v in loaded.items() if k.startswith("depth_router.")
    ]
    if sc_items:
        lm.model.sidecar.update(tree_unflatten(sc_items))
    if dr_items and lm.depth_router is not None:
        lm.depth_router.update(tree_unflatten(dr_items))
    cfg = lm.model.sidecar.cfg
    for lid in range(cfg.core_start, cfg.core_end):
        layer = lm.model.base.layers[lid]
        for name, mod in layer.named_modules():
            if isinstance(mod, PassLoRALinear):
                ka = f"pass_lora.l{lid}.{name}.lora_a"
                kb = f"pass_lora.l{lid}.{name}.lora_b"
                if ka in loaded:
                    mod.lora_a = loaded[ka]
                if kb in loaded:
                    mod.lora_b = loaded[kb]
    mx.eval(lm.trainable_parameters())


class LoopedQwen4InnerModel(nn.Module):
    """Wraps `Qwen4ExpModel` to execute Prelude -> Core x T (with Open-Channel v4) -> Coda."""

    def __init__(
        self,
        base_inner: Any,
        sidecar: Qwen4LoopSidecar,
        *,
        num_passes: int = 3,
        max_passes: int | None = None,
    ) -> None:
        super().__init__()
        self.base = base_inner
        self.sidecar = sidecar
        self.active_num_passes = int(num_passes)
        self.max_passes = max(
            int(sidecar.cfg.num_passes),
            int(max_passes if max_passes is not None else num_passes),
        )

    def _run_core_pass(
        self,
        hidden_states: mx.array,
        inputs: mx.array,
        caches: list[Any],
        fa_mask: Any,
        ssm_mask: Any,
        position_ids: Any,
        *,
        pass_idx: int,
        m_prev: mx.array | None,
    ) -> mx.array:
        cfg = self.sidecar.cfg
        mixer_set = set(cfg.mixer_layers)
        for lid in range(cfg.core_start, cfg.core_end):
            if pass_idx > 0 and lid in mixer_set and m_prev is not None:
                hidden_states = self.sidecar.mixers[f"l{lid}"](hidden_states, m_prev, pass_idx)
            layer = self.base.layers[lid]
            _set_layer_pass_idx(layer, pass_idx)
            cache_idx = (
                lid
                if pass_idx == 0
                else len(self.base.layers) + (pass_idx - 1) * cfg.core_len + (lid - cfg.core_start)
            )
            layer_cache = caches[cache_idx] if cache_idx < len(caches) else None
            layer_mask = ssm_mask if layer.is_linear else fa_mask
            hidden_states = layer(
                hidden_states,
                inputs,
                mask=layer_mask,
                cache=layer_cache,
                position_ids=position_ids,
            )
        return hidden_states

    def forward_prelude(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        position_ids: Any = None,
    ) -> tuple[mx.array, Any, Any, list[Any]]:
        import mlx_vlm.models.qwen4_exp.language as q4_lang

        cfg = self.sidecar.cfg
        total_caches = len(self.base.layers) + (self.max_passes - 1) * cfg.core_len
        if cache is None:
            cache = [None] * total_caches

        hidden_states = self.base.embed_tokens(inputs)
        hidden_states = mx.tile(hidden_states, (1, 1, self.base.args.hc_count))
        fa_mask = q4_lang._create_qwen4_exp_attention_mask(hidden_states, cache[self.base.fa_idx])
        ssm_mask = q4_lang._create_qwen3_5_ssm_mask(hidden_states, cache[self.base.ssm_idx])

        for lid in range(0, cfg.core_start):
            layer = self.base.layers[lid]
            layer_mask = ssm_mask if layer.is_linear else fa_mask
            hidden_states = layer(
                hidden_states,
                inputs,
                mask=layer_mask,
                cache=cache[lid],
                position_ids=position_ids,
            )
        return hidden_states, fa_mask, ssm_mask, cache

    def __call__(
        self,
        inputs: mx.array,
        inputs_embeds: mx.array | None = None,
        mask: mx.array | None = None,
        cache: list[Any] | None = None,
        position_ids: mx.array | None = None,
        num_passes: int | None = None,
        **kwargs: Any,
    ) -> mx.array:
        del inputs_embeds, mask, kwargs
        import mlx_vlm.models.qwen4_exp.language as q4_lang

        cfg = self.sidecar.cfg
        passes = int(num_passes if num_passes is not None else self.active_num_passes)
        passes = max(1, min(passes, self.max_passes))

        total_caches = len(self.base.layers) + (self.max_passes - 1) * cfg.core_len
        if cache is None:
            cache = [None] * total_caches

        # Handle batched prefill row-by-row (matching Qwen4ExpModel's singleton-invariant contract)
        if inputs.shape[0] > 1 and inputs.shape[1] > 1 and cache[0] is not None:
            from mlx_vlm.models.qwen4_exp.language import (
                BatchQSAKVCache,
                _extract_row_cache,
                _restore_batch_padding_metadata,
            )

            row_outputs = []
            row_caches: list[list[Any]] = [[] for _ in range(len(cache))]
            batch_offsets = []
            for entry in cache:
                off = getattr(entry, "offset", None)
                if isinstance(off, mx.array) and off.ndim > 0 and off.size >= inputs.shape[0]:
                    batch_offsets.append(off[: inputs.shape[0]])
                else:
                    batch_offsets.append(None)

            for row in range(inputs.shape[0]):
                cur_cache = []
                for entry in cache:
                    if entry is None:
                        cur_cache.append(None)
                    elif isinstance(entry, BatchQSAKVCache):
                        cur_cache.append(entry.extract(row))
                    else:
                        cur_cache.append(_extract_row_cache(entry, row))
                row_out = self(
                    inputs[row : row + 1],
                    cache=cur_cache,
                    position_ids=position_ids,
                    num_passes=passes,
                )
                row_outputs.append(row_out)
                for idx, entry in enumerate(cur_cache):
                    row_caches[idx].append(entry)

            for idx, entries in enumerate(row_caches):
                if cache[idx] is not None and hasattr(cache[idx].__class__, "merge"):
                    cache[idx] = _restore_batch_padding_metadata(
                        cache[idx].__class__.merge(entries),
                        batch_offsets[idx],
                        inputs.shape[1],
                    )
            return mx.concatenate(row_outputs, axis=0)

        anchor, fa_mask, ssm_mask, cache = self.forward_prelude(
            inputs, cache=cache, position_ids=position_ids
        )

        # Pass 0: standard core L12..27
        hidden_states = self._run_core_pass(
            anchor,
            inputs,
            cache,
            fa_mask,
            ssm_mask,
            position_ids,
            pass_idx=0,
            m_prev=None,
        )
        s_prev = hidden_states

        # Extra passes p = 1..passes-1
        for p in range(1, passes):
            entry_h = self.sidecar.workspace_entry(anchor, s_prev, p)
            hidden_states = self._run_core_pass(
                entry_h,
                inputs,
                cache,
                fa_mask,
                ssm_mask,
                position_ids,
                pass_idx=p,
                m_prev=s_prev,
            )
            s_prev = hidden_states

        # Coda L28..39
        for lid in range(cfg.core_end, len(self.base.layers)):
            layer = self.base.layers[lid]
            layer_mask = ssm_mask if layer.is_linear else fa_mask
            hidden_states = layer(
                hidden_states,
                inputs,
                mask=layer_mask,
                cache=cache[lid],
                position_ids=position_ids,
            )

        return self.base.hyper_connection_mixer(hidden_states)


class LoopedQwen4LanguageModel(nn.Module):
    """Drop-in replacement for `model.language_model` with Looped Core & Adaptive Depth."""

    def __init__(
        self,
        base_lm: Any,
        sidecar: Qwen4LoopSidecar,
        depth_router: AdaptiveDepthRouter | None = None,
        *,
        num_passes: int = 3,
        max_passes: int | None = None,
    ) -> None:
        super().__init__()
        self.args = base_lm.args
        self.model = LoopedQwen4InnerModel(
            base_lm.model, sidecar, num_passes=num_passes, max_passes=max_passes
        )
        self.lm_head = getattr(base_lm, "lm_head", None)
        self.depth_router = depth_router
        self._base_lm = base_lm

    @property
    def active_num_passes(self) -> int:
        return self.model.active_num_passes

    @active_num_passes.setter
    def active_num_passes(self, value: int) -> None:
        self.model.active_num_passes = int(value)

    def make_cache(self) -> list[Any]:
        """Flat 72-slot MLX cache list: 40 base layers + (max_passes - 1) * 16 core layers."""
        import mlx_vlm.models.qwen4_exp.language as q4_lang

        base_caches = self._base_lm.make_cache()
        cfg = self.model.sidecar.cfg
        extra_caches: list[Any] = []
        for _ in range(1, self.model.max_passes):
            for lid in range(cfg.core_start, cfg.core_end):
                layer = self.model.base.layers[lid]
                if layer.is_linear:
                    extra_caches.append(q4_lang.ArraysCache(size=4 if "ple" in layer else 2))
                else:
                    extra_caches.append(q4_lang.QSAKVCache())
        return list(base_caches) + extra_caches

    def predict_depth(
        self,
        prompt_ids: mx.array,
        *,
        greedy: bool = False,
        temperature: float = 1.0,
    ) -> tuple[int, float, list[float]]:
        """Run prelude once to sample/select adaptive depth `T` for a prompt."""
        if self.depth_router is None:
            return self.active_num_passes, 0.0, []
        prelude_cache = self.make_cache()
        anchor, _, _, _ = self.model.forward_prelude(prompt_ids, cache=prelude_cache)
        res = self.depth_router.choose_depth(anchor, greedy=greedy, temperature=temperature)
        del prelude_cache, anchor
        return res

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        num_passes: int | None = None,
        **kwargs: Any,
    ) -> Any:
        from mlx_vlm.models.base import LanguageModelOutput

        out = self.model(inputs, cache=cache, num_passes=num_passes, **kwargs)
        if self.args.tie_word_embeddings:
            logits = self.model.base.embed_tokens.as_linear(out)
        else:
            logits = self.lm_head(out)
        return LanguageModelOutput(logits=logits)


def load_looped_qwen4_35b(
    model_path: str = "/Users/indenscale/.models/Qwen4-35B-A3B",
    sidecar_path: str = "/Users/indenscale/.models/Looped-Qwen4-35B-A3B/mlx/default_t3",
    *,
    num_passes: int = 3,
    max_passes: int | None = None,
    adaptive_depth: bool = True,
    train_mode: str = "sidecar",
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    gate_init_scale: float = 1.0,
    mixer_gate_init_scale: float = 1.0,
    offload_ngram: bool = True,
    wired_limit_gb: int = 240,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load Qwen4-35B-A3B wrapped with Open-Channel v4 Looped Sidecar & AdaptiveDepthRouter."""
    model, tokenizer, config = load_qwen4_35b(
        model_path,
        offload_ngram=offload_ngram,
        wired_limit_gb=wired_limit_gb,
    )
    sidecar = Qwen4LoopSidecar.from_dir(sidecar_path)
    eff_max_passes = max(
        sidecar.cfg.num_passes,
        int(max_passes if max_passes is not None else num_passes),
    )
    if gate_init_scale > 1.0 or mixer_gate_init_scale > 1.0:
        unlock_sidecar_gates(
            sidecar, gs_scale=gate_init_scale, gamma_scale=mixer_gate_init_scale
        )
    depth_router = (
        AdaptiveDepthRouter(
            stream_dim=sidecar.cfg.stream_dim,
            hidden_dim=256,
            depths=tuple(range(1, eff_max_passes + 1)),
        )
        if adaptive_depth
        else None
    )
    looped_lm = LoopedQwen4LanguageModel(
        model.language_model,
        sidecar,
        depth_router=depth_router,
        num_passes=num_passes,
        max_passes=eff_max_passes,
    )
    model.language_model = looped_lm

    if train_mode == "sidecar":
        model.freeze()
        looped_lm.model.sidecar.unfreeze()
        if looped_lm.depth_router is not None:
            looped_lm.depth_router.unfreeze()
    elif train_mode == "pass_lora":
        model.freeze()
        attach_pass_lora_to_core(
            looped_lm.model.base,
            sidecar.cfg,
            rank=lora_rank,
            alpha=lora_alpha,
            max_extra_passes=max(1, eff_max_passes - 1),
        )
        looped_lm.model.sidecar.unfreeze()
        if looped_lm.depth_router is not None:
            looped_lm.depth_router.unfreeze()
    elif train_mode == "full":
        # Base language_model already unfrozen with PLE/indexer/vision frozen by load_qwen4_35b
        looped_lm.model.sidecar.unfreeze()
        if looped_lm.depth_router is not None:
            looped_lm.depth_router.unfreeze()
    else:
        raise ValueError(
            f"Unsupported train_mode={train_mode!r}; expected 'sidecar', 'pass_lora', or 'full'"
        )

    mx.eval(looped_lm.trainable_parameters())
    mx.synchronize()
    mx.clear_cache()
    return model, tokenizer, config


def _forward_looped_qwen4_backbone(
    lang_model: LoopedQwen4LanguageModel,
    full_ids: mx.array,
    *,
    num_passes: int,
    gradient_checkpointing: bool,
) -> tuple[mx.array, mx.array]:
    """Run Looped Qwen4 backbone with layer-wise `mx.checkpoint`, returning `(hidden, anchor)`."""
    import mlx_vlm.models.qwen4_exp.language as q4_lang

    inner = lang_model.model
    base = inner.base
    sidecar = inner.sidecar
    cfg = sidecar.cfg
    passes = max(1, min(int(num_passes), inner.max_passes))

    inputs = full_ids[None, :]
    hidden_states = base.embed_tokens(inputs)
    hidden_states = mx.tile(hidden_states, (1, 1, base.args.hc_count))
    caches = lang_model.make_cache()
    fa_mask = q4_lang._create_qwen4_exp_attention_mask(hidden_states, caches[base.fa_idx])
    ssm_mask = q4_lang._create_qwen3_5_ssm_mask(hidden_states, caches[base.ssm_idx])

    def _apply_layer(h_in: mx.array, layer: nn.Module, *, pass_idx: int = 0) -> mx.array:
        layer_mask = ssm_mask if layer.is_linear else fa_mask

        def _fn(
            h: mx.array,
            ids_in: mx.array,
            _layer: nn.Module = layer,
            _mask: Any = layer_mask,
            _pass_idx: int = pass_idx,
        ):
            # Set pass_idx INSIDE checkpoint closure so backward recomputation uses exact pass slot!
            _set_layer_pass_idx(_layer, _pass_idx)
            fresh_cache = (
                q4_lang.ArraysCache(size=4 if "ple" in _layer else 2)
                if _layer.is_linear
                else q4_lang.QSAKVCache()
            )
            return _layer(
                h, mx.stop_gradient(ids_in), mask=_mask, cache=fresh_cache, position_ids=None
            )

        if gradient_checkpointing:
            if layer.trainable_parameters():
                return nn.utils.checkpoint(layer, _fn)(h_in, inputs)
            return mx.checkpoint(_fn)(h_in, inputs)
        return _fn(h_in, inputs)

    # Prelude L0..11
    for lid in range(0, cfg.core_start):
        hidden_states = _apply_layer(hidden_states, base.layers[lid], pass_idx=0)
    anchor = hidden_states

    # Pass 0: Core L12..27 (PassLoRA strictly bypassed -> bit-exact Pass 0!)
    for lid in range(cfg.core_start, cfg.core_end):
        hidden_states = _apply_layer(hidden_states, base.layers[lid], pass_idx=0)
    s_prev = hidden_states

    # Extra passes p = 1..passes-1 (PassLoRA active on slot p - 1!)
    mixer_set = set(cfg.mixer_layers)
    for p in range(1, passes):
        hidden_states = sidecar.workspace_entry(anchor, s_prev, p)
        m_prev = s_prev
        for lid in range(cfg.core_start, cfg.core_end):
            if lid in mixer_set:
                hidden_states = sidecar.mixers[f"l{lid}"](hidden_states, m_prev, p)
            hidden_states = _apply_layer(hidden_states, base.layers[lid], pass_idx=p)
        s_prev = hidden_states

    # Coda L28..39
    for lid in range(cfg.core_end, len(base.layers)):
        hidden_states = _apply_layer(hidden_states, base.layers[lid], pass_idx=0)

    return base.hyper_connection_mixer(hidden_states), anchor


class LoopedQwen4Learner(Learner):
    """RLVR learner for Looped-Qwen4-35B-A3B supporting sidecar/full training & Adaptive Depth."""

    def __init__(
        self,
        model: Any,
        optimizer: HybridMuonAdamW,
        *,
        depth_loss_weight: float = 1.0,
        depth_entropy_coef: float = 0.02,
        router_lr: float = 1e-4,
        router_weight_decay: float = 1e-2,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.depth_loss_weight = float(depth_loss_weight)
        self.depth_entropy_coef = float(depth_entropy_coef)
        # Dedicated balanced AdamW optimizer for AdaptiveDepthRouter so prompt features (fc1/fc2.weight)
        # learn at the exact same rate as fc2.bias and never pollute sidecar optimizer state.
        self.router_optimizer = mx_optim.AdamW(
            learning_rate=float(router_lr),
            weight_decay=float(router_weight_decay),
        )

    def update(self, batch: RolloutBatch, config: TrainConfig, dist: DistContext) -> float:
        loss, _ = self.update_with_metrics(batch, config, dist)
        return loss

    def update_with_metrics(
        self,
        batch: RolloutBatch,
        config: TrainConfig,
        dist: DistContext,
    ) -> tuple[float, dict[str, float]]:
        lm: LoopedQwen4LanguageModel = self.model.language_model
        prepared: list[tuple[Trajectory, list[int], list[float], list[float] | None, int]] = []
        # Map unique prompt_tokens -> (target_probs, sample_weight) for bounded Gibbs-KL router training
        router_targets: dict[tuple[int, ...], tuple[list[float], float]] = {}
        router_pg_items: list[tuple[Trajectory, int, float]] = []
        for t in batch.trajectories:
            if lm.depth_router is not None and self.depth_loss_weight > 0.0 and t.prompt_tokens:
                target_probs = t.metadata.get("depth_target_probs")
                if target_probs is not None:
                    pkey = tuple(t.prompt_tokens)
                    if pkey not in router_targets:
                        w_prompt = float(t.metadata.get("depth_sample_weight", 1.0))
                        router_targets[pkey] = ([float(p) for p in target_probs], w_prompt)
                else:
                    depth_adv = float(t.metadata.get("depth_advantage", t.advantage))
                    chosen_depth = int(t.metadata.get("chosen_depth", lm.active_num_passes))
                    if abs(depth_adv) >= 1e-8:
                        router_pg_items.append((t, chosen_depth, depth_adv))
            if not t.completion_tokens or abs(t.advantage) < 1e-8:
                continue
            if config.rollout.mask_truncated and t.truncated:
                continue
            comp_t, old_lp_t, mask_t, trainable_n = slice_trajectory_for_training(
                t, config.max_train_seq_len
            )
            if trainable_n > 0:
                prepared.append((t, comp_t, old_lp_t, mask_t, trainable_n))

        if not prepared and not router_targets and not router_pg_items:
            return 0.0, {
                "active_trajs": 0.0,
                "grad_norm": 0.0,
                "sidecar_grad_norm": 0.0,
                "router_grad_norm": 0.0,
            }

        total_active_tokens = sum(item[4] for item in prepared)
        tied = bool(lm.args.tie_word_embeddings)
        head_weight = lm.model.base.embed_tokens.weight if tied else lm.lm_head.weight
        trainable_top = lm.trainable_parameters()
        head_trainable = (
            bool(trainable_top.get("model", {}).get("base", {}).get("embed_tokens"))
            if tied
            else bool(trainable_top.get("lm_head"))
        )

        def _backbone_proxy_loss(
            lang_model: LoopedQwen4LanguageModel,
            full_ids: mx.array,
            prompt_len: int,
            comp_len: int,
            grad_h: mx.array,
            num_passes: int,
        ) -> mx.array:
            hidden, _ = _forward_looped_qwen4_backbone(
                lang_model,
                full_ids,
                num_passes=num_passes,
                gradient_checkpointing=config.gradient_checkpointing,
            )
            comp_hidden = hidden[0, prompt_len - 1 : prompt_len - 1 + comp_len, :]
            return mx.sum(
                comp_hidden.astype(mx.float32) * mx.stop_gradient(grad_h.astype(mx.float32))
            )

        backbone_vg = nn.value_and_grad(lm, _backbone_proxy_loss)

        acc_grads: Any = None
        acc_head_grad: mx.array | None = None
        total_loss = 0.0
        sum_clip = 0.0
        sum_kl = 0.0
        sum_ratio = 0.0
        sum_depth = 0.0

        if prepared:
            with _differentiable_qwen4(lm.model.base):
                for traj, comp_tokens, old_lp_list, mask_list, trainable_n in prepared:
                    prompt_len = len(traj.prompt_tokens)
                    comp_len = len(comp_tokens)
                    full_seq = traj.prompt_tokens + comp_tokens[:-1]
                    full_ids = mx.array(full_seq, dtype=mx.int32)
                    comp_ids = mx.array(comp_tokens, dtype=mx.int32)
                    old_lps = mx.array(old_lp_list, dtype=mx.float32)
                    mask_arr = (
                        mx.array(mask_list, dtype=mx.float32) if mask_list is not None else None
                    )
                    chosen_depth = int(traj.metadata.get("chosen_depth", lm.active_num_passes))
                    sum_depth += chosen_depth

                    traj_weight = (
                        trainable_n / max(1, total_active_tokens)
                        if config.loss_reduction == "token"
                        else 1.0 / len(prepared)
                    )

                    # Stage 1: Detached forward -> O(chunk * V) head backward
                    fwd_cache = lm.make_cache()
                    hidden_det = mx.stop_gradient(
                        lm.model(full_ids[None, :], cache=fwd_cache, num_passes=chosen_depth)
                    )
                    comp_h_det = hidden_det[0, prompt_len - 1 : prompt_len - 1 + comp_len, :]
                    mx.eval(comp_h_det)
                    del hidden_det, fwd_cache

                    loss_val, grad_h, grad_w, m_t = chunked_rlvr_head_backward(
                        comp_h_det,
                        head_weight,
                        comp_ids,
                        old_lps,
                        traj.advantage,
                        loss_mask=mask_arr,
                        chunk_size=config.logprob_chunk_size,
                        clip_low=config.clip_low,
                        clip_high=config.clip_high,
                        tis_max_ratio=config.tis_max_ratio,
                        mis_ratio_min=config.mis_ratio_min,
                        mis_ratio_max=config.mis_ratio_max,
                        mis_seq_ratio_max=config.mis_seq_ratio_max,
                        loss_scale=traj_weight,
                        compute_weight_grad=head_trainable,
                    )
                    del comp_h_det

                    if m_t["seq_mis_rejected"] < 0.5:
                        if head_trainable and grad_w is not None:
                            acc_head_grad = (
                                grad_w if acc_head_grad is None else acc_head_grad + grad_w
                            )
                            mx.eval(acc_head_grad)
                            del grad_w

                        _, grads = backbone_vg(
                            lm,
                            full_ids,
                            prompt_len,
                            comp_len,
                            grad_h,
                            chosen_depth,
                        )
                        if acc_grads is None:
                            acc_grads = grads
                        else:
                            acc_grads = tree_map(lambda a, b: a + b, acc_grads, grads)
                        mx.eval(acc_grads)
                        del grads
                    else:
                        del grad_w
                    del grad_h
                    mx.clear_cache()

                    total_loss += loss_val
                    sum_clip += m_t["clip_frac"] * trainable_n
                    sum_kl += m_t["approx_kl"] * trainable_n
                    sum_ratio += m_t["ratio_mean"] * trainable_n

        # 1. Update Sidecar / Backbone via HybridMuonAdamW (purely on correctness advantage)
        sidecar_grad_norm = 0.0
        if acc_grads is not None or acc_head_grad is not None:
            if acc_grads is not None and "depth_router" in acc_grads:
                # Router is updated independently by self.router_optimizer below
                acc_grads = {k: v for k, v in acc_grads.items() if k != "depth_router"}
            if head_trainable and acc_head_grad is not None and acc_grads is not None:
                if tied:
                    emb_g = acc_grads["model"]["base"]["embed_tokens"]["weight"]
                    acc_grads["model"]["base"]["embed_tokens"]["weight"] = emb_g + acc_head_grad
                else:
                    acc_grads["lm_head"] = {"weight": acc_head_grad}

            if dist.is_distributed and acc_grads is not None:
                acc_grads = tree_map(lambda g: dist.all_mean(g), acc_grads)

            if acc_grads:
                sidecar_grad_norm = float(self.optimizer.update(lm, acc_grads))
            del acc_grads, acc_head_grad
            gc.collect()
            mx.eval(lm.trainable_parameters())
            mx.synchronize()
            mx.clear_cache()

        # 2. Update AdaptiveDepthRouter via bounded Gibbs-KL target loss (or fallback expected PG)
        #    using dedicated balanced AdamW so logits remain strictly bounded and prompt-discriminative.
        depth_loss_val = 0.0
        router_grad_norm = 0.0
        n_router_updates = 0
        if lm.depth_router is not None and (router_targets or router_pg_items):
            acc_router_grads: Any = None
            anchor_cache: dict[tuple[int, ...], mx.array] = {}

            def _get_anchor(pkey: tuple[int, ...]) -> mx.array:
                anc = anchor_cache.get(pkey)
                if anc is None:
                    p_cache = lm.make_cache()
                    p_ids = mx.array([list(pkey)], dtype=mx.int32)
                    anc_raw, _, _, _ = lm.model.forward_prelude(p_ids, cache=p_cache)
                    anc = mx.stop_gradient(anc_raw)
                    mx.eval(anc)
                    del p_cache, anc_raw
                    anchor_cache[pkey] = anc
                return anc

            if router_targets:
                def _router_kl_loss(
                    r: AdaptiveDepthRouter, anc: mx.array, target_q: mx.array, w: float
                ) -> mx.array:
                    logits = r.logits_from_anchor(anc)[0]
                    log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                    # Cross-entropy H(q*, p) -> gradient wrt logits is strictly bounded: p - q* in [-1, 1]
                    ce = -mx.sum(target_q * log_probs)
                    return self.depth_loss_weight * float(w) * ce

                router_kl_vg = nn.value_and_grad(lm.depth_router, _router_kl_loss)
                norm_w = 1.0 / len(router_targets)
                for pkey, (q_list, sample_w) in router_targets.items():
                    anc = _get_anchor(pkey)
                    q_arr = mx.array(q_list, dtype=mx.float32)
                    d_loss, r_grads = router_kl_vg(lm.depth_router, anc, q_arr, sample_w * norm_w)
                    mx.eval(d_loss, r_grads)
                    depth_loss_val += float(d_loss.item())
                    n_router_updates += 1
                    acc_router_grads = (
                        r_grads
                        if acc_router_grads is None
                        else tree_map(lambda a, b: a + b, acc_router_grads, r_grads)
                    )
            else:
                def _router_pg_loss(
                    r: AdaptiveDepthRouter, anc: mx.array, d_idx: int, adv: float, w: float
                ) -> mx.array:
                    logits = r.logits_from_anchor(anc)[0]
                    log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                    probs = mx.exp(log_probs)
                    entropy = -mx.sum(probs * log_probs)
                    return (
                        self.depth_loss_weight
                        * float(w)
                        * (-float(adv) * log_probs[d_idx] - self.depth_entropy_coef * entropy)
                    )

                router_pg_vg = nn.value_and_grad(lm.depth_router, _router_pg_loss)
                r_weight = 1.0 / len(router_pg_items)
                for traj, chosen_depth, depth_adv in router_pg_items:
                    anc = _get_anchor(tuple(traj.prompt_tokens))
                    d_idx = lm.depth_router.depths.index(int(chosen_depth))
                    d_loss, r_grads = router_pg_vg(lm.depth_router, anc, d_idx, depth_adv, r_weight)
                    mx.eval(d_loss, r_grads)
                    depth_loss_val += float(d_loss.item())
                    n_router_updates += 1
                    acc_router_grads = (
                        r_grads
                        if acc_router_grads is None
                        else tree_map(lambda a, b: a + b, acc_router_grads, r_grads)
                    )
            del anchor_cache

            if acc_router_grads is not None:
                if dist.is_distributed:
                    acc_router_grads = tree_map(lambda g: dist.all_mean(g), acc_router_grads)
                flat_rg = [g.astype(mx.float32) for _, g in tree_flatten(acc_router_grads)]
                r_norm_sq = sum(float(mx.sum(g * g).item()) for g in flat_rg)
                router_grad_norm = r_norm_sq ** 0.5
                # Clip router grad norm at 1.0 for rock-solid bounded updates
                if router_grad_norm > 1.0:
                    scale = 1.0 / (router_grad_norm + 1e-6)
                    acc_router_grads = tree_map(lambda g: g * scale, acc_router_grads)
                self.router_optimizer.update(lm.depth_router, acc_router_grads)
                mx.eval(lm.depth_router.parameters(), self.router_optimizer.state)
                del acc_router_grads
                mx.clear_cache()
            total_loss += depth_loss_val

        combined_grad_norm = (sidecar_grad_norm ** 2 + router_grad_norm ** 2) ** 0.5
        return total_loss, {
            "active_trajs": float(len(prepared)),
            "router_trajs": float(n_router_updates),
            "depth_loss": float(depth_loss_val),
            "grad_norm": float(combined_grad_norm),
            "sidecar_grad_norm": float(sidecar_grad_norm),
            "router_grad_norm": float(router_grad_norm),
            "clip_frac": sum_clip / max(1, total_active_tokens),
            "ratio_mean": sum_ratio / max(1, total_active_tokens),
            "approx_kl": sum_kl / max(1, total_active_tokens),
            "mean_depth": sum_depth / max(1, len(prepared)) if prepared else 0.0,
        }

    def get_weights(self) -> object:
        return None
