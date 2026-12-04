"""Hybrid Muon (2D & batched 3D MoE matrices) + AdamW (1D/embeddings/routers) optimizer.

Uses fused Metal kernels for 8-bit blockwise momentum compression (1 byte/param + fp16 scales)
and unbiased IEEE-754 stochastic rounding for low-precision (FP16 / BF16) master weights.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from metalrl.config import OptimizerConfig
from metalrl.kernels import (
    QuantizedTensor8Bit,
    metal_dequantize_int8_block,
    metal_quantize_int8_block,
    metal_stochastic_round,
)

_ADAMW_NAME_HINTS = (
    "embed",
    "lm_head",
    "router",
    ".gate.",
    "_gate.",
    "gate_weight",
    "e_score",
    "norm",
    "bias",
    "conv1d",
    "sconv",
    "a_log",
    "dt_bias",
    "hyper_connection",
    "indexer",
    ".query",
    "message_queries",
    "rel_proj",
    "rel_scale",
    "q_scale",
    "sink_proj",
    "static_weight",
)


@dataclass(slots=True)
class ParameterGroups:
    """Partitioned parameter names for hybrid optimization."""

    muon: list[str] = field(default_factory=list)
    adamw: list[str] = field(default_factory=list)
    frozen: list[str] = field(default_factory=list)


def quantize_int8_block(x: mx.array, block_size: int = 128) -> QuantizedTensor8Bit:
    """Quantize an array into symmetric int8 blocks with fp16 per-block scales."""
    return metal_quantize_int8_block(x, block_size=block_size)


def dequantize_int8_block(qt: QuantizedTensor8Bit, dtype: mx.Dtype = mx.float32) -> mx.array:
    """Reconstruct a blockwise int8 tensor back to floating-point."""
    return metal_dequantize_int8_block(qt, dtype=dtype)


def stochastic_round(x_f32: mx.array, target_dtype: mx.Dtype) -> mx.array:
    """Unbiased stochastic rounding from float32 to bfloat16 or float16."""
    return metal_stochastic_round(x_f32, target_dtype)


def compute_grad_norm(flat_grads: dict[str, mx.array]) -> float:
    """Compute global L2 gradient norm in FP32 without materializing a full-tree copy."""
    if not flat_grads:
        return 0.0
    total_sq = 0.0
    for grad in flat_grads.values():
        g32 = grad.astype(mx.float32)
        sq = mx.sum(g32 * g32)
        mx.eval(sq)
        total_sq += float(sq.item())
    return math.sqrt(max(0.0, total_sq))


def clip_grad_norm(grads: Any, max_norm: float) -> tuple[Any, float]:
    """Clip a pytree of gradients by global L2 norm, returning `(clipped_grads, total_norm)`."""
    flat = dict(tree_flatten(grads))
    total_norm = compute_grad_norm(flat)
    if max_norm > 0.0 and total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-6)
        return tree_map(lambda g: g * scale, grads), total_norm
    return grads, total_norm


def classify_parameters(
    named_params: dict[str, mx.array],
    freeze_patterns: tuple[str, ...] = ("ngram", "ple"),
) -> ParameterGroups:
    """Partition parameters into Muon (2D/3D hidden/MoE matrices), AdamW, and frozen groups."""
    groups = ParameterGroups()
    for name, tensor in named_params.items():
        lower = name.lower()
        if any(pat in lower for pat in freeze_patterns):
            groups.frozen.append(name)
            continue
        if tensor.ndim in (2, 3) and not any(hint in lower for hint in _ADAMW_NAME_HINTS):
            groups.muon.append(name)
        else:
            groups.adamw.append(name)
    return groups


def newton_schulz_orthogonalize(g: mx.array, steps: int = 5, eps: float = 1e-7) -> mx.array:
    """Quintic Newton-Schulz iteration supporting 2D [M, N] and batched 3D [E, M, N] tensors."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.astype(mx.bfloat16)
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = mx.swapaxes(x, -2, -1)

    norm = mx.sqrt(mx.sum(x.astype(mx.float32) ** 2, axis=(-2, -1), keepdims=True)) + eps
    x = (x.astype(mx.float32) / norm).astype(mx.bfloat16)

    for _ in range(steps):
        a_mat = x @ mx.swapaxes(x, -2, -1)
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x

    if transposed:
        x = mx.swapaxes(x, -2, -1)
    return x


class HybridMuonAdamW:
    """Hybrid optimizer: 8-bit single-momentum Muon for hidden/MoE matrices, AdamW for the rest."""

    def __init__(self, config: OptimizerConfig) -> None:
        self.config = config
        self.step_count = 0
        self.last_grad_norm = 0.0
        self._muon_buf: dict[str, mx.array | QuantizedTensor8Bit] = {}
        self._adam_m: dict[str, mx.array | QuantizedTensor8Bit] = {}
        self._adam_v: dict[str, mx.array] = {}
        self._groups: ParameterGroups | None = None

    def _ensure_groups(self, flat_params: dict[str, mx.array]) -> ParameterGroups:
        if self._groups is None:
            self._groups = classify_parameters(
                flat_params,
                freeze_patterns=self.config.freeze_patterns,
            )
        return self._groups

    def _cast_param(self, x_f32: mx.array, orig_dtype: mx.Dtype) -> mx.array:
        if self.config.stochastic_rounding and orig_dtype in (mx.bfloat16, mx.float16):
            return stochastic_round(x_f32, orig_dtype)
        return x_f32.astype(orig_dtype)

    def update(self, model: nn.Module, gradients: dict) -> float:
        """Apply one hybrid Muon + AdamW step in-place, returning global pre-clip grad norm."""
        self.step_count += 1
        flat_params = dict(tree_flatten(model.trainable_parameters()))
        flat_grads = dict(tree_flatten(gradients))
        if isinstance(gradients, dict):
            gradients.clear()
        groups = self._ensure_groups(flat_params)

        muon_set = set(groups.muon)
        frozen_set = set(groups.frozen)
        use_8bit = self.config.state_bits == 8

        active_grads = {
            k: v for k, v in flat_grads.items() if k in flat_params and k not in frozen_set
        }
        grad_norm = compute_grad_norm(active_grads)
        self.last_grad_norm = grad_norm
        del active_grads

        max_norm = self.config.grad_clip_norm
        grad_scale = 1.0
        if max_norm is not None and max_norm > 0.0 and grad_norm > max_norm:
            grad_scale = max_norm / (grad_norm + 1e-6)

        beta1 = 0.9
        beta2 = 0.999
        eps = 1e-8
        bc1 = 1.0 - beta1**self.step_count
        bc2 = 1.0 - beta2**self.step_count

        for name in list(flat_params.keys()):
            param = flat_params.pop(name)
            grad = flat_grads.pop(name, None)
            if grad is None or name in frozen_set:
                continue

            orig_dtype = param.dtype
            g_f32 = grad.astype(mx.float32)
            if grad_scale != 1.0:
                g_f32 = g_f32 * grad_scale

            if name in muon_set:
                prev = self._muon_buf.get(name)
                if prev is None:
                    buf = g_f32
                elif isinstance(prev, QuantizedTensor8Bit):
                    buf = self.config.muon_momentum * dequantize_int8_block(prev) + g_f32
                else:
                    buf = self.config.muon_momentum * prev.astype(mx.float32) + g_f32

                state = (
                    quantize_int8_block(buf)
                    if use_8bit
                    else buf.astype(mx.bfloat16 if self.config.state_bits == 16 else mx.float32)
                )
                self._muon_buf[name] = state

                ortho = newton_schulz_orthogonalize(buf, steps=self.config.muon_ns_steps)
                scale = 0.2 * math.sqrt(max(param.shape[-2], param.shape[-1]))
                p_f32 = param.astype(mx.float32)
                if self.config.weight_decay > 0.0:
                    p_f32 = p_f32 * (1.0 - self.config.muon_lr * self.config.weight_decay)
                new_param = p_f32 - (self.config.muon_lr * scale) * ortho.astype(mx.float32)
                casted = self._cast_param(new_param, orig_dtype)
                if param.size >= 1_000_000:
                    if isinstance(state, QuantizedTensor8Bit):
                        mx.eval(casted, state.data, state.scales)
                    else:
                        mx.eval(casted, state)
                model.update(tree_unflatten([(name, casted)]))
            else:
                prev_m = self._adam_m.get(name)
                if prev_m is None:
                    m = (1.0 - beta1) * g_f32
                elif isinstance(prev_m, QuantizedTensor8Bit):
                    m = beta1 * dequantize_int8_block(prev_m) + (1.0 - beta1) * g_f32
                else:
                    m = beta1 * prev_m.astype(mx.float32) + (1.0 - beta1) * g_f32

                v = self._adam_v.get(name)
                if v is None:
                    v = (1.0 - beta2) * (g_f32 * g_f32)
                else:
                    v = beta2 * v + (1.0 - beta2) * (g_f32 * g_f32)

                state_m = quantize_int8_block(m) if use_8bit else m
                self._adam_m[name] = state_m
                # Keep second moment v in fp32 (AdamW params are <5% of model) to prevent underflow.
                self._adam_v[name] = v

                m_hat = m / bc1
                v_hat = v / bc2
                p_f32 = param.astype(mx.float32)
                if self.config.weight_decay > 0.0 and param.ndim >= 2:
                    p_f32 = p_f32 * (1.0 - self.config.adamw_lr * self.config.weight_decay)
                new_param = p_f32 - self.config.adamw_lr * m_hat / (mx.sqrt(v_hat) + eps)
                casted = self._cast_param(new_param, orig_dtype)
                if param.size >= 1_000_000:
                    if isinstance(state_m, QuantizedTensor8Bit):
                        mx.eval(casted, state_m.data, state_m.scales, v)
                    else:
                        mx.eval(casted, state_m, v)
                model.update(tree_unflatten([(name, casted)]))

            del param, grad, g_f32, casted

        return grad_norm

    def state_dict(self) -> tuple[dict[str, mx.array], dict[str, Any]]:
        """Serialize optimizer tensors and quantization metadata for safetensors checkpointing."""
        tensors: dict[str, mx.array] = {}
        quant_meta: dict[str, dict[str, Any]] = {}

        def _pack(prefix: str, store: dict[str, mx.array | QuantizedTensor8Bit]) -> None:
            for name, val in store.items():
                key = f"{prefix}.{name}"
                if isinstance(val, QuantizedTensor8Bit):
                    tensors[f"{key}.__qdata"] = val.data
                    tensors[f"{key}.__qscales"] = val.scales
                    quant_meta[key] = {
                        "shape": list(val.shape),
                        "pad": val.pad,
                        "block_size": val.block_size,
                    }
                else:
                    tensors[key] = val

        _pack("muon_buf", self._muon_buf)
        _pack("adam_m", self._adam_m)
        for name, val in self._adam_v.items():
            tensors[f"adam_v.{name}"] = val

        meta: dict[str, Any] = {
            "step_count": self.step_count,
            "state_bits": self.config.state_bits,
            "quant_meta": quant_meta,
        }
        return tensors, meta

    def load_state_dict(self, tensors: dict[str, mx.array], meta: dict[str, Any]) -> None:
        """Restore optimizer tensors and quantization metadata from a saved checkpoint."""
        self.step_count = int(meta.get("step_count", 0))
        quant_meta: dict[str, dict[str, Any]] = meta.get("quant_meta", {})
        self._muon_buf.clear()
        self._adam_m.clear()
        self._adam_v.clear()

        handled: set[str] = set()
        for qkey, qinfo in quant_meta.items():
            data = tensors[f"{qkey}.__qdata"]
            scales = tensors[f"{qkey}.__qscales"]
            handled.add(f"{qkey}.__qdata")
            handled.add(f"{qkey}.__qscales")
            qt = QuantizedTensor8Bit(
                data=data,
                scales=scales,
                shape=tuple(int(d) for d in qinfo["shape"]),
                pad=int(qinfo["pad"]),
                block_size=int(qinfo["block_size"]),
            )
            if qkey.startswith("muon_buf."):
                self._muon_buf[qkey[len("muon_buf.") :]] = qt
            elif qkey.startswith("adam_m."):
                self._adam_m[qkey[len("adam_m.") :]] = qt

        for key, val in tensors.items():
            if key in handled:
                continue
            if key.startswith("muon_buf."):
                self._muon_buf[key[len("muon_buf.") :]] = val
            elif key.startswith("adam_m."):
                self._adam_m[key[len("adam_m.") :]] = val
            elif key.startswith("adam_v."):
                self._adam_v[key[len("adam_v.") :]] = val
