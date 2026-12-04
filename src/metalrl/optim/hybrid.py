"""Hybrid Muon (2D & batched 3D MoE matrices) + AdamW (1D/embeddings/routers) optimizer.

Supports 8-bit blockwise momentum compression (1 byte/param + fp16 block scales) and
unbiased stochastic rounding for low-precision (FP16 / BF16) master weights.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

from metalrl.config import OptimizerConfig

_ADAMW_NAME_HINTS = (
    "embed",
    "lm_head",
    "router",
    ".gate.",
    "_gate.",
    "norm",
    "bias",
    "conv1d",
    "a_log",
    "dt_bias",
    "hyper_connection",
    "indexer",
)


@dataclass(slots=True)
class ParameterGroups:
    """Partitioned parameter names for hybrid optimization."""

    muon: list[str] = field(default_factory=list)
    adamw: list[str] = field(default_factory=list)
    frozen: list[str] = field(default_factory=list)


@dataclass(slots=True)
class QuantizedTensor8Bit:
    """Blockwise symmetric int8 tensor with float16 scales."""

    data: mx.array
    scales: mx.array
    shape: tuple[int, ...]
    pad: int
    block_size: int


def quantize_int8_block(x: mx.array, block_size: int = 128) -> QuantizedTensor8Bit:
    """Quantize an array into symmetric int8 blocks with fp16 per-block scales."""
    shape = x.shape
    flat = x.astype(mx.float32).reshape(-1)
    n = flat.shape[0]
    pad = (block_size - (n % block_size)) % block_size
    if pad > 0:
        flat = mx.pad(flat, [(0, pad)])
    blocks = flat.reshape(-1, block_size)
    max_abs = mx.max(mx.abs(blocks), axis=-1, keepdims=True)
    scales = mx.maximum(max_abs / 127.0, 1e-12)
    q = mx.round(mx.clip(blocks / scales, -127.0, 127.0)).astype(mx.int8)
    return QuantizedTensor8Bit(
        data=q,
        scales=scales.astype(mx.float16),
        shape=shape,
        pad=pad,
        block_size=block_size,
    )


def dequantize_int8_block(qt: QuantizedTensor8Bit, dtype: mx.Dtype = mx.float32) -> mx.array:
    """Reconstruct a blockwise int8 tensor back to floating-point."""
    flat = (qt.data.astype(mx.float32) * qt.scales.astype(mx.float32)).reshape(-1)
    if qt.pad > 0:
        flat = flat[: flat.shape[0] - qt.pad]
    return flat.reshape(qt.shape).astype(dtype)


def stochastic_round(x_f32: mx.array, target_dtype: mx.Dtype) -> mx.array:
    """Unbiased stochastic rounding from float32 to bfloat16 or float16."""
    if target_dtype == mx.float32:
        return x_f32
    if target_dtype == mx.bfloat16:
        # Exact IEEE-754 BF16 SR: add random 16-bit integer to lower mantissa bits.
        bits = x_f32.astype(mx.float32).view(mx.uint32)
        rand16 = mx.random.randint(0, 1 << 16, shape=bits.shape, dtype=mx.uint32)
        rounded = (bits + rand16) & mx.array(0xFFFF0000, dtype=mx.uint32)
        return rounded.view(mx.float32).astype(mx.bfloat16)
    if target_dtype == mx.float16:
        # Unbiased dithering scaled to FP16 ULP (~2^-10 * |x|, floored at subnormal step 2^-24).
        ulp = mx.maximum(mx.abs(x_f32) * (2.0**-10), 2.0**-24)
        noise = (mx.random.uniform(shape=x_f32.shape, dtype=mx.float32) - 0.5) * ulp
        return (x_f32 + noise).astype(mx.float16)
    return x_f32.astype(target_dtype)


def classify_parameters(
    named_params: dict[str, mx.array],
    freeze_patterns: tuple[str, ...] = ("ngram", "ple"),
) -> ParameterGroups:
    """Partition parameters into Muon (2D/3D expert matrices), AdamW, and frozen groups."""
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

    def update(self, model: nn.Module, gradients: dict) -> None:
        """Apply one hybrid Muon + AdamW step in-place, freeing old weights and grads per tensor."""
        self.step_count += 1
        flat_params = dict(tree_flatten(model.trainable_parameters()))
        flat_grads = dict(tree_flatten(gradients))
        if isinstance(gradients, dict):
            gradients.clear()
        groups = self._ensure_groups(flat_params)

        muon_set = set(groups.muon)
        frozen_set = set(groups.frozen)
        use_8bit = self.config.state_bits == 8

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
            if name in muon_set:
                prev = self._muon_buf.get(name)
                if prev is None:
                    buf = grad.astype(mx.float32)
                elif isinstance(prev, QuantizedTensor8Bit):
                    buf = self.config.muon_momentum * dequantize_int8_block(prev) + grad.astype(
                        mx.float32
                    )
                else:
                    buf = self.config.muon_momentum * prev + grad.astype(mx.float32)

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
                g_f32 = grad.astype(mx.float32)
                prev_m = self._adam_m.get(name)
                if prev_m is None:
                    m = (1.0 - beta1) * g_f32
                elif isinstance(prev_m, QuantizedTensor8Bit):
                    m = beta1 * dequantize_int8_block(prev_m) + (1.0 - beta1) * g_f32
                else:
                    m = beta1 * prev_m + (1.0 - beta1) * g_f32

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

            del param, grad, casted
