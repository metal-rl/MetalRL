"""Custom Metal kernels via `mx.fast.metal_kernel` for low-precision RLVR training.

Provides shape-generic, single-pipeline Metal kernels (compiled once for all tensor shapes):
- `metal_stochastic_round`: Fused inline-RNG IEEE-754 stochastic rounding from FP32 to BF16/FP16
  without allocating temporary random buffers or forcing GPU sync.
- `metal_quantize_int8_block` / `metal_dequantize_int8_block`: Fused single-pass blockwise
  symmetric int8 quantization and dequantization for 8-bit Muon/AdamW optimizer states.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import mlx.core as mx

_SR_BF16_SRC = r"""
    const uint n = x_shape[0];
    uint idx = thread_position_in_grid.x;
    if (idx >= n) return;
    uint bits = as_type<uint>(x[idx]);
    // Preserve NaN / Inf untouched.
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        out[idx] = bfloat16_t(x[idx]);
        return;
    }
    // Fast PCG-style 32-bit hash from (idx, seed) -> 16-bit uniform random.
    uint state = idx * 747796405u + seed[0] * 2891336453u + 277803737u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    uint rand16 = ((word >> 22u) ^ word) & 0xFFFFu;
    uint rounded = (bits + rand16) & 0xFFFF0000u;
    out[idx] = bfloat16_t(as_type<float>(rounded));
"""

_SR_FP16_SRC = r"""
    const uint n = x_shape[0];
    uint idx = thread_position_in_grid.x;
    if (idx >= n) return;
    float val = x[idx];
    uint bits = as_type<uint>(val);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        out[idx] = half(val);
        return;
    }
    // Fast PCG-style 32-bit hash -> uniform u in [0, 1).
    uint state = idx * 747796405u + seed[0] * 2891336453u + 277803737u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    uint r = (word >> 22u) ^ word;
    // Exact IEEE-754 FP16 ULP for normal & subnormal ranges:
    // Normal FP16 exponent >= -14: ULP = 2^(exp - 10).
    // Subnormal FP16 (|val| < 2^-14): ULP = 2^-24.
    int exp_unbiased = int((bits >> 23u) & 0xFFu) - 127;
    float ulp;
    if (exp_unbiased < -14) {
        ulp = 5.960464477539063e-8f; // 2^-24
    } else {
        uint ulp_bits = uint(exp_unbiased - 10 + 127) << 23u;
        ulp = as_type<float>(ulp_bits);
    }
    float u = float(r & 0x00FFFFFFu) * (1.0f / 16777216.0f);
    float scaled = val / ulp;
    float floored = floor(scaled);
    float frac = scaled - floored;
    float res = (frac > u) ? (floored + 1.0f) * ulp : floored * ulp;
    out[idx] = half(res);
"""

_QUANT_INT8_BLOCK_SRC = r"""
    const uint n = x_shape[0];
    const uint num_blocks = (n + BLOCK_SIZE - 1u) / BLOCK_SIZE;
    uint blk = thread_position_in_grid.x;
    if (blk >= num_blocks) return;
    uint base = blk * BLOCK_SIZE;
    float max_abs = 0.0f;
    for (uint i = 0; i < BLOCK_SIZE; ++i) {
        uint idx = base + i;
        if (idx < n) {
            max_abs = max(max_abs, abs(float(x[idx])));
        }
    }
    float scale = max(max_abs / 127.0f, 1e-12f);
    half scale_h = half(scale);
    scales[blk] = scale_h;
    float inv_scale = 1.0f / max(float(scale_h), 1e-12f);
    for (uint i = 0; i < BLOCK_SIZE; ++i) {
        uint idx = base + i;
        float v = (idx < n) ? float(x[idx]) : 0.0f;
        float q = clamp(rint(v * inv_scale), -127.0f, 127.0f);
        q_out[base + i] = int8_t(int(q));
    }
"""

_DEQUANT_INT8_BLOCK_SRC = r"""
    const uint total = q_in_shape[0];
    uint idx = thread_position_in_grid.x;
    if (idx >= total) return;
    uint blk = idx / BLOCK_SIZE;
    float val = float(q_in[idx]) * float(scales[blk]);
    out[idx] = T(val);
"""

_BANDED_MASK_VJP_SRC = r"""
    const int B = cot_shape[0];
    const int H = cot_shape[1];
    const int LQ = cot_shape[2];
    const int S = cot_shape[3];
    const uint total = (uint)(B * LQ * H * REL_EXTENT);
    uint idx = thread_position_in_grid.x;
    if (idx >= total) return;
    int k = (int)(idx % REL_EXTENT);
    uint tmp = idx / REL_EXTENT;
    int h = (int)(tmp % H);
    tmp /= H;
    int i = (int)(tmp % LQ);
    int b = (int)(tmp / LQ);
    if (SLIDING > 0 && k >= SLIDING) {
        grad_rl[idx] = 0.0f;
        return;
    }
    int j = i + q_off[0] - k;
    if (j < 0 || j >= S) {
        grad_rl[idx] = 0.0f;
        return;
    }
    const size_t cidx = ((size_t)b * (size_t)H + (size_t)h) * (size_t)LQ * (size_t)S
                      + (size_t)i * (size_t)S + (size_t)j;
    grad_rl[idx] = float(cot[cidx]);
"""

_sr_bf16_kernel = mx.fast.metal_kernel(
    name="metalrl_sr_bf16_v1",
    input_names=["x", "seed"],
    output_names=["out"],
    source=_SR_BF16_SRC,
)

_sr_fp16_kernel = mx.fast.metal_kernel(
    name="metalrl_sr_fp16_v1",
    input_names=["x", "seed"],
    output_names=["out"],
    source=_SR_FP16_SRC,
)

_quant_int8_kernel = mx.fast.metal_kernel(
    name="metalrl_quant_int8_block_v1",
    input_names=["x"],
    output_names=["q_out", "scales"],
    source=_QUANT_INT8_BLOCK_SRC,
)

_dequant_int8_kernel = mx.fast.metal_kernel(
    name="metalrl_dequant_int8_block_v1",
    input_names=["q_in", "scales"],
    output_names=["out"],
    source=_DEQUANT_INT8_BLOCK_SRC,
)

_banded_mask_vjp_kernel = mx.fast.metal_kernel(
    name="metalrl_banded_mask_vjp_v1",
    input_names=["cot", "q_off"],
    output_names=["grad_rl"],
    source=_BANDED_MASK_VJP_SRC,
)

_HOST_RNG = random.Random(20261204)


def _can_use_metal() -> bool:
    return bool(mx.metal.is_available() and mx.default_device() == mx.gpu)


def _next_seed() -> mx.array:
    return mx.array([_HOST_RNG.getrandbits(32)], dtype=mx.uint32)


def metal_stochastic_round(
    x_f32: mx.array,
    target_dtype: mx.Dtype,
    *,
    seed: int | None = None,
) -> mx.array:
    """Unbiased IEEE-754 stochastic rounding from FP32 to BF16 or FP16 using fused Metal kernels."""
    if target_dtype == mx.float32:
        return x_f32.astype(mx.float32)

    if not _can_use_metal() or target_dtype not in (mx.bfloat16, mx.float16) or x_f32.size == 0:
        if target_dtype == mx.bfloat16:
            bits = x_f32.astype(mx.float32).view(mx.uint32)
            rand16 = mx.random.randint(0, 1 << 16, shape=bits.shape, dtype=mx.uint32)
            rounded = (bits + rand16) & mx.array(0xFFFF0000, dtype=mx.uint32)
            return rounded.view(mx.float32).astype(mx.bfloat16)
        if target_dtype == mx.float16:
            ulp = mx.maximum(mx.abs(x_f32) * (2.0**-10), 2.0**-24)
            noise = (mx.random.uniform(shape=x_f32.shape, dtype=mx.float32) - 0.5) * ulp
            return (x_f32 + noise).astype(mx.float16)
        return x_f32.astype(target_dtype)

    flat = mx.contiguous(x_f32.astype(mx.float32).reshape(-1))
    n = flat.shape[0]
    seed_arr = (
        mx.array([seed & 0xFFFFFFFF], dtype=mx.uint32) if seed is not None else _next_seed()
    )
    kernel = _sr_bf16_kernel if target_dtype == mx.bfloat16 else _sr_fp16_kernel
    tg = 256
    grid_x = ((n + tg - 1) // tg) * tg
    out = kernel(
        inputs=[flat, seed_arr],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(n,)],
        output_dtypes=[target_dtype],
    )[0]
    return out.reshape(x_f32.shape)


@dataclass(slots=True)
class QuantizedTensor8Bit:
    """Blockwise symmetric int8 tensor with float16 scales."""

    data: mx.array
    scales: mx.array
    shape: tuple[int, ...]
    pad: int
    block_size: int


def metal_quantize_int8_block(x: mx.array, block_size: int = 128) -> QuantizedTensor8Bit:
    """Quantize an array into symmetric int8 blocks with fp16 per-block scales."""
    shape = x.shape
    flat = x.astype(mx.float32).reshape(-1)
    n = flat.shape[0]
    pad = (block_size - (n % block_size)) % block_size
    num_blocks = (n + pad) // block_size

    if _can_use_metal() and n > 0:
        flat_c = mx.contiguous(flat)
        tg = min(256, max(32, ((num_blocks + 31) // 32) * 32))
        grid_x = ((num_blocks + tg - 1) // tg) * tg
        q_blocks, scales = _quant_int8_kernel(
            inputs=[flat_c],
            template=[("BLOCK_SIZE", block_size)],
            grid=(grid_x, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(num_blocks, block_size), (num_blocks, 1)],
            output_dtypes=[mx.int8, mx.float16],
        )
        return QuantizedTensor8Bit(
            data=q_blocks,
            scales=scales,
            shape=shape,
            pad=pad,
            block_size=block_size,
        )

    if pad > 0:
        flat = mx.pad(flat, [(0, pad)])
    blocks = flat.reshape(-1, block_size)
    max_abs = mx.max(mx.abs(blocks), axis=-1, keepdims=True)
    scales = mx.maximum(max_abs / 127.0, 1e-12).astype(mx.float16)
    inv_scale = 1.0 / mx.maximum(scales.astype(mx.float32), 1e-12)
    q = mx.round(mx.clip(blocks * inv_scale, -127.0, 127.0)).astype(mx.int8)
    return QuantizedTensor8Bit(
        data=q,
        scales=scales,
        shape=shape,
        pad=pad,
        block_size=block_size,
    )


def metal_dequantize_int8_block(
    qt: QuantizedTensor8Bit,
    dtype: mx.Dtype = mx.float32,
) -> mx.array:
    """Reconstruct a blockwise int8 tensor back to floating-point."""
    n = 1
    for dim in qt.shape:
        n *= dim

    if _can_use_metal() and n > 0 and dtype in (mx.float32, mx.bfloat16, mx.float16):
        q_flat = mx.contiguous(qt.data.reshape(-1))
        s_flat = mx.contiguous(qt.scales.reshape(-1))
        total = q_flat.shape[0]
        tg = 256
        grid_x = ((total + tg - 1) // tg) * tg
        out = _dequant_int8_kernel(
            inputs=[q_flat, s_flat],
            template=[("BLOCK_SIZE", qt.block_size), ("T", dtype)],
            grid=(grid_x, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(total,)],
            output_dtypes=[dtype],
        )[0]
        if qt.pad > 0:
            out = out[:n]
        return out.reshape(qt.shape)

    flat = (qt.data.astype(mx.float32) * qt.scales.astype(mx.float32)).reshape(-1)
    if qt.pad > 0:
        flat = flat[: flat.shape[0] - qt.pad]
    return flat.reshape(qt.shape).astype(dtype)


def metal_banded_mask_vjp_gather(
    cotangent: mx.array,
    *,
    q_offset: int,
    sliding: int,
    rel_extent: int,
) -> mx.array:
    """Gather band gradients `[B, LQ, H, rel_extent]` (fp32) from mask cotangent `[B, H, LQ, S]`.

    Runs in O(B * H * LQ * rel_extent) with coalesced reads and zero scatter-add atomics,
    replacing dense O(B * H * LQ * S) `take_along_axis` backward on long sequences.
    """
    b_size, n_heads, lq, s_len = (int(d) for d in cotangent.shape)
    total = b_size * lq * n_heads * rel_extent
    if total == 0:
        return mx.zeros((b_size, lq, n_heads, rel_extent), dtype=mx.float32)

    if _can_use_metal():
        cot_c = mx.contiguous(cotangent)
        q_off_arr = mx.array([int(q_offset)], dtype=mx.int32)
        tg = 256
        grid_x = ((total + tg - 1) // tg) * tg
        out = _banded_mask_vjp_kernel(
            inputs=[cot_c, q_off_arr],
            template=[("REL_EXTENT", int(rel_extent)), ("SLIDING", int(sliding))],
            grid=(grid_x, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(b_size, lq, n_heads, rel_extent)],
            output_dtypes=[mx.float32],
        )[0]
        return out

    # Pure MLX fallback when Metal GPU is unavailable.
    cot_f32 = cotangent.astype(mx.float32)
    qp = mx.arange(lq)[:, None] + int(q_offset)
    k_idx = mx.arange(rel_extent)[None, :]
    j_idx = qp - k_idx
    valid = (j_idx >= 0) & (j_idx < s_len)
    if sliding > 0:
        valid = valid & (k_idx < sliding)
    safe_j = mx.clip(j_idx, 0, max(0, s_len - 1))
    gathered = mx.take_along_axis(
        cot_f32,
        mx.broadcast_to(safe_j[None, None, :, :], (b_size, n_heads, lq, rel_extent)),
        axis=-1,
    )
    gathered = mx.where(valid[None, None, :, :], gathered, mx.array(0.0, dtype=mx.float32))
    return gathered.transpose(0, 2, 1, 3)


__all__ = [
    "QuantizedTensor8Bit",
    "metal_banded_mask_vjp_gather",
    "metal_dequantize_int8_block",
    "metal_quantize_int8_block",
    "metal_stochastic_round",
]
