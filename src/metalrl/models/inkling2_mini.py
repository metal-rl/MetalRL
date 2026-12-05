"""Inkling-2-Mini (26.4B Looped MoE, native NVFP4 + MXFP8) adapter for MetalRL.

Supports two colocated Apple Silicon UMA training modes:
- Native mixed-precision backbone RLVR (`dequantize_experts=False`, default): keeps NVFP4/MXFP8
  routed experts frozen (~19.5 GB base footprint) and trains all ~1.61B BF16/FP32 language model
  parameters (Attention, Looped MessageControllers, AttentionResiduals, ShortConvs, MoE Routers,
  Embeddings/LM Head) with 8-bit HybridMuonAdamW — fits comfortably on 32–48 GB Macs.
- Full-parameter 26B RLVR (`dequantize_experts=True`): dequantizes NVFP4/MXFP8 `switch_mlp`
  experts into trainable BF16 `SwitchLinear` tensors for end-to-end 26B training via 3D batched
  8-bit Muon on 128–256 GB Macs.
"""

from __future__ import annotations

import gc
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map

from metalrl.config import RolloutConfig, TrainConfig
from metalrl.distributed import DistContext
from metalrl.kernels import metal_banded_mask_vjp_gather
from metalrl.loss import chunked_rlvr_head_backward
from metalrl.optim import HybridMuonAdamW
from metalrl.rollout import RolloutEngine
from metalrl.rollout.decoding import (
    async_decode_batch,
    async_decode_batch_shrinking,
    can_merge_caches,
    merge_layer_caches,
    prefill_tokens,
    slice_trajectory_for_training,
)
from metalrl.trainer import Learner
from metalrl.types import PromptItem, RolloutBatch, Trajectory


def _dequantize_switch_linear(mod: nn.Module, target_dtype: mx.Dtype = mx.bfloat16) -> nn.Module:
    """Convert a QuantizedSwitchLinear / ScaledQuantizedSwitchLinear into BF16 SwitchLinear."""
    from mlx_vlm.models.switch_layers import SwitchLinear
    from mlx_vlm.quantization.nvfp4 import ScaledQuantizedSwitchLinear

    w = mx.dequantize(
        mod.weight,
        mod.scales,
        mod.get("biases"),
        group_size=mod.group_size,
        bits=mod.bits,
        mode=mod.mode,
        dtype=mx.float32,
    )
    if isinstance(mod, ScaledQuantizedSwitchLinear):
        scale = mod.global_scale.astype(mx.float32)
        if scale.size == mod.num_experts:
            scale = scale.reshape(mod.num_experts, 1, 1)
        w = mod.apply_scale(w, scale)

    w = w.astype(target_dtype)
    has_bias = "bias" in mod
    out_dims, in_dims = int(w.shape[-2]), int(w.shape[-1])
    num_experts = int(w.shape[0])
    sl = SwitchLinear(in_dims, out_dims, num_experts, bias=has_bias)
    sl.weight = w
    if has_bias:
        sl.bias = mod.bias.astype(target_dtype)
    mx.eval(sl.weight)
    return sl


def dequantize_inkling2_experts(
    lm: nn.Module,
    target_dtype: mx.Dtype = mx.bfloat16,
) -> int:
    """Dequantize all NVFP4/MXFP8 `switch_mlp` expert projections in `lm` to trainable BF16."""
    from mlx_vlm.models.switch_layers import QuantizedSwitchLinear
    from mlx_vlm.quantization.nvfp4 import ScaledQuantizedSwitchLinear

    converted = 0
    for layer in lm.model.layers:
        smlp = layer.mlp.switch_mlp
        for proj_name in ("gate_proj", "up_proj", "down_proj"):
            proj = getattr(smlp, proj_name, None)
            if isinstance(proj, (QuantizedSwitchLinear, ScaledQuantizedSwitchLinear)):
                setattr(smlp, proj_name, _dequantize_switch_linear(proj, target_dtype=target_dtype))
                converted += 1
        mx.clear_cache()
    return converted


def load_inkling2_mini(
    model_path: str = "nativ-community/Inkling-2-Mini-nvfp4",
    *,
    dequantize_experts: bool = False,
    freeze_vision: bool = True,
    freeze_embeddings: bool = False,
    wired_limit_gb: int = 240,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load Inkling-2-Mini via `mlx-vlm` (`inkling2_loop`) and configure trainable subsets."""
    from mlx_vlm.utils import get_model_path, load_config, load_model
    from transformers import AutoTokenizer

    max_ws = mx.device_info().get("max_recommended_working_set_size", 0)
    target_wired = wired_limit_gb * (1024**3)
    if target_wired > 0:
        mx.set_wired_limit(min(max_ws, target_wired) if max_ws > 0 else target_wired)
    mx.set_cache_limit(8 * (1024**3))

    resolved = Path(get_model_path(model_path))
    config = load_config(resolved)
    model = load_model(resolved)

    tokenizer = AutoTokenizer.from_pretrained(str(resolved))

    if dequantize_experts:
        dequantize_inkling2_experts(model.language_model, target_dtype=mx.bfloat16)

    # Start frozen, unfreeze the language model, then re-freeze quantized/excluded layers.
    model.freeze()
    model.language_model.unfreeze()

    if not freeze_vision and hasattr(model, "vision_tower"):
        model.vision_tower.unfreeze()

    # Keep remaining quantized layers frozen (cannot be updated in-place by FP optimizers).
    for _, mod in model.language_model.named_modules():
        if hasattr(mod, "bits") and hasattr(mod, "group_size"):
            mod.freeze()

    if freeze_embeddings:
        model.language_model.model.embed_tokens.freeze()
        model.language_model.lm_head.freeze()

    mx.eval(model.parameters())
    mx.synchronize()
    mx.clear_cache()
    return model, tokenizer, config


def format_inkling2_prompt(
    tokenizer: Any,
    user_text: str,
    *,
    system_prompt: str | None = None,
    reasoning_effort: str = "none",
) -> tuple[str, list[int]]:
    """Format a user prompt using Inkling-2-Mini's chat template and return `(text, token_ids)`."""
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_text})

    if hasattr(tokenizer, "apply_chat_template"):
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort=reasoning_effort,
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        token_ids = tokenizer.encode(rendered, add_special_tokens=False)
        return rendered, token_ids

    token_ids = tokenizer.encode(user_text)
    return user_text, token_ids


class Inkling2MiniRolloutEngine(RolloutEngine):
    """Colocated UMA batched rollout engine for Inkling-2-Mini (`inkling2_loop`).

    Generates all `G = config.group_size` trajectories per prompt in a single batched pass
    while keeping `lm.eval()` active so inference Metal kernels run at full speed.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        stop_strings: tuple[str, ...] = (),
        eos_token_ids: set[int] | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.stop_strings = tuple(s.lower() for s in stop_strings)
        if eos_token_ids is not None:
            self.eos_token_ids = set(eos_token_ids)
        else:
            eos = getattr(tokenizer, "eos_token_id", 200006)
            self.eos_token_ids = {eos} if isinstance(eos, int) else set(eos or [200006])
            # Inkling-2 uses 200006 as assistant turn end token.
            self.eos_token_ids.add(200006)

    def generate(
        self,
        prompts: Sequence[PromptItem],
        config: RolloutConfig,
    ) -> list[Trajectory]:
        lm = self.model.language_model
        lm.eval()
        g = config.group_size
        if not prompts or g <= 0:
            return []

        active_stops = tuple(
            dict.fromkeys((*self.stop_strings, *(s.lower() for s in config.stop_strings)))
        )

        # Prefill each unique prompt ONCE (B=1) and expand across `group_size`, then merge
        # across prompts into cross-prompt batches of up to `max_batch_size` with dynamic
        # shrinking (`filter`) as sequences finish.
        total_slots = len(prompts) * g
        max_b = config.max_batch_size if config.max_batch_size is not None else total_slots

        prompt_caches: list[Any] = []
        prompt_logits: list[mx.array | None] = []
        prompt_max_new: list[int] = []
        for prompt in prompts:
            eff_max_new = config.max_new_tokens
            if config.max_total_tokens is not None:
                eff_max_new = min(
                    eff_max_new, max(0, config.max_total_tokens - len(prompt.prompt_tokens))
                )
            prompt_max_new.append(eff_max_new)
            if eff_max_new == 0:
                prompt_caches.append(None)
                prompt_logits.append(None)
                continue
            p_ids = mx.array([prompt.prompt_tokens], dtype=mx.int32)
            p_cache = lm.make_cache()
            p_logits = prefill_tokens(
                lm, p_ids, p_cache, prefill_chunk_size=config.prefill_chunk_size
            )
            prompt_caches.append(p_cache)
            prompt_logits.append(p_logits)

        can_cross_batch = any(c is not None for c in prompt_caches) and can_merge_caches(
            [c for c in prompt_caches if c is not None]
        )

        trajectories: list[Trajectory | None] = [None] * total_slots
        if can_cross_batch:
            # Build flat slot list (prompt_idx, slot_idx)
            active_slots: list[tuple[int, int]] = []
            for p_idx, prompt in enumerate(prompts):
                for g_idx in range(g):
                    slot_idx = p_idx * g + g_idx
                    if prompt_max_new[p_idx] == 0:
                        trajectories[slot_idx] = Trajectory(
                            prompt_id=prompt.prompt_id,
                            prompt_tokens=prompt.prompt_tokens,
                            completion_tokens=[],
                            completion_text="",
                            old_logprobs=[],
                            finished=False,
                            truncated=True,
                        )
                    else:
                        active_slots.append((p_idx, slot_idx))

            for b_start in range(0, len(active_slots), max_b):
                chunk = active_slots[b_start : b_start + max_b]
                chunk_caches = [prompt_caches[p_idx] for p_idx, _ in chunk]
                chunk_logits = [prompt_logits[p_idx] for p_idx, _ in chunk]
                chunk_max_new = [prompt_max_new[p_idx] for p_idx, _ in chunk]

                batch_cache = merge_layer_caches(chunk_caches)
                next_logits = mx.concatenate(chunk_logits, axis=0)
                comp_tokens, comp_lps, finished = async_decode_batch_shrinking(
                    lm,
                    next_logits,
                    batch_cache,
                    max_new_tokens_per_item=chunk_max_new,
                    temperature=config.temperature,
                    top_p=config.top_p,
                    tokenizer=self.tokenizer,
                    eos_token_ids=self.eos_token_ids,
                    stop_strings=active_stops,
                )
                del batch_cache, next_logits
                for local_i, (p_idx, slot_idx) in enumerate(chunk):
                    prompt = prompts[p_idx]
                    text = self.tokenizer.decode(comp_tokens[local_i], skip_special_tokens=True)
                    trajectories[slot_idx] = Trajectory(
                        prompt_id=prompt.prompt_id,
                        prompt_tokens=prompt.prompt_tokens,
                        completion_tokens=comp_tokens[local_i],
                        completion_text=text,
                        old_logprobs=comp_lps[local_i],
                        finished=finished[local_i],
                        truncated=not finished[local_i],
                    )

            del prompt_caches, prompt_logits
            return [t for t in trajectories if t is not None]

        # Fallback path if cache implementation does not support merge/filter.
        del prompt_caches, prompt_logits
        out_trajs: list[Trajectory] = []
        for p_idx, prompt in enumerate(prompts):
            prompt_ids = mx.array([prompt.prompt_tokens], dtype=mx.int32)
            eff_max_new = prompt_max_new[p_idx]
            for batch_start in range(0, g, max_b):
                cur_b = min(max_b, g - batch_start)
                if eff_max_new == 0:
                    for _ in range(cur_b):
                        out_trajs.append(
                            Trajectory(
                                prompt_id=prompt.prompt_id,
                                prompt_tokens=prompt.prompt_tokens,
                                completion_tokens=[],
                                completion_text="",
                                old_logprobs=[],
                                finished=False,
                                truncated=True,
                            )
                        )
                    continue
                batched_ids = mx.repeat(prompt_ids, cur_b, axis=0)
                cache = lm.make_cache()
                next_logits = prefill_tokens(
                    lm, batched_ids, cache, prefill_chunk_size=config.prefill_chunk_size
                )
                comp_tokens, comp_lps, finished = async_decode_batch(
                    lm,
                    next_logits,
                    cache,
                    max_new_tokens=eff_max_new,
                    temperature=config.temperature,
                    top_p=config.top_p,
                    tokenizer=self.tokenizer,
                    eos_token_ids=self.eos_token_ids,
                    stop_strings=active_stops,
                )
                del cache, next_logits
                for i in range(cur_b):
                    text = self.tokenizer.decode(comp_tokens[i], skip_special_tokens=True)
                    out_trajs.append(
                        Trajectory(
                            prompt_id=prompt.prompt_id,
                            prompt_tokens=prompt.prompt_tokens,
                            completion_tokens=comp_tokens[i],
                            completion_text=text,
                            old_logprobs=comp_lps[i],
                            finished=finished[i],
                            truncated=not finished[i],
                        )
                    )
        return out_trajs

    def release_cache(self) -> None:
        lm = self.model.language_model
        # Drop cached FP32 lm_head copy (~1.85 GB) created during eval decoding before backward.
        if "_head_projection_cache" in lm:
            lm.pop("_head_projection_cache")
        mx.clear_cache()


def _diff_banded_additive_mask(
    rel: mx.array,
    proj: mx.array,
    q_offset: int,
    s_len: int,
    sliding: int,
    rel_extent: int,
    left_padding: mx.array | None = None,
    shape_ref: mx.array | None = None,
) -> mx.array:
    """Pure differentiable MLX fallback for Inkling's `banded_additive_mask` during backward."""
    del shape_ref
    b_size, lq, n_heads, _ = rel.shape
    dtype = rel.dtype
    q_offset = int(q_offset)
    s_len = int(s_len)
    sliding = int(sliding)
    rel_extent = int(rel_extent)

    rl = (rel @ proj).transpose(0, 2, 1, 3)
    qp = mx.arange(lq) + q_offset
    kp = mx.arange(s_len)
    dist = qp[:, None] - kp[None, :]
    gidx = mx.broadcast_to(
        mx.clip(dist, 0, rel_extent - 1)[None, None], (b_size, n_heads, lq, s_len)
    )
    pb = mx.take_along_axis(rl, mx.stop_gradient(gidx), axis=-1)
    pb = mx.where((dist >= rel_extent)[None, None], mx.array(0.0, dtype), pb)
    masked = dist < 0
    if sliding > 0:
        masked = masked | (dist >= sliding)
    mask = mx.where(masked[None, None], mx.array(-1e30, dtype), pb)
    if left_padding is not None:
        valid = mx.arange(s_len)[None, :] >= left_padding[:, None]
        mask = mx.where(valid[:, None, None, :], mask, mx.array(-1e30, dtype))
    return mask.astype(dtype)


def _make_fast_diff_banded_mask(orig_fn: Any) -> Any:
    """Wrap Inkling's native Metal `banded_additive_mask` with a fused O(L * rel_extent) VJP."""

    def _banded_mask_with_vjp(
        rel: mx.array,
        proj: mx.array,
        q_offset: int,
        s_len: int,
        sliding: int,
        rel_extent: int,
        left_padding: mx.array | None = None,
        shape_ref: mx.array | None = None,
    ) -> mx.array:
        if left_padding is not None or not (
            mx.metal.is_available() and mx.default_device() == mx.gpu
        ):
            return _diff_banded_additive_mask(
                rel, proj, q_offset, s_len, sliding, rel_extent, left_padding, shape_ref
            )

        q_off_i = int(q_offset)
        s_i = int(s_len)
        sl_i = int(sliding)
        re_i = int(rel_extent)

        @mx.custom_function
        def _op(r_in: mx.array, p_in: mx.array) -> mx.array:
            return orig_fn(
                r_in,
                p_in,
                q_off_i,
                s_i,
                sl_i,
                re_i,
                left_padding=None,
                shape_ref=shape_ref,
            )

        @_op.vjp
        def _vjp(
            primals: tuple[mx.array, mx.array],
            cotangent: mx.array,
            outputs: mx.array,
        ) -> tuple[mx.array, mx.array]:
            del outputs
            r_in, p_in = primals
            grad_rl = metal_banded_mask_vjp_gather(
                cotangent,
                q_offset=q_off_i,
                sliding=sl_i,
                rel_extent=re_i,
            )
            d_rel = int(r_in.shape[-1])
            grad_rel = (grad_rl @ p_in.astype(mx.float32).T).astype(r_in.dtype)
            grad_proj = (
                r_in.reshape(-1, d_rel).astype(mx.float32).T @ grad_rl.reshape(-1, re_i)
            ).astype(p_in.dtype)
            return grad_rel, grad_proj

        return _op(rel, proj)

    return _banded_mask_with_vjp


def _chunked_inkling2_attn_call(
    self: Any,
    x: mx.array,
    key_input: mx.array | None = None,
    value_input: mx.array | None = None,
    cache: Any = None,
    conv_mask: mx.array | None = None,
    *,
    orig_call: Any,
    query_chunk_size: int = 512,
    min_chunk_seq_len: int = 1024,
) -> mx.array:
    """Sliding-window & causal query-chunked attention for O(L * (Q + W)) long-context backward.

    Falls back directly to `orig_call` for cached inference (`cache is not None`) or short
    sequences (`length <= max(query_chunk_size, min_chunk_seq_len)`). For long sequences, each
    query chunk `[q0:q1]` only attends to `[max(0, q0 - sliding + 1) : q1]` on local sliding-window
    layers (40/48 visits in Inkling-2-Mini) and `[0 : q1]` on global layers, preserving bit-exact
    outputs and gradients while slashing FLOPs and 4D mask memory by 5x–85x at 8k–16k context.
    """
    import mlx_vlm.models.inkling2.language as ink2_lang

    b, length, _ = x.shape
    if cache is not None or length <= max(query_chunk_size, min_chunk_seq_len):
        return orig_call(self, x, key_input, value_input, cache, conv_mask)

    cfg = self.config
    key_input = x if key_input is None else key_input
    value_input = x if value_input is None else value_input
    k = self._project(self.k_proj, key_input)
    v = self._project(self.v_proj, value_input)
    if self.is_sliding:
        k = self.k_sconv(k, None, conv_mask)
        v = self.v_sconv(v, None, conv_mask)
    else:
        k = self.k_sconv(k, key_input, None, conv_mask)
        v = self.v_sconv(v, value_input, None, conv_mask)
    q, k, v, r = self._prepare_heads(x, k, v)
    if not self.is_sliding and cfg.log_scaling_n_floor is not None:
        positions = mx.arange(length) + 1
        tau = 1 + cfg.log_scaling_alpha * mx.log(
            mx.maximum(positions / cfg.log_scaling_n_floor, 1)
        )
        q = (q.astype(mx.float32) * tau[..., None, None]).astype(x.dtype)
        r = (r.astype(mx.float32) * tau[..., None, None]).astype(x.dtype)
    q, k, v = (a.transpose(0, 2, 1, 3) for a in (q, k, v))

    sinks = self.sink_proj(x)
    if self.sharding_group is not None:
        sinks = sinks[..., self.head_start : self.head_start + self.n_heads]
    sinks = sinks.transpose(0, 2, 1)[..., None]

    zero_sink = mx.zeros((b, self.n_kv, 1, self.head_dim), k.dtype)
    rel_proj_cast = self.rel_proj.astype(x.dtype)
    scale = self.head_dim**-0.5
    sliding = int(self.sliding)
    rel_extent = int(self.rel_extent)
    use_nested_ckpt = (sliding == 0) and (length >= 8192)

    def _run_chunk(
        q_c: mx.array,
        k_c: mx.array,
        v_c: mx.array,
        r_c: mx.array,
        s_c: mx.array,
        rp: mx.array,
    ) -> mx.array:
        lq = int(q_c.shape[2])
        s_len = int(k_c.shape[2])
        m_c = ink2_lang.banded_additive_mask(
            r_c,
            rp,
            s_len - lq,
            s_len,
            sliding,
            rel_extent,
            left_padding=None,
            shape_ref=k_c,
        )
        m_c = mx.concatenate([m_c, s_c], axis=-1)
        k_aug = mx.concatenate([k_c, zero_sink], axis=2)
        v_aug = mx.concatenate([v_c, zero_sink], axis=2)
        return mx.fast.scaled_dot_product_attention(q_c, k_aug, v_aug, scale=scale, mask=m_c)

    chunk_fn = mx.checkpoint(_run_chunk) if use_nested_ckpt else _run_chunk

    out_chunks: list[mx.array] = []
    for q0 in range(0, length, query_chunk_size):
        q1 = min(q0 + query_chunk_size, length)
        k0 = max(0, q0 - sliding + 1) if sliding > 0 else 0
        out_chunks.append(
            chunk_fn(
                q[:, :, q0:q1, :],
                k[:, :, k0:q1, :],
                v[:, :, k0:q1, :],
                r[:, q0:q1, :, :],
                sinks[:, :, q0:q1, :],
                rel_proj_cast,
            )
        )

    out = mx.concatenate(out_chunks, axis=2)
    out = out.transpose(0, 2, 1, 3).reshape(b, length, -1)
    out = (
        out.astype(mx.float32)
        * mx.sigmoid(self._project(self.gate_proj, x).astype(mx.float32))
    ).astype(x.dtype)
    return self._gather_features(self._project(self.o_proj, self._gather_features(out)))


@contextmanager
def _differentiable_inkling2(
    lm: nn.Module,
    *,
    attn_query_chunk_size: int = 512,
    min_chunk_seq_len: int = 1024,
) -> Iterator[None]:
    """Attach fused Metal VJP and sliding-window chunked attention during Inkling-2 backward."""
    import mlx_vlm.models.inkling2.language as ink2_lang

    was_training = bool(lm.training)
    orig_mask = ink2_lang.banded_additive_mask
    orig_attn_call = ink2_lang.Attention.__call__

    def _patched_attn_call(
        self: Any,
        x: mx.array,
        key_input: mx.array | None = None,
        value_input: mx.array | None = None,
        cache: Any = None,
        conv_mask: mx.array | None = None,
    ) -> mx.array:
        return _chunked_inkling2_attn_call(
            self,
            x,
            key_input,
            value_input,
            cache,
            conv_mask,
            orig_call=orig_attn_call,
            query_chunk_size=attn_query_chunk_size,
            min_chunk_seq_len=min_chunk_seq_len,
        )

    try:
        lm.train()
        if "_head_projection_cache" in lm:
            lm.pop("_head_projection_cache")
        ink2_lang.banded_additive_mask = _make_fast_diff_banded_mask(orig_mask)
        ink2_lang.Attention.__call__ = _patched_attn_call  # type: ignore[method-assign]
        yield
    finally:
        ink2_lang.banded_additive_mask = orig_mask
        ink2_lang.Attention.__call__ = orig_attn_call  # type: ignore[method-assign]
        if not was_training:
            lm.eval()


def _forward_text_model_checkpointed(
    text_model: nn.Module,
    inputs: mx.array,
) -> mx.array:
    """Run Inkling-2 `TextModel` with per-visit `mx.checkpoint` across all 48 looped visits."""
    x = text_model.embed(inputs)
    blocks: list[mx.array] = []
    bank: mx.array | None = None
    prelude: mx.array | None = None
    prelude_blocks: list[mx.array] = []

    for visit, index in enumerate(text_model.layer_indices):
        if text_model.loop is not None and index == text_model.loop.core_start:
            if visit == index:
                prelude, prelude_blocks = x, blocks.copy()
            else:
                states = mx.stack([*blocks[len(prelude_blocks) + 1 :], x], axis=-2)
                bank = mx.fast.rms_norm(states.astype(mx.float32), None, 1e-6)
                assert prelude is not None
                x, blocks = prelude, prelude_blocks.copy()

        messages: mx.array | None = None
        if bank is not None and index < text_model.loop.core_end:
            query = text_model.message_queries[index - text_model.loop.core_start]
            scores = (query @ bank.swapaxes(-1, -2)) * x.shape[-1] ** -0.5
            messages = mx.softmax(scores, axis=-1) @ bank

        layer = text_model.layers[index]
        blocks_tuple = tuple(blocks)

        def _run_layer(
            x_in: mx.array,
            msg_in: mx.array | None,
            *blk_args: mx.array,
            _layer: nn.Module = layer,
        ) -> mx.array:
            # Pass a fresh list copy so `layer` appending on block boundaries stays pure.
            return _layer(x_in, list(blk_args), None, msg_in, speculative_verify=False)

        x_next = mx.checkpoint(_run_layer)(x, messages, *blocks_tuple)
        if layer.is_block_boundary:
            blocks.append(x)
        x = x_next

    h = text_model.final_input(blocks, x)[..., 0, :]
    return text_model.norm(h).astype(x.dtype)


class Inkling2MiniLearner(Learner):
    """RLVR learner for Inkling-2-Mini with O(chunk * V) decoupled head backward & checkpointing."""

    def __init__(self, model: Any, optimizer: HybridMuonAdamW) -> None:
        self.model = model
        self.optimizer = optimizer

    def update(self, batch: RolloutBatch, config: TrainConfig, dist: DistContext) -> float:
        loss, _ = self.update_with_metrics(batch, config, dist)
        return loss

    def update_with_metrics(
        self,
        batch: RolloutBatch,
        config: TrainConfig,
        dist: DistContext,
    ) -> tuple[float, dict[str, float]]:
        lm = self.model.language_model
        cfg = lm.config
        softcap = float(cfg.final_logit_softcapping) if cfg.final_logit_softcapping else None
        unpadded_vocab = int(cfg.unpadded_vocab_size) if cfg.unpadded_vocab_size else None

        prepared: list[tuple[Trajectory, list[int], list[float], list[float] | None, int]] = []
        for t in batch.trajectories:
            if not t.completion_tokens or abs(t.advantage) < 1e-8:
                continue
            if config.rollout.mask_truncated and t.truncated:
                continue
            comp_t, old_lp_t, mask_t, trainable_n = slice_trajectory_for_training(
                t, config.max_train_seq_len
            )
            if trainable_n > 0:
                prepared.append((t, comp_t, old_lp_t, mask_t, trainable_n))

        if not prepared:
            return 0.0, {"active_trajs": 0.0, "grad_norm": 0.0}

        total_active_tokens = sum(item[4] for item in prepared)
        lm_head_trainable = "lm_head" in lm.trainable_parameters()

        def _backbone_forward(text_model: nn.Module, batch_ids: mx.array) -> mx.array:
            if config.gradient_checkpointing:
                return _forward_text_model_checkpointed(text_model, batch_ids)
            return text_model(batch_ids, cache=None, skip_final_norm=False)

        def _backbone_proxy_loss_single(
            text_model: nn.Module,
            full_ids: mx.array,
            prompt_len: int,
            comp_len: int,
            grad_h: mx.array,
        ) -> mx.array:
            hidden = _backbone_forward(text_model, full_ids[None, :])
            comp_hidden = hidden[0, prompt_len - 1 : prompt_len - 1 + comp_len, :]
            # Match Inkling2's `_logits_from_norm` dtype normalization before head projection.
            comp_h = comp_hidden.astype(text_model.embed_norm.weight.dtype).astype(mx.float32)
            return mx.sum(comp_h * mx.stop_gradient(grad_h.astype(mx.float32)))

        def _backbone_proxy_loss_batched(
            text_model: nn.Module,
            batch_ids: mx.array,
            batch_grad_h: mx.array,
        ) -> mx.array:
            hidden = _backbone_forward(text_model, batch_ids)
            h_norm = hidden.astype(text_model.embed_norm.weight.dtype).astype(mx.float32)
            return mx.sum(h_norm * mx.stop_gradient(batch_grad_h.astype(mx.float32)))

        backbone_vg_single = nn.value_and_grad(lm.model, _backbone_proxy_loss_single)
        backbone_vg_batched = nn.value_and_grad(lm.model, _backbone_proxy_loss_batched)

        # Sort by sequence length when micro-batching > 1 to minimize causal right-padding.
        mb_size = max(1, int(config.micro_batch_size))
        ordered = (
            sorted(prepared, key=lambda item: len(item[0].prompt_tokens) + len(item[1]))
            if mb_size > 1 and len(prepared) > 1
            else prepared
        )

        acc_model_grads: Any = None
        acc_head_grad: mx.array | None = None
        total_loss = 0.0
        sum_clip = 0.0
        sum_tis = 0.0
        sum_mis = 0.0
        sum_seq_reject = 0.0
        sum_ratio = 0.0
        sum_kl = 0.0
        sum_abs_diff = 0.0
        min_ratio = float("inf")
        max_ratio = 0.0
        max_abs_diff = 0.0
        max_seq_geo_ratio = 0.0
        embed_dtype = lm.model.embed_norm.weight.dtype

        with _differentiable_inkling2(lm):
            for mb_start in range(0, len(ordered), mb_size):
                chunk = ordered[mb_start : mb_start + mb_size]

                if len(chunk) == 1:
                    traj, comp_tokens, old_lp_list, mask_list, trainable_n = chunk[0]
                    prompt_len = len(traj.prompt_tokens)
                    comp_len = len(comp_tokens)
                    full_seq = traj.prompt_tokens + comp_tokens[:-1]
                    full_ids = mx.array(full_seq, dtype=mx.int32)
                    comp_ids = mx.array(comp_tokens, dtype=mx.int32)
                    old_lps = mx.array(old_lp_list, dtype=mx.float32)
                    mask_arr = (
                        mx.array(mask_list, dtype=mx.float32) if mask_list is not None else None
                    )
                    traj_weight = (
                        trainable_n / max(1, total_active_tokens)
                        if config.loss_reduction == "token"
                        else 1.0 / len(prepared)
                    )

                    hidden_det = mx.stop_gradient(
                        lm.model(full_ids[None, :], cache=None, skip_final_norm=False)
                    )
                    comp_h_det = hidden_det[
                        0, prompt_len - 1 : prompt_len - 1 + comp_len, :
                    ].astype(embed_dtype)
                    mx.eval(comp_h_det)
                    del hidden_det

                    loss_val, grad_h, grad_w, m_t = chunked_rlvr_head_backward(
                        comp_h_det,
                        lm.lm_head.weight,
                        comp_ids,
                        old_lps,
                        traj.advantage,
                        loss_mask=mask_arr,
                        chunk_size=config.logprob_chunk_size,
                        softcap=softcap,
                        unpadded_vocab_size=unpadded_vocab,
                        promote_head_f32=True,
                        clip_low=config.clip_low,
                        clip_high=config.clip_high,
                        tis_max_ratio=config.tis_max_ratio,
                        mis_ratio_min=config.mis_ratio_min,
                        mis_ratio_max=config.mis_ratio_max,
                        mis_seq_ratio_max=config.mis_seq_ratio_max,
                        loss_scale=traj_weight,
                        compute_weight_grad=lm_head_trainable,
                    )
                    del comp_h_det

                    if m_t["seq_mis_rejected"] < 0.5:
                        if lm_head_trainable and grad_w is not None:
                            acc_head_grad = (
                                grad_w if acc_head_grad is None else acc_head_grad + grad_w
                            )
                            mx.eval(acc_head_grad)
                            del grad_w

                        _, model_grads = backbone_vg_single(
                            lm.model, full_ids, prompt_len, comp_len, grad_h
                        )
                        if acc_model_grads is None:
                            acc_model_grads = model_grads
                        else:
                            acc_model_grads = tree_map(
                                lambda a, b: a + b, acc_model_grads, model_grads
                            )
                        mx.eval(acc_model_grads)
                        del model_grads
                    else:
                        del grad_w
                    del grad_h

                    total_loss += loss_val
                    sum_clip += m_t["clip_frac"] * trainable_n
                    sum_tis += m_t["tis_clip_frac"] * trainable_n
                    sum_mis += m_t["mis_mask_frac"] * trainable_n
                    sum_seq_reject += m_t["seq_mis_rejected"]
                    sum_ratio += m_t["ratio_mean"] * trainable_n
                    sum_kl += m_t["approx_kl"] * trainable_n
                    sum_abs_diff += m_t["logp_abs_diff_mean"] * trainable_n
                    min_ratio = min(min_ratio, m_t["ratio_min"])
                    max_ratio = max(max_ratio, m_t["ratio_max"])
                    max_abs_diff = max(max_abs_diff, m_t["logp_abs_diff_max"])
                    max_seq_geo_ratio = max(max_seq_geo_ratio, m_t["seq_geo_ratio"])
                    continue

                # Micro-batched path (B >= 2): causal right-padding + zero grad_h on pad/prompt.
                seqs = [t.prompt_tokens + comp[:-1] for t, comp, _, _, _ in chunk]
                max_len = max(len(s) for s in seqs)
                padded_seqs = [s + [0] * (max_len - len(s)) for s in seqs]
                batch_ids = mx.array(padded_seqs, dtype=mx.int32)

                hidden_det = mx.stop_gradient(
                    lm.model(batch_ids, cache=None, skip_final_norm=False)
                ).astype(embed_dtype)
                mx.eval(hidden_det)

                grad_h_rows: list[mx.array] = []
                any_kept_in_chunk = False
                for row_i, (traj, comp_tokens, old_lp_list, mask_list, trainable_n) in enumerate(
                    chunk
                ):
                    prompt_len = len(traj.prompt_tokens)
                    comp_len = len(comp_tokens)
                    comp_ids = mx.array(comp_tokens, dtype=mx.int32)
                    old_lps = mx.array(old_lp_list, dtype=mx.float32)
                    mask_arr = (
                        mx.array(mask_list, dtype=mx.float32) if mask_list is not None else None
                    )
                    traj_weight = (
                        trainable_n / max(1, total_active_tokens)
                        if config.loss_reduction == "token"
                        else 1.0 / len(prepared)
                    )

                    comp_h_det = hidden_det[
                        row_i, prompt_len - 1 : prompt_len - 1 + comp_len, :
                    ]
                    loss_val, grad_h, grad_w, m_t = chunked_rlvr_head_backward(
                        comp_h_det,
                        lm.lm_head.weight,
                        comp_ids,
                        old_lps,
                        traj.advantage,
                        loss_mask=mask_arr,
                        chunk_size=config.logprob_chunk_size,
                        softcap=softcap,
                        unpadded_vocab_size=unpadded_vocab,
                        promote_head_f32=True,
                        clip_low=config.clip_low,
                        clip_high=config.clip_high,
                        tis_max_ratio=config.tis_max_ratio,
                        mis_ratio_min=config.mis_ratio_min,
                        mis_ratio_max=config.mis_ratio_max,
                        mis_seq_ratio_max=config.mis_seq_ratio_max,
                        loss_scale=traj_weight,
                        compute_weight_grad=lm_head_trainable,
                    )
                    if m_t["seq_mis_rejected"] < 0.5:
                        any_kept_in_chunk = True
                        if lm_head_trainable and grad_w is not None:
                            acc_head_grad = (
                                grad_w if acc_head_grad is None else acc_head_grad + grad_w
                            )
                            mx.eval(acc_head_grad)
                            del grad_w
                    else:
                        del grad_w

                    left_pad = prompt_len - 1
                    right_pad = max_len - (left_pad + comp_len)
                    grad_h_rows.append(mx.pad(grad_h, [(left_pad, right_pad), (0, 0)]))
                    del grad_h

                    total_loss += loss_val
                    sum_clip += m_t["clip_frac"] * trainable_n
                    sum_tis += m_t["tis_clip_frac"] * trainable_n
                    sum_mis += m_t["mis_mask_frac"] * trainable_n
                    sum_seq_reject += m_t["seq_mis_rejected"]
                    sum_ratio += m_t["ratio_mean"] * trainable_n
                    sum_kl += m_t["approx_kl"] * trainable_n
                    sum_abs_diff += m_t["logp_abs_diff_mean"] * trainable_n
                    min_ratio = min(min_ratio, m_t["ratio_min"])
                    max_ratio = max(max_ratio, m_t["ratio_max"])
                    max_abs_diff = max(max_abs_diff, m_t["logp_abs_diff_max"])
                    max_seq_geo_ratio = max(max_seq_geo_ratio, m_t["seq_geo_ratio"])

                del hidden_det
                if any_kept_in_chunk:
                    batch_grad_h = mx.stack(grad_h_rows, axis=0)
                    del grad_h_rows

                    _, model_grads = backbone_vg_batched(lm.model, batch_ids, batch_grad_h)
                    if acc_model_grads is None:
                        acc_model_grads = model_grads
                    else:
                        acc_model_grads = tree_map(lambda a, b: a + b, acc_model_grads, model_grads)
                    mx.eval(acc_model_grads)
                    del model_grads, batch_grad_h, batch_ids
                else:
                    del grad_h_rows, batch_ids

        if acc_model_grads is None and acc_head_grad is None:
            grad_norm = 0.0
        else:
            full_grads: dict[str, Any] = {}
            if acc_model_grads is not None:
                full_grads["model"] = acc_model_grads
            if lm_head_trainable and acc_head_grad is not None:
                full_grads["lm_head"] = {"weight": acc_head_grad}

            if dist.is_distributed:
                full_grads = tree_map(lambda g: dist.all_mean(g), full_grads)

            grad_norm = self.optimizer.update(lm, full_grads)
            del full_grads, acc_model_grads, acc_head_grad
            gc.collect()
            mx.eval(lm.parameters())
            mx.synchronize()
            mx.clear_cache()

        metrics = {
            "active_trajs": float(len(prepared)),
            "grad_norm": float(grad_norm),
            "clip_frac": sum_clip / max(1, total_active_tokens),
            "tis_clip_frac": sum_tis / max(1, total_active_tokens),
            "mis_mask_frac": sum_mis / max(1, total_active_tokens),
            "seq_mis_reject_frac": sum_seq_reject / max(1, len(prepared)),
            "ratio_mean": sum_ratio / max(1, total_active_tokens),
            "ratio_min": 1.0 if min_ratio == float("inf") else float(min_ratio),
            "ratio_max": float(max_ratio),
            "seq_geo_ratio_max": float(max_seq_geo_ratio),
            "logp_abs_diff_mean": sum_abs_diff / max(1, total_active_tokens),
            "logp_abs_diff_max": float(max_abs_diff),
            "approx_kl": sum_kl / max(1, total_active_tokens),
        }
        return total_loss, metrics

    def get_weights(self) -> object:
        return None
