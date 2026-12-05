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
        trajectories: list[Trajectory] = []
        g = config.group_size
        max_b = config.max_batch_size if config.max_batch_size is not None else g
        active_stops = tuple(
            dict.fromkeys((*self.stop_strings, *(s.lower() for s in config.stop_strings)))
        )

        for prompt in prompts:
            prompt_ids = mx.array([prompt.prompt_tokens], dtype=mx.int32)
            eff_max_new = config.max_new_tokens
            if config.max_total_tokens is not None:
                eff_max_new = min(
                    eff_max_new, max(0, config.max_total_tokens - len(prompt.prompt_tokens))
                )

            for batch_start in range(0, g, max_b):
                cur_b = min(max_b, g - batch_start)
                if eff_max_new == 0:
                    for _ in range(cur_b):
                        trajectories.append(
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
                    trajectories.append(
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

        return trajectories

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


@contextmanager
def _differentiable_inkling2(lm: nn.Module) -> Iterator[None]:
    """Attach fused Metal VJP to Inkling-2's `banded_additive_mask` during backward."""
    import mlx_vlm.models.inkling2.language as ink2_lang

    was_training = bool(lm.training)
    orig_mask = ink2_lang.banded_additive_mask
    try:
        lm.train()
        if "_head_projection_cache" in lm:
            lm.pop("_head_projection_cache")
        ink2_lang.banded_additive_mask = _make_fast_diff_banded_mask(orig_mask)
        yield
    finally:
        ink2_lang.banded_additive_mask = orig_mask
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

        def _backbone_forward(text_model: nn.Module, full_ids: mx.array) -> mx.array:
            if config.gradient_checkpointing:
                return _forward_text_model_checkpointed(text_model, full_ids[None, :])
            return text_model(full_ids[None, :], cache=None, skip_final_norm=False)

        def _backbone_proxy_loss(
            text_model: nn.Module,
            full_ids: mx.array,
            prompt_len: int,
            comp_len: int,
            grad_h: mx.array,
        ) -> mx.array:
            hidden = _backbone_forward(text_model, full_ids)
            comp_hidden = hidden[0, prompt_len - 1 : prompt_len - 1 + comp_len, :]
            # Match Inkling2's `_logits_from_norm` dtype normalization before head projection.
            comp_h = comp_hidden.astype(text_model.embed_norm.weight.dtype).astype(mx.float32)
            return mx.sum(comp_h * mx.stop_gradient(grad_h.astype(mx.float32)))

        backbone_vg = nn.value_and_grad(lm.model, _backbone_proxy_loss)

        acc_model_grads: Any = None
        acc_head_grad: mx.array | None = None
        total_loss = 0.0
        sum_clip = 0.0
        sum_tis = 0.0
        sum_ratio = 0.0
        sum_kl = 0.0
        max_ratio = 0.0

        with _differentiable_inkling2(lm):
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

                # Weight each trajectory for DAPO token-level vs sequence-level reduction.
                if config.loss_reduction == "token":
                    traj_weight = trainable_n / max(1, total_active_tokens)
                else:
                    traj_weight = 1.0 / len(prepared)

                # Stage 1: Detached forward to get hidden states, then O(chunk * V) head backward.
                hidden_det = mx.stop_gradient(
                    lm.model(full_ids[None, :], cache=None, skip_final_norm=False)
                )
                comp_h_det = hidden_det[0, prompt_len - 1 : prompt_len - 1 + comp_len, :].astype(
                    lm.model.embed_norm.weight.dtype
                )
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
                    loss_scale=traj_weight,
                    compute_weight_grad=lm_head_trainable,
                )
                del comp_h_det

                if lm_head_trainable and grad_w is not None:
                    acc_head_grad = grad_w if acc_head_grad is None else acc_head_grad + grad_w
                    mx.eval(acc_head_grad)
                    del grad_w

                # Stage 2: Backpropagate `grad_h` through the checkpointed looped backbone.
                _, model_grads = backbone_vg(lm.model, full_ids, prompt_len, comp_len, grad_h)
                if acc_model_grads is None:
                    acc_model_grads = model_grads
                else:
                    acc_model_grads = tree_map(lambda a, b: a + b, acc_model_grads, model_grads)
                mx.eval(acc_model_grads)
                del model_grads, grad_h

                total_loss += loss_val
                sum_clip += m_t["clip_frac"] * trainable_n
                sum_tis += m_t["tis_clip_frac"] * trainable_n
                sum_ratio += m_t["ratio_mean"] * trainable_n
                sum_kl += m_t["approx_kl"] * trainable_n
                max_ratio = max(max_ratio, m_t["ratio_max"])

        full_grads: dict[str, Any] = {"model": acc_model_grads}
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
            "ratio_mean": sum_ratio / max(1, total_active_tokens),
            "ratio_max": float(max_ratio),
            "approx_kl": sum_kl / max(1, total_active_tokens),
        }
        return total_loss, metrics

    def get_weights(self) -> object:
        return None
