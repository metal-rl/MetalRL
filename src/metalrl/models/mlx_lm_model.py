"""Generic `mlx-lm` causal LM adapter (e.g. MiniCPM5-15B-A2.5B, Qwen3, Llama, GLM4).

Provides:
- `load_mlx_lm_model`: loads any `mlx-lm` model (full BF16/FP16 or quantized MLX repo),
  configures Apple Silicon wired memory limits, freezes remaining quantized layers, and
  optionally dequantizes `lm_head` for clean O(chunk * V) head backward.
- `MLXLMRolloutEngine`: single-turn grouped rollout with sub-batching and chunked prefill.
  (For multi-turn Terminal Bench rollouts, pair the loaded model with `MLXTurnGenerator`
  and `AgentRolloutEngine`.)
- `MLXLMLearner`: decoupled O(chunk * V) `chunked_rlvr_head_backward` with per-token
  `loss_mask`, per-layer `mx.checkpoint`, muP scaling support (MiniCPM / MiniCPM5), and
  8-bit Hybrid Muon + AdamW updates.
"""

from __future__ import annotations

import gc
import inspect
from collections.abc import Sequence
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map

from metalrl.config import RolloutConfig, TrainConfig
from metalrl.distributed import DistContext
from metalrl.loss import chunked_rlvr_head_backward
from metalrl.optim import HybridMuonAdamW
from metalrl.rollout.base import RolloutEngine
from metalrl.rollout.decoding import (
    async_decode_batch,
    prefill_tokens,
    slice_trajectory_for_training,
)
from metalrl.trainer import Learner
from metalrl.types import PromptItem, RolloutBatch, Trajectory


def _dequantize_linear(mod: nn.Module, target_dtype: mx.Dtype = mx.bfloat16) -> nn.Linear:
    """Convert a quantized `nn.QuantizedLinear` into a dense trainable `nn.Linear`."""
    w = mx.dequantize(
        mod.weight,
        mod.scales,
        mod.get("biases"),
        group_size=mod.group_size,
        bits=mod.bits,
        mode=getattr(mod, "mode", "affine"),
        dtype=mx.float32,
    ).astype(target_dtype)
    out_dims, in_dims = int(w.shape[0]), int(w.shape[1])
    has_bias = "bias" in mod
    lin = nn.Linear(in_dims, out_dims, bias=has_bias)
    lin.weight = w
    if has_bias:
        lin.bias = mod.bias.astype(target_dtype)
    mx.eval(lin.weight)
    return lin


def _make_lm_cache(model: Any) -> Any:
    if hasattr(model, "make_cache"):
        return model.make_cache()
    try:
        from mlx_lm.models.cache import make_prompt_cache

        return make_prompt_cache(model)
    except ImportError:
        pass
    try:
        from mlx_vlm.models.cache import make_prompt_cache as vlm_make_cache

        return vlm_make_cache(model)
    except ImportError:
        return None


def _resolve_mup_logit_scale(model: Any) -> float:
    """Return MiniCPM/muP hidden-to-logit scale factor (1.0 for non-muP models)."""
    args = getattr(model, "args", None)
    if args is None:
        return 1.0
    dim_base = getattr(args, "dim_model_base", None)
    hidden_size = getattr(args, "hidden_size", None)
    if dim_base and hidden_size and float(dim_base) > 0.0 and float(hidden_size) > 0.0:
        return float(dim_base) / float(hidden_size)
    return 1.0


def _resolve_head_weight(model: Any) -> tuple[mx.array, bool, bool]:
    """Return `(head_weight_bf16_or_fp, is_tied, head_trainable)`."""
    lm_head = getattr(model, "lm_head", None)
    if lm_head is not None:
        if hasattr(lm_head, "bits") and hasattr(lm_head, "scales"):
            w = mx.dequantize(
                lm_head.weight,
                lm_head.scales,
                lm_head.get("biases"),
                group_size=lm_head.group_size,
                bits=lm_head.bits,
                mode=getattr(lm_head, "mode", "affine"),
                dtype=mx.float32,
            ).astype(mx.bfloat16)
            return w, False, False
        trainable = "lm_head" in model.trainable_parameters()
        return lm_head.weight, False, trainable

    emb = model.model.embed_tokens
    if hasattr(emb, "bits") and hasattr(emb, "scales"):
        w = mx.dequantize(
            emb.weight,
            emb.scales,
            emb.get("biases"),
            group_size=emb.group_size,
            bits=emb.bits,
            mode=getattr(emb, "mode", "affine"),
            dtype=mx.float32,
        ).astype(mx.bfloat16)
        return w, True, False
    trainable = "embed_tokens" in model.model.trainable_parameters()
    return emb.weight, True, trainable


def _create_causal_mask(hidden: mx.array) -> Any:
    if hidden.shape[1] <= 1:
        return None
    try:
        from mlx_lm.models.base import create_attention_mask

        return create_attention_mask(hidden, cache=None)
    except ImportError:
        return "causal"


def _call_decoder_layer(layer: nn.Module, h: mx.array, mask: Any) -> mx.array:
    """Invoke a decoder layer cleanly regardless of positional/keyword `mask`/`cache` signature."""
    try:
        return layer(h, mask=mask, cache=None)
    except TypeError:
        sig = inspect.signature(layer.__call__)
        params = list(sig.parameters.keys())
        if len(params) >= 3:
            return layer(h, mask, None)
        if len(params) == 2:
            return layer(h, mask)
        return layer(h)


def _forward_mlx_lm_backbone(
    model: nn.Module,
    full_ids: mx.array,
    *,
    gradient_checkpointing: bool,
) -> mx.array:
    """Run `model.model` backbone returning `[1, L, D]` hidden states with checkpointing option."""
    inputs = full_ids[None, :]
    if not gradient_checkpointing:
        return model.model(inputs, cache=None)

    inner = model.model
    h = inner.embed_tokens(inputs)
    args = getattr(model, "args", None) or getattr(inner, "args", None)
    scale_emb = getattr(args, "scale_emb", None) if args is not None else None
    if scale_emb is not None and float(scale_emb) != 1.0:
        h = h * float(scale_emb)

    mask = _create_causal_mask(h)
    for layer in inner.layers:

        def _run_layer(x_in: mx.array, _layer: nn.Module = layer, _mask: Any = mask) -> mx.array:
            return _call_decoder_layer(_layer, x_in, _mask)

        h = mx.checkpoint(_run_layer)(h)

    if hasattr(inner, "norm") and inner.norm is not None:
        h = inner.norm(h)
    return h


def load_mlx_lm_model(
    model_path: str,
    *,
    dequantize_lm_head: bool = True,
    freeze_embeddings: bool = False,
    wired_limit_gb: int = 240,
) -> tuple[Any, Any]:
    """Load any `mlx-lm` model (e.g. `openbmb/MiniCPM5-15B-A2.5B`) for MetalRL training."""
    try:
        from mlx_lm import load as mlx_lm_load
    except ImportError as exc:
        raise ImportError(
            "mlx-lm is required for load_mlx_lm_model. Install with `uv sync --extra lm`."
        ) from exc

    max_ws = mx.device_info().get("max_recommended_working_set_size", 0)
    target_wired = wired_limit_gb * (1024**3)
    if target_wired > 0:
        mx.set_wired_limit(min(max_ws, target_wired) if max_ws > 0 else target_wired)
    mx.set_cache_limit(8 * (1024**3))

    model, tokenizer = mlx_lm_load(model_path)

    if dequantize_lm_head and hasattr(model, "lm_head") and model.lm_head is not None:
        head = model.lm_head
        if hasattr(head, "bits") and hasattr(head, "scales"):
            model.lm_head = _dequantize_linear(head, target_dtype=mx.bfloat16)

    model.unfreeze()
    for _, mod in model.named_modules():
        if hasattr(mod, "bits") and hasattr(mod, "group_size"):
            mod.freeze()

    if freeze_embeddings:
        if hasattr(model, "model") and hasattr(model.model, "embed_tokens"):
            model.model.embed_tokens.freeze()
        if hasattr(model, "lm_head") and model.lm_head is not None:
            model.lm_head.freeze()

    mx.eval(model.parameters())
    mx.synchronize()
    mx.clear_cache()
    return model, tokenizer


def format_mlx_lm_prompt(
    tokenizer: Any,
    user_text: str,
    *,
    system_prompt: str | None = None,
) -> tuple[str, list[int]]:
    """Format a prompt using the tokenizer's chat template (or plain text fallback)."""
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_text})

    if hasattr(tokenizer, "apply_chat_template"):
        try:
            rendered = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            try:
                token_ids = tokenizer.encode(rendered, add_special_tokens=False)
            except TypeError:
                token_ids = tokenizer.encode(rendered)
            return rendered, [int(x) for x in token_ids]
        except Exception:  # noqa: BLE001
            pass

    rendered = f"{system_prompt}\n\n{user_text}\n" if system_prompt else user_text
    try:
        token_ids = tokenizer.encode(rendered, add_special_tokens=False)
    except TypeError:
        token_ids = tokenizer.encode(rendered)
    return rendered, [int(x) for x in token_ids]


class MLXLMRolloutEngine(RolloutEngine):
    """Colocated UMA grouped rollout engine for `mlx-lm` models (MiniCPM5, Qwen3, Llama, etc.)."""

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
            eos = getattr(tokenizer, "eos_token_ids", None) or getattr(
                tokenizer, "eos_token_id", None
            )
            if isinstance(eos, int):
                self.eos_token_ids = {eos}
            elif eos:
                self.eos_token_ids = {int(x) for x in eos}
            else:
                self.eos_token_ids = set()

    def generate(
        self,
        prompts: Sequence[PromptItem],
        config: RolloutConfig,
    ) -> list[Trajectory]:
        self.model.eval()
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

                batched_ids = mx.repeat(prompt_ids, cur_b, axis=0) if cur_b > 1 else prompt_ids
                cache = _make_lm_cache(self.model)
                next_logits = prefill_tokens(
                    self.model,
                    batched_ids,
                    cache,
                    prefill_chunk_size=config.prefill_chunk_size,
                )
                comp_tokens, comp_lps, finished = async_decode_batch(
                    self.model,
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
        mx.clear_cache()


class MLXLMLearner(Learner):
    """Generic O(chunk * V) RLVR learner for `mlx-lm` causal LMs (including MiniCPM5-15B MoE)."""

    def __init__(
        self,
        model: Any,
        optimizer: HybridMuonAdamW,
        *,
        logit_scale: float | None = None,
        softcap: float | None = None,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.logit_scale = (
            float(logit_scale) if logit_scale is not None else _resolve_mup_logit_scale(model)
        )
        args = getattr(model, "args", None)
        default_cap = getattr(args, "final_logit_softcapping", None) if args is not None else None
        self.softcap = (
            float(softcap)
            if softcap is not None
            else (float(default_cap) if default_cap else None)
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
        head_weight, tied, head_trainable = _resolve_head_weight(self.model)
        logit_scale = self.logit_scale

        def _backbone_proxy_loss(
            mdl: nn.Module,
            full_ids: mx.array,
            prompt_len: int,
            comp_len: int,
            grad_h: mx.array,
        ) -> mx.array:
            hidden = _forward_mlx_lm_backbone(
                mdl,
                full_ids,
                gradient_checkpointing=config.gradient_checkpointing,
            )
            comp_hidden = hidden[0, prompt_len - 1 : prompt_len - 1 + comp_len, :]
            if logit_scale != 1.0:
                comp_hidden = comp_hidden * logit_scale
            return mx.sum(
                comp_hidden.astype(mx.float32) * mx.stop_gradient(grad_h.astype(mx.float32))
            )

        backbone_vg = nn.value_and_grad(self.model, _backbone_proxy_loss)

        acc_grads: Any = None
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

        was_training = bool(self.model.training)
        self.model.train()
        try:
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

                if config.loss_reduction == "token":
                    traj_weight = trainable_n / max(1, total_active_tokens)
                else:
                    traj_weight = 1.0 / len(prepared)

                # Stage 1: Detached backbone forward -> O(chunk * V) head backward
                hidden_det = mx.stop_gradient(self.model.model(full_ids[None, :], cache=None))
                comp_h_det = hidden_det[0, prompt_len - 1 : prompt_len - 1 + comp_len, :]
                if logit_scale != 1.0:
                    comp_h_det = comp_h_det * logit_scale
                mx.eval(comp_h_det)
                del hidden_det

                loss_val, grad_h, grad_w, m_t = chunked_rlvr_head_backward(
                    comp_h_det,
                    head_weight,
                    comp_ids,
                    old_lps,
                    traj.advantage,
                    loss_mask=mask_arr,
                    chunk_size=config.logprob_chunk_size,
                    softcap=self.softcap,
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
                        acc_head_grad = grad_w if acc_head_grad is None else acc_head_grad + grad_w
                        mx.eval(acc_head_grad)
                        del grad_w

                    # Stage 2: Backpropagate `grad_h` through checkpointed backbone
                    _, grads = backbone_vg(self.model, full_ids, prompt_len, comp_len, grad_h)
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
        finally:
            if not was_training:
                self.model.eval()

        if acc_grads is None and acc_head_grad is None:
            grad_norm = 0.0
        else:
            if head_trainable and acc_head_grad is not None and acc_grads is not None:
                if tied:
                    emb_g = acc_grads["model"]["embed_tokens"]["weight"]
                    acc_grads["model"]["embed_tokens"]["weight"] = emb_g + acc_head_grad
                else:
                    acc_grads["lm_head"] = {"weight": acc_head_grad}

            if dist.is_distributed:
                acc_grads = tree_map(lambda g: dist.all_mean(g), acc_grads)

            grad_norm = self.optimizer.update(self.model, acc_grads)
            del acc_grads, acc_head_grad
            gc.collect()
            mx.eval(self.model.parameters())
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
