"""Qwen4-35B-A3B (GDN + QSA + 256-expert MoE + PLE) adapter for MetalRL.

Supports zero-VRAM BF16 mmap offload of the ~41 GB sharded N-gram PLE table, batched group
rollout, O(chunk * V) decoupled head backward, and layer-wise gradient checkpointing so
full-parameter 35B-A3B RLVR fits cleanly inside a 256 GB Apple Silicon host.
"""

from __future__ import annotations

import gc
import json
import mmap
import struct
from bisect import bisect_right
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_map

from metalrl.config import RolloutConfig, TrainConfig
from metalrl.distributed import DistContext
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


class MmapShardedEmbedding(nn.Module):
    """Bit-exact BF16 row-addressable mmap reader for Qwen4's 128 N-gram shards (~41 GB).

    Replaces GPU-resident `ShardedEmbedding` so the frozen N-gram table consumes 0 GB of GPU
    wired memory while reading only the active token rows (~256 bytes/row) on demand.
    """

    def __init__(self, model_dir: Path, shard_prefix: str, num_shards: int, dims: int) -> None:
        super().__init__()
        index_path = model_dir / "model.safetensors.index.json"
        weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))[
            "weight_map"
        ]

        self._files: dict[str, Any] = {}
        self._mmaps: dict[str, mmap.mmap] = {}
        self._headers: dict[str, tuple[int, dict[str, Any]]] = {}
        self._shard_meta: list[tuple[mmap.mmap, int, int]] = []
        offsets = [0]
        self.dims = dims
        self.row_bytes = dims * 2  # BF16 = 2 bytes per element

        for s in range(num_shards):
            key = f"{shard_prefix}.shard_{s}.weight"
            fname = weight_map[key]
            if fname not in self._mmaps:
                f = open(model_dir / fname, "rb")
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                header_len = struct.unpack("<Q", mm[:8])[0]
                header = json.loads(mm[8 : 8 + header_len].decode("utf-8"))
                self._files[fname] = f
                self._mmaps[fname] = mm
                self._headers[fname] = (8 + header_len, header)
            data_base, header = self._headers[fname]
            entry = header[key]
            num_rows = int(entry["shape"][0])
            byte_start = data_base + int(entry["data_offsets"][0])
            self._shard_meta.append((self._mmaps[fname], byte_start, num_rows))
            offsets.append(offsets[-1] + num_rows)

        self.shard_offsets = tuple(offsets)

    def __call__(self, indices: mx.array) -> mx.array:
        flat = indices.reshape(-1)
        mx.eval(flat)
        host_indices = flat.tolist()
        n = len(host_indices)
        if n == 0:
            return mx.zeros((*indices.shape, self.dims), dtype=mx.bfloat16)

        out_u16 = np.empty((n, self.dims), dtype=np.uint16)
        row_bytes = self.row_bytes
        for i, raw_idx in enumerate(host_indices):
            idx = int(raw_idx)
            s_idx = bisect_right(self.shard_offsets, idx) - 1
            local_row = idx - self.shard_offsets[s_idx]
            mm, base, _ = self._shard_meta[s_idx]
            pos = base + local_row * row_bytes
            out_u16[i] = np.frombuffer(mm, dtype=np.uint16, count=self.dims, offset=pos)

        arr = mx.array(out_u16).view(mx.bfloat16).reshape(*indices.shape, self.dims)
        return mx.stop_gradient(arr)


def _ensure_qwen4_remapping() -> None:
    import mlx_vlm.models.qwen4_exp.config as q4_cfg
    import mlx_vlm.utils as vlm_utils

    vlm_utils.MODEL_REMAPPING.setdefault("qwen4_moe", "qwen4_exp")

    orig_v_from_dict = q4_cfg.VisionConfig.from_dict
    if not getattr(orig_v_from_dict, "_metalrl_patched", False):

        def _patched_v_from_dict(cls, params: dict[str, Any]):
            patched = dict(params)
            if patched.get("model_type") == "qwen4_moe_vision":
                patched["model_type"] = "qwen4_exp_vision"
            return orig_v_from_dict.__func__(cls, patched)

        _patched_v_from_dict._metalrl_patched = True  # type: ignore[attr-defined]
        q4_cfg.VisionConfig.from_dict = classmethod(_patched_v_from_dict)  # type: ignore[assignment]

    orig_from_dict = q4_cfg.ModelConfig.from_dict
    if not getattr(orig_from_dict, "_metalrl_patched", False):

        def _patched_from_dict(cls, params: dict[str, Any]):
            patched = dict(params)
            if patched.get("model_type") == "qwen4_moe":
                patched["model_type"] = "qwen4_exp"
            if isinstance(patched.get("vision_config"), dict):
                vc = dict(patched["vision_config"])
                if vc.get("model_type") == "qwen4_moe_vision":
                    vc["model_type"] = "qwen4_exp_vision"
                patched["vision_config"] = vc
            if isinstance(patched.get("text_config"), dict):
                tc = dict(patched["text_config"])
                if tc.get("model_type") == "qwen4_moe_text":
                    tc["model_type"] = "qwen4_exp_text"
                patched["text_config"] = tc
            return orig_from_dict.__func__(cls, patched)

        _patched_from_dict._metalrl_patched = True  # type: ignore[attr-defined]
        q4_cfg.ModelConfig.from_dict = classmethod(_patched_from_dict)  # type: ignore[assignment]


def _load_weights_without_ngram(
    resolved: Path,
    model: nn.Module,
) -> None:
    """Load safetensors weights skipping the ~41 GB N-gram shards (served via mmap instead)."""
    index_path = resolved / "model.safetensors.index.json"
    weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]

    by_file: dict[str, list[str]] = {}
    for k, fname in weight_map.items():
        if k.startswith("mtp.") or ".ngram_embedding.shard_" in k:
            continue
        by_file.setdefault(fname, []).append(k)

    raw_weights: dict[str, mx.array] = {}
    for fname, keys in by_file.items():
        fpath = resolved / fname
        loaded = mx.load(str(fpath))
        for k in keys:
            raw_weights[k] = loaded[k]
        del loaded

    sanitized = model.sanitize(raw_weights)
    del raw_weights
    model.load_weights(list(sanitized.items()), strict=False)
    del sanitized


def load_qwen4_35b(
    model_path: str = "Qwen/Qwen4-35B-A3B",
    *,
    freeze_vision: bool = True,
    freeze_ple: bool = True,
    freeze_indexer: bool = True,
    offload_ngram: bool = True,
    wired_limit_gb: int = 240,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load Qwen4-35B-A3B via mlx-vlm qwen4_exp backend with optional zero-VRAM N-gram offload."""
    import mlx_vlm.models.qwen4_exp as q4_pkg
    from mlx_vlm.utils import get_model_path, load_config, load_model
    from transformers import AutoTokenizer

    _ensure_qwen4_remapping()
    max_ws = mx.device_info().get("max_recommended_working_set_size", 0)
    target_wired = wired_limit_gb * (1024**3)
    mx.set_wired_limit(min(max_ws, target_wired) if max_ws > 0 else target_wired)
    mx.set_cache_limit(8 * (1024**3))

    resolved = Path(get_model_path(model_path))
    config = load_config(resolved)

    if offload_ngram and (resolved / "model.safetensors.index.json").exists():
        model_cfg = q4_pkg.ModelConfig.from_dict(config)
        model = q4_pkg.Model(model_cfg)
        for layer_idx, layer in enumerate(model.language_model.model.layers):
            ple = getattr(layer, "ple", None)
            if ple is not None and hasattr(ple, "ple_embedding"):
                pe = ple.ple_embedding
                dims = pe.ngram_embedding.dims
                num_shards = len(pe.ngram_embedding.shards)
                prefix = (
                    f"model.language_model.layers.{layer_idx}"
                    ".ple.ple_embedding.ngram_embedding"
                )
                pe.ngram_embedding = MmapShardedEmbedding(
                    model_dir=resolved,
                    shard_prefix=prefix,
                    num_shards=num_shards,
                    dims=dims,
                )
        _load_weights_without_ngram(resolved, model)
    else:
        model = load_model(resolved)

    tok_dir = resolved / "tokenizer-compat"
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir if tok_dir.exists() else resolved))

    model.freeze()
    model.language_model.unfreeze()

    if not freeze_vision and hasattr(model, "vision_tower"):
        model.vision_tower.unfreeze()

    if freeze_ple:
        for name, mod in model.language_model.named_modules():
            if "ple" in name.lower() or "ngram" in name.lower():
                mod.freeze()

    if freeze_indexer:
        for name, mod in model.language_model.named_modules():
            if "indexer" in name.lower():
                mod.freeze()

    mx.eval(model.parameters())
    mx.synchronize()
    mx.clear_cache()

    warm_ids = mx.array([[1, 2]], dtype=mx.int32)
    warm_cache = (
        model.language_model.make_cache()
        if hasattr(model.language_model, "make_cache")
        else None
    )
    warm_out = model.language_model(warm_ids, cache=warm_cache)
    mx.eval(warm_out.logits)
    mx.synchronize()
    del warm_cache, warm_out
    mx.clear_cache()
    return model, tokenizer, config


def format_qwen4_prompt(
    tokenizer: Any,
    user_text: str,
    *,
    enable_thinking: bool = False,
) -> tuple[str, list[int]]:
    """Format a user prompt with Qwen4 chat template and return `(text, token_ids)`."""
    messages = [{"role": "user", "content": user_text}]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        if not enable_thinking and "<think>" not in rendered and "</think>" not in rendered:
            rendered = rendered + "<think>\n</think>\n"
        token_ids = tokenizer.encode(rendered, add_special_tokens=False)
        return rendered, token_ids
    return user_text, tokenizer.encode(user_text)


class Qwen4TextRolloutEngine(RolloutEngine):
    """Colocated UMA rollout engine for Qwen4-35B-A3B supporting batched group decoding."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        stop_strings: tuple[str, ...] = (),
        *,
        batched: bool = True,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.stop_strings = tuple(s.lower() for s in stop_strings)
        self.batched = batched
        eos = getattr(tokenizer, "eos_token_id", 248044)
        self.eos_token_ids = {eos} if isinstance(eos, int) else set(eos or [248044])

    def generate(
        self,
        prompts: Sequence[PromptItem],
        config: RolloutConfig,
    ) -> list[Trajectory]:
        from mlx_vlm.models.cache import make_prompt_cache

        lm = self.model.language_model
        lm.eval()
        trajectories: list[Trajectory] = []
        g = config.group_size
        max_b = config.max_batch_size if config.max_batch_size is not None else g
        if not self.batched:
            max_b = 1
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
                cache = lm.make_cache() if hasattr(lm, "make_cache") else make_prompt_cache(lm)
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
        mx.clear_cache()


@contextmanager
def _differentiable_qwen4(lm: nn.Module) -> Iterator[None]:
    """Switch Qwen4 inference-only Metal kernels onto differentiable MLX paths during backward."""
    import mlx_vlm.models.qwen3_5.gated_delta as gd
    import mlx_vlm.models.qwen3_5.language as q35_lang
    import mlx_vlm.models.qwen4_exp.language as q4_lang
    import mlx_vlm.models.qwen4_exp.qsa_kernel as qsa_kernel
    import mlx_vlm.models.rope_utils as rope_utils

    orig_gd = gd.gated_delta_update
    orig_put = mx.put_along_axis
    orig_has_metal = rope_utils._HAS_METAL

    def _diff_update(*args: Any, **kwargs: Any) -> Any:
        kwargs["use_kernel"] = False
        return orig_gd(*args, **kwargs)

    def _diff_kernel(q, k, v, g, beta, state=None, mask=None):
        if q.shape[1] > 1 and g.ndim == 3:
            return gd.gated_delta_chunked(q, k, v, g, beta, state, mask)
        return gd.gated_delta_ops(q, k, v, g, beta, state, mask)

    def _sg_put(arr, indices, values, axis=None):
        return orig_put(arr, mx.stop_gradient(indices), values, axis=axis)

    targets = [
        (gd, "gated_delta_update", _diff_update),
        (gd, "gated_delta_kernel", _diff_kernel),
        (q35_lang, "gated_delta_update", _diff_update),
        (q4_lang, "gated_delta_update", _diff_update),
        (qsa_kernel, "select_qsa_execution_plan", lambda *a, **kw: None),
    ]
    saved = [
        (mod, attr, getattr(mod, attr), repl)
        for mod, attr, repl in targets
        if hasattr(mod, attr)
    ]
    fused_mods: list[tuple[Any, bool]] = []
    for _, mod in lm.named_modules():
        if hasattr(mod, "fused_apply"):
            fused_mods.append((mod, bool(mod.fused_apply)))
    try:
        rope_utils._HAS_METAL = False
        mx.put_along_axis = _sg_put
        for mod, _ in fused_mods:
            mod.fused_apply = False
        for mod, attr, _, repl in saved:
            setattr(mod, attr, repl)
        yield
    finally:
        rope_utils._HAS_METAL = orig_has_metal
        mx.put_along_axis = orig_put
        for mod, orig_flag in fused_mods:
            mod.fused_apply = orig_flag
        for mod, attr, orig, _ in saved:
            setattr(mod, attr, orig)


def _forward_qwen4_backbone(
    lang_model: nn.Module,
    full_ids: mx.array,
    *,
    gradient_checkpointing: bool,
) -> mx.array:
    """Run Qwen4 backbone with optional per-layer `mx.checkpoint`."""
    if not gradient_checkpointing:
        fwd_cache = lang_model.make_cache() if hasattr(lang_model, "make_cache") else None
        return lang_model.model(full_ids[None, :], cache=fwd_cache)

    import mlx_vlm.models.qwen4_exp.language as q4_lang

    inner = lang_model.model
    inputs = full_ids[None, :]
    hidden_states = inner.embed_tokens(inputs)
    hidden_states = mx.tile(hidden_states, (1, 1, inner.args.hc_count))
    caches = (
        lang_model.make_cache()
        if hasattr(lang_model, "make_cache")
        else [None] * len(inner.layers)
    )
    fa_mask = q4_lang._create_qwen4_exp_attention_mask(hidden_states, caches[inner.fa_idx])
    ssm_mask = q4_lang._create_qwen3_5_ssm_mask(hidden_states, caches[inner.ssm_idx])

    for layer in inner.layers:
        layer_mask = ssm_mask if layer.is_linear else fa_mask

        def _run_layer(
            h_in: mx.array,
            ids_in: mx.array,
            _layer: nn.Module = layer,
            _mask: Any = layer_mask,
        ) -> mx.array:
            fresh_cache = (
                q4_lang.ArraysCache(size=4 if "ple" in _layer else 2)
                if _layer.is_linear
                else q4_lang.QSAKVCache()
            )
            return _layer(
                h_in, mx.stop_gradient(ids_in), mask=_mask, cache=fresh_cache, position_ids=None
            )

        if layer.trainable_parameters():
            hidden_states = nn.utils.checkpoint(layer, _run_layer)(hidden_states, inputs)
        else:
            hidden_states = mx.checkpoint(_run_layer)(hidden_states, inputs)

    return inner.hyper_connection_mixer(hidden_states)


class Qwen4FullParamLearner(Learner):
    """Full-parameter RLVR learner for Qwen4-35B-A3B with O(C*V) head backward & 8-bit Muon."""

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
        tied = bool(lm.args.tie_word_embeddings)
        head_weight = lm.model.embed_tokens.weight if tied else lm.lm_head.weight
        head_trainable = (
            "embed_tokens" in lm.model.trainable_parameters()
            if tied
            else "lm_head" in lm.trainable_parameters()
        )

        def _backbone_proxy_loss(
            lang_model: nn.Module,
            full_ids: mx.array,
            prompt_len: int,
            comp_len: int,
            grad_h: mx.array,
        ) -> mx.array:
            hidden = _forward_qwen4_backbone(
                lang_model,
                full_ids,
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

        with _differentiable_qwen4(lm):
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

                # Stage 1: Detached forward -> O(chunk * V) head backward
                fwd_cache = lm.make_cache() if hasattr(lm, "make_cache") else None
                hidden_det = mx.stop_gradient(lm.model(full_ids[None, :], cache=fwd_cache))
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
                        acc_head_grad = grad_w if acc_head_grad is None else acc_head_grad + grad_w
                        mx.eval(acc_head_grad)
                        del grad_w

                    # Stage 2: Backpropagate `grad_h` through the backbone
                    _, grads = backbone_vg(lm, full_ids, prompt_len, comp_len, grad_h)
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

            grad_norm = self.optimizer.update(lm, acc_grads)
            del acc_grads, acc_head_grad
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
