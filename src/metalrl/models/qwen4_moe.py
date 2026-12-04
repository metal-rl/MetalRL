"""Qwen4-35B-A3B (GDN + QSA + 256-expert MoE + PLE) adapter for MetalRL.

Supports zero-VRAM BF16 mmap offload of the ~41 GB sharded N-gram PLE table so full-parameter
35B-A3B RLVR fits cleanly inside a 256 GB Apple Silicon host.
"""

from __future__ import annotations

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
from metalrl.loss import chunked_logprobs, rlvr_policy_loss
from metalrl.models.unlimited_svg import _sample_with_logprob
from metalrl.optim import HybridMuonAdamW
from metalrl.rollout import RolloutEngine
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
        # Replace ShardedEmbedding with zero-VRAM mmap reader before loading weights.
        text_cfg = model_cfg.text_config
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
        del text_cfg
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


class Qwen4TextRolloutEngine(RolloutEngine):
    """Colocated UMA rollout engine for Qwen4-35B-A3B."""

    def __init__(self, model: Any, tokenizer: Any, stop_strings: tuple[str, ...] = ()) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.stop_strings = tuple(s.lower() for s in stop_strings)
        eos = getattr(tokenizer, "eos_token_id", 248044)
        self.eos_token_ids = {eos} if isinstance(eos, int) else set(eos or [248044])

    def generate(
        self,
        prompts: Sequence[PromptItem],
        config: RolloutConfig,
    ) -> list[Trajectory]:
        from mlx_vlm.models.cache import make_prompt_cache

        lm = self.model.language_model
        trajectories: list[Trajectory] = []
        g = config.group_size

        for prompt in prompts:
            prompt_ids = mx.array([prompt.prompt_tokens], dtype=mx.int32)
            for _ in range(g):
                cache = lm.make_cache() if hasattr(lm, "make_cache") else make_prompt_cache(lm)
                out = lm(prompt_ids, cache=cache)
                next_logits = out.logits[:, -1, :]

                comp_tokens: list[int] = []
                comp_lps: list[float] = []
                finished = False
                recent_text = ""

                for _ in range(config.max_new_tokens):
                    tokens, lps = _sample_with_logprob(
                        next_logits,
                        temperature=config.temperature,
                        top_p=config.top_p,
                    )
                    mx.eval(tokens, lps)
                    tid = int(tokens[0].item())
                    comp_tokens.append(tid)
                    comp_lps.append(float(lps[0].item()))

                    if tid in self.eos_token_ids:
                        finished = True
                        break
                    if self.stop_strings:
                        piece = self.tokenizer.decode([tid], skip_special_tokens=False)
                        recent_text = (recent_text + piece)[-24:].lower()
                        if any(s in recent_text for s in self.stop_strings):
                            finished = True
                            break

                    out = lm(tokens[:, None], cache=cache)
                    next_logits = out.logits[:, -1, :]

                del cache
                text = self.tokenizer.decode(comp_tokens, skip_special_tokens=True)
                trajectories.append(
                    Trajectory(
                        prompt_id=prompt.prompt_id,
                        prompt_tokens=prompt.prompt_tokens,
                        completion_tokens=comp_tokens,
                        completion_text=text,
                        old_logprobs=comp_lps,
                        finished=finished,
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


class Qwen4FullParamLearner(Learner):
    """Full-parameter RLVR learner for Qwen4-35B-A3B using 8-bit HybridMuonAdamW."""

    def __init__(self, model: Any, optimizer: HybridMuonAdamW) -> None:
        self.model = model
        self.optimizer = optimizer

    def update(self, batch: RolloutBatch, config: TrainConfig, dist: DistContext) -> float:
        lm = self.model.language_model

        def _micro_loss(
            lang_model: nn.Module,
            full_ids: mx.array,
            prompt_len: int,
            comp_ids: mx.array,
            old_lps: mx.array,
            advantage: float,
        ) -> mx.array:
            comp_len = comp_ids.shape[0]
            fwd_cache = lang_model.make_cache() if hasattr(lang_model, "make_cache") else None
            hidden = lang_model.model(full_ids[None, :], cache=fwd_cache)
            comp_hidden = hidden[0, prompt_len - 1 : prompt_len - 1 + comp_len, :]
            head_weight = (
                lang_model.model.embed_tokens.weight
                if lang_model.args.tie_word_embeddings
                else lang_model.lm_head.weight
            )
            new_lps = chunked_logprobs(
                comp_hidden,
                head_weight,
                comp_ids,
                chunk_size=config.logprob_chunk_size,
            )
            adv = mx.full((comp_len,), advantage, dtype=mx.float32)
            mask = mx.ones((comp_len,), dtype=mx.float32)
            return rlvr_policy_loss(
                new_lps,
                old_lps,
                adv,
                mask,
                clip_low=config.clip_low,
                clip_high=config.clip_high,
                tis_max_ratio=config.tis_max_ratio,
                kl_beta=config.kl_beta,
            )

        loss_and_grad = nn.value_and_grad(lm, _micro_loss)
        acc_grads: Any = None
        total_loss = 0.0
        active_count = 0

        with _differentiable_qwen4(lm):
            for traj in batch.trajectories:
                if not traj.completion_tokens or abs(traj.advantage) < 1e-8:
                    continue

                prompt_len = len(traj.prompt_tokens)
                full_seq = traj.prompt_tokens + traj.completion_tokens[:-1]
                full_ids = mx.array(full_seq, dtype=mx.int32)
                comp_ids = mx.array(traj.completion_tokens, dtype=mx.int32)
                old_lps = mx.array(traj.old_logprobs, dtype=mx.float32)

                loss, grads = loss_and_grad(
                    lm, full_ids, prompt_len, comp_ids, old_lps, traj.advantage
                )
                if acc_grads is None:
                    acc_grads = grads
                else:
                    acc_grads = tree_map(lambda a, b: a + b, acc_grads, grads)

                mx.eval(loss, acc_grads)
                del grads
                mx.clear_cache()
                total_loss += float(loss.item())
                active_count += 1

        if active_count == 0 or acc_grads is None:
            return 0.0

        if active_count > 1 or dist.is_distributed:
            inv_n = 1.0 / active_count
            mean_grads = tree_map(lambda g: dist.all_mean(g * inv_n), acc_grads)
            del acc_grads
        else:
            mean_grads = acc_grads
            del acc_grads
        self.optimizer.update(lm, mean_grads)
        del mean_grads
        import gc

        gc.collect()
        mx.eval(lm.parameters())
        mx.synchronize()
        mx.clear_cache()
        return total_loss / active_count

    def get_weights(self) -> object:
        return None
