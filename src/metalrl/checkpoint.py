"""Safetensors-based checkpoint saving and resuming for models and 8-bit HybridMuonAdamW."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

from metalrl.optim import HybridMuonAdamW


def save_checkpoint(
    ckpt_root: str | Path,
    step: int,
    model: nn.Module,
    optimizer: HybridMuonAdamW | None = None,
    *,
    trainable_only: bool = True,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save trainable (or full) model weights and 8-bit optimizer state under `step_XXXXXX/`."""
    step_dir = Path(ckpt_root) / f"step_{step:06d}"
    step_dir.mkdir(parents=True, exist_ok=True)

    param_tree = model.trainable_parameters() if trainable_only else model.parameters()
    flat_weights = {
        k: v for k, v in tree_flatten(param_tree) if isinstance(v, mx.array)
    }
    if flat_weights:
        mx.eval(list(flat_weights.values()))
        mx.save_safetensors(str(step_dir / "weights.safetensors"), flat_weights)

    opt_meta: dict[str, Any] | None = None
    if optimizer is not None:
        opt_tensors, opt_meta = optimizer.state_dict()
        if opt_tensors:
            mx.eval(list(opt_tensors.values()))
            mx.save_safetensors(str(step_dir / "optimizer.safetensors"), opt_tensors)

    meta: dict[str, Any] = {
        "step": step,
        "trainable_only": trainable_only,
        "num_weight_tensors": len(flat_weights),
        "optimizer": opt_meta,
        "extra": extra or {},
    }
    (step_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return step_dir


def latest_checkpoint(ckpt_root: str | Path) -> Path | None:
    """Return the most recent `step_XXXXXX` checkpoint directory if any exists."""
    root = Path(ckpt_root)
    if not root.exists():
        return None
    candidates = sorted(
        p
        for p in root.iterdir()
        if p.is_dir() and p.name.startswith("step_") and (p / "meta.json").exists()
    )
    return candidates[-1] if candidates else None


def load_checkpoint(
    ckpt_dir: str | Path,
    model: nn.Module,
    optimizer: HybridMuonAdamW | None = None,
) -> dict[str, Any]:
    """Load saved weights and optimizer state back into `model` and `optimizer`."""
    step_dir = Path(ckpt_dir)
    meta: dict[str, Any] = json.loads((step_dir / "meta.json").read_text(encoding="utf-8"))

    weights_path = step_dir / "weights.safetensors"
    if weights_path.exists():
        loaded = mx.load(str(weights_path))
        model.update(tree_unflatten(list(loaded.items())))
        mx.eval(model.parameters())

    opt_path = step_dir / "optimizer.safetensors"
    if optimizer is not None and meta.get("optimizer") is not None:
        opt_tensors = mx.load(str(opt_path)) if opt_path.exists() else {}
        optimizer.load_state_dict(opt_tensors, meta["optimizer"])

    return meta
