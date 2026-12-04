"""MLX distributed wrapper with zero-overhead single-node fallback and JACCL support."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import mlx.core as mx

_DIST_ENV_VARS = (
    "MLX_RANK",
    "MLX_HOSTFILE",
    "OMPI_COMM_WORLD_RANK",
    "PMI_RANK",
    "JACCL_IBV_DEVICES",
)


@dataclass(slots=True)
class DistContext:
    """Thin wrapper over mlx.core.distributed.Group."""

    group: Any | None
    rank: int
    world_size: int
    backend: str

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    @property
    def is_master(self) -> bool:
        return self.rank == 0

    def all_sum(self, x: mx.array) -> mx.array:
        if not self.is_distributed:
            return x
        return mx.distributed.all_sum(x, group=self.group)

    def all_mean(self, x: mx.array) -> mx.array:
        if not self.is_distributed:
            return x
        return mx.distributed.all_sum(x, group=self.group) / self.world_size


def init_distributed(backend: str = "auto") -> DistContext:
    """Initialize MLX distributed group; falls back cleanly to single-node mode."""
    if not mx.distributed.is_available():
        return DistContext(group=None, rank=0, world_size=1, backend="none")
    if backend == "auto" and not any(k in os.environ for k in _DIST_ENV_VARS):
        return DistContext(group=None, rank=0, world_size=1, backend="local")

    group = mx.distributed.init(strict=False, backend="any" if backend == "auto" else backend)
    if group is None or group.size() <= 1:
        return DistContext(group=group, rank=0, world_size=1, backend="local")

    return DistContext(
        group=group,
        rank=group.rank(),
        world_size=group.size(),
        backend=backend,
    )
