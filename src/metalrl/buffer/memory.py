"""Trajectory buffer abstraction and group-relative advantage computation."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Sequence

from metalrl.types import RolloutBatch, Trajectory


def compute_group_advantages(
    trajectories: Sequence[Trajectory],
    *,
    normalize_std: bool = True,
    eps: float = 1e-6,
) -> None:
    """Compute group-relative advantages in-place (GRPO: normalize_std=True, Dr.GRPO: False)."""
    groups: dict[str, list[Trajectory]] = defaultdict(list)
    for traj in trajectories:
        groups[traj.prompt_id].append(traj)

    for group in groups.values():
        n = len(group)
        mean_r = sum(t.reward for t in group) / n
        if normalize_std and n > 1:
            var_r = sum((t.reward - mean_r) ** 2 for t in group) / n
            denom = math.sqrt(var_r) + eps
            if denom == 0.0:
                denom = 1.0
        else:
            denom = 1.0
        for traj in group:
            traj.advantage = (traj.reward - mean_r) / denom


class TrajectoryBuffer(ABC):
    """Buffer decoupling rollout production from learner consumption."""

    @abstractmethod
    def put(self, batch: RolloutBatch) -> None:
        """Push a scored rollout batch into the buffer."""

    @abstractmethod
    def get(self) -> RolloutBatch:
        """Pop the next batch for the learner."""

    @abstractmethod
    def __len__(self) -> int:
        """Number of pending batches in the buffer."""


class InMemoryTrajectoryBuffer(TrajectoryBuffer):
    """Zero-copy single-process FIFO buffer for colocated single-Mac training."""

    def __init__(self) -> None:
        self._queue: list[RolloutBatch] = []

    def put(self, batch: RolloutBatch) -> None:
        self._queue.append(batch)

    def get(self) -> RolloutBatch:
        if not self._queue:
            raise IndexError("TrajectoryBuffer is empty")
        return self._queue.pop(0)

    def __len__(self) -> int:
        return len(self._queue)
