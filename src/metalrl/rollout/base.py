"""Abstract RolloutEngine supporting both colocated UMA and disaggregated workers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from metalrl.config import RolloutConfig
from metalrl.rollout.decoding import (
    prefill_tokens as prefill_with_chunks,
)
from metalrl.rollout.decoding import (
    sample_with_logprob,
    slice_trajectory_for_training,
)
from metalrl.types import PromptItem, Trajectory

__all__ = [
    "RolloutEngine",
    "prefill_with_chunks",
    "sample_with_logprob",
    "slice_trajectory_for_training",
]


class RolloutEngine(ABC):
    """Generates grouped trajectories for a batch of prompts."""

    @abstractmethod
    def generate(
        self,
        prompts: Sequence[PromptItem],
        config: RolloutConfig,
    ) -> list[Trajectory]:
        """Generate `config.group_size` completions per prompt."""

    def sync_weights(self, weights: object) -> None:
        """Hook to refresh rollout weights; no-op when sharing UMA arrays in-process."""
        del weights
        return None

    def release_cache(self) -> None:
        """Hook to release KV/recurrent caches before entering the backward pass."""
        return None
