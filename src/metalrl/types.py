"""Core data structures shared across Rollout, Verifier, Buffer, and Learner."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class PromptItem:
    """Single prompt input with metadata required by the verifier."""

    prompt_id: str
    prompt_text: str
    prompt_tokens: list[int]
    ground_truth: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Trajectory:
    """Single rollout completion (single- or multi-turn) with logprobs, mask, reward, advantage."""

    prompt_id: str
    prompt_tokens: list[int]
    completion_tokens: list[int]
    completion_text: str
    old_logprobs: list[float]
    reward: float = 0.0
    advantage: float = 0.0
    finished: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)
    loss_mask: list[float] | None = None
    num_turns: int = 1
    truncated: bool = False
    env_reward: float | None = None
    timing: dict[str, float] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return len(self.prompt_tokens) + len(self.completion_tokens)

    @property
    def effective_loss_mask(self) -> list[float]:
        """Per-token policy loss mask aligned with `completion_tokens` (1=assistant, 0=env)."""
        if self.loss_mask is not None:
            return self.loss_mask
        return [1.0] * len(self.completion_tokens)

    @property
    def trainable_tokens(self) -> int:
        """Number of assistant tokens that contribute to the RLVR policy gradient."""
        if self.loss_mask is None:
            return len(self.completion_tokens)
        return sum(1 for m in self.loss_mask if m > 0.0)


@dataclass(slots=True)
class RolloutBatch:
    """Grouped trajectories produced for a single RLVR optimization step."""

    step: int
    trajectories: list[Trajectory]

    @property
    def num_trajectories(self) -> int:
        return len(self.trajectories)

    @property
    def total_completion_tokens(self) -> int:
        return sum(len(t.completion_tokens) for t in self.trajectories)

    @property
    def total_trainable_tokens(self) -> int:
        return sum(t.trainable_tokens for t in self.trajectories)

    @property
    def mean_turns(self) -> float:
        if not self.trajectories:
            return 0.0
        return sum(t.num_turns for t in self.trajectories) / len(self.trajectories)

    @property
    def truncated_frac(self) -> float:
        if not self.trajectories:
            return 0.0
        return sum(1 for t in self.trajectories if t.truncated) / len(self.trajectories)


@dataclass(slots=True)
class TrainMetrics:
    """Observable metrics emitted after each RLVR optimization step."""

    step: int
    loss: float
    mean_reward: float
    mean_completion_tokens: float
    rollout_seconds: float
    verify_seconds: float
    update_seconds: float
    extra: dict[str, float] = field(default_factory=dict)
