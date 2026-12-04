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
    """Single rollout completion paired with logprobs, reward, and group advantage."""

    prompt_id: str
    prompt_tokens: list[int]
    completion_tokens: list[int]
    completion_text: str
    old_logprobs: list[float]
    reward: float = 0.0
    advantage: float = 0.0
    finished: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return len(self.prompt_tokens) + len(self.completion_tokens)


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
