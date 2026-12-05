"""Rollout engine interfaces and concurrent multi-turn rollout orchestration."""

from metalrl.rollout.agent import (
    AgentRolloutEngine,
    MLXTurnGenerator,
    TurnGenerator,
    TurnOutput,
    TurnRequest,
    default_format_observation,
    truncate_observation,
)
from metalrl.rollout.base import RolloutEngine
from metalrl.rollout.decoding import (
    prefill_tokens,
    sample_with_logprob,
    slice_trajectory_for_training,
)

__all__ = [
    "AgentRolloutEngine",
    "MLXTurnGenerator",
    "RolloutEngine",
    "TurnGenerator",
    "TurnOutput",
    "TurnRequest",
    "default_format_observation",
    "prefill_tokens",
    "sample_with_logprob",
    "slice_trajectory_for_training",
    "truncate_observation",
]
