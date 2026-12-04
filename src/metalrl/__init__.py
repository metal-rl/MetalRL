"""MetalRL: Native Apple Silicon RLVR training framework built on MLX."""

from metalrl.config import (
    DistributedConfig,
    OptimizerConfig,
    RolloutConfig,
    TrainConfig,
)
from metalrl.types import PromptItem, RolloutBatch, TrainMetrics, Trajectory

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DistributedConfig",
    "OptimizerConfig",
    "PromptItem",
    "RolloutBatch",
    "RolloutConfig",
    "TrainConfig",
    "TrainMetrics",
    "Trajectory",
]
