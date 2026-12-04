"""Configuration dataclasses for MetalRL training runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass(slots=True)
class RolloutConfig:
    """Sampling and rollout engine configuration."""

    group_size: int = 8
    max_new_tokens: int = 2048
    temperature: float = 1.0
    top_p: float = 1.0
    rollout_precision: Literal["mxfp8", "bf16", "fp16"] = "bf16"


@dataclass(slots=True)
class OptimizerConfig:
    """Hybrid Muon + AdamW optimizer and precision configuration."""

    muon_lr: float = 1e-5
    adamw_lr: float = 2e-6
    weight_decay: float = 0.0
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    grad_clip_norm: float | None = 1.0
    master_dtype: Literal["fp16", "bf16", "fp32"] = "fp16"
    state_bits: Literal[8, 16, 32] = 8
    stochastic_rounding: bool = True
    freeze_patterns: tuple[str, ...] = ("ngram", "ple")


@dataclass(slots=True)
class DistributedConfig:
    """Distributed execution settings for single-Mac and JACCL TB5 RDMA clusters."""

    backend: Literal["auto", "jaccl", "ring", "mpi"] = "auto"
    mode: Literal["colocated", "dp", "disaggregated"] = "colocated"


@dataclass(slots=True)
class TrainConfig:
    """Top-level RLVR training configuration."""

    model_path: str = ""
    loss_type: Literal["grpo", "dr_grpo", "dapo"] = "dapo"
    loss_reduction: Literal["sequence", "token"] = "token"
    kl_beta: float = 0.0
    clip_low: float = 0.2
    clip_high: float = 0.28
    tis_max_ratio: float | None = 2.0
    prompts_per_step: int = 16
    micro_batch_size: int = 1
    logprob_chunk_size: int = 512
    gradient_checkpointing: bool = True
    num_steps: int = 100
    verifier_workers: int = 8
    checkpoint_dir: str | None = None
    checkpoint_every: int = 0
    log_jsonl: str | None = None
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    distributed: DistributedConfig = field(default_factory=DistributedConfig)
