"""Configuration dataclasses and serialization utilities for MetalRL training runs."""

from __future__ import annotations

import json
import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal


def _validate_keys(cls_name: str, data: dict[str, Any], valid_keys: set[str]) -> None:
    unknown = sorted(set(data.keys()) - valid_keys)
    if unknown:
        raise ValueError(f"Unknown {cls_name} config key(s): {', '.join(unknown)}")


def _to_tuple(val: Any) -> tuple[str, ...]:
    if val is None:
        return ()
    if isinstance(val, str):
        return (val,)
    return tuple(str(x) for x in val)


def _format_toml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, str):
        return json.dumps(val, ensure_ascii=False)
    if isinstance(val, (list, tuple)):
        return "[" + ", ".join(_format_toml_value(v) for v in val) + "]"
    raise TypeError(f"Unsupported TOML value type: {type(val).__name__}")


def _dump_toml(data: dict[str, Any]) -> str:
    lines: list[str] = []
    tables: list[tuple[str, dict[str, Any]]] = []
    for k, v in data.items():
        if v is None:
            continue
        if isinstance(v, dict):
            tables.append((k, v))
        else:
            lines.append(f"{k} = {_format_toml_value(v)}")
    for section, sub in tables:
        nested: list[tuple[str, dict[str, Any]]] = []
        scalar_lines: list[str] = []
        for sk, sv in sub.items():
            if sv is None:
                continue
            if isinstance(sv, dict):
                nested.append((f"{section}.{sk}", sv))
            else:
                scalar_lines.append(f"{sk} = {_format_toml_value(sv)}")
        if scalar_lines or not nested:
            if lines:
                lines.append("")
            lines.append(f"[{section}]")
            lines.extend(scalar_lines)
        for nsec, nsub in nested:
            if lines:
                lines.append("")
            lines.append(f"[{nsec}]")
            for nk, nv in nsub.items():
                if nv is not None:
                    lines.append(f"{nk} = {_format_toml_value(nv)}")
    return "\n".join(lines) + "\n"


def _is_verl_dict(data: dict[str, Any]) -> bool:
    return bool(
        set(data.keys())
        & {"actor_rollout_ref", "algorithm", "trainer", "data", "reward_model"}
    )


def _is_trl_dict(data: dict[str, Any]) -> bool:
    return bool(
        set(data.keys())
        & {
            "num_generations",
            "max_completion_length",
            "max_prompt_length",
            "model_name_or_path",
            "epsilon",
            "epsilon_high",
            "per_device_train_batch_size",
            "mask_truncated_completions",
        }
    )


def _norm_precision(raw: str | None) -> Literal["mxfp8", "bf16", "fp16"]:
    if not raw:
        return "bf16"
    s = str(raw).lower()
    if s in ("bf16", "bfloat16"):
        return "bf16"
    if s in ("fp16", "float16", "half"):
        return "fp16"
    if s == "mxfp8":
        return "mxfp8"
    return "bf16"


def _norm_loss_type(raw: str | None) -> Literal["grpo", "dr_grpo", "dapo"]:
    if not raw:
        return "dapo"
    s = str(raw).lower()
    if s in ("grpo", "dr_grpo", "dapo"):
        return s  # type: ignore[return-value]
    if s == "dr-grpo":
        return "dr_grpo"
    return "dapo"


@dataclass(slots=True)
class RolloutConfig:
    """Sampling, concurrency, and long-rollout engine configuration."""

    group_size: int = 8
    max_new_tokens: int = 2048
    temperature: float = 1.0
    top_p: float = 1.0
    rollout_precision: Literal["mxfp8", "bf16", "fp16"] = "bf16"
    # Multi-turn, concurrency, and long-rollout controls
    max_total_tokens: int | None = None
    max_turns: int = 1
    max_batch_size: int | None = None
    max_concurrent_envs: int = 4
    prefill_chunk_size: int | None = None
    kv_cache_bits: Literal[4, 8, 16] | None = None
    kv_cache_group_size: int = 64
    turn_timeout_seconds: float = 60.0
    episode_timeout_seconds: float = 600.0
    env_obs_max_chars: int = 8192
    stop_strings: tuple[str, ...] = ()
    mask_truncated: bool = False
    overlong_penalty: float = 0.0

    def validate(self) -> None:
        if self.group_size < 1:
            raise ValueError(f"rollout.group_size must be >= 1, got {self.group_size}")
        if self.max_new_tokens < 1:
            raise ValueError(f"rollout.max_new_tokens must be >= 1, got {self.max_new_tokens}")
        if self.max_total_tokens is not None and self.max_total_tokens < 1:
            raise ValueError(
                f"rollout.max_total_tokens must be >= 1 when set, got {self.max_total_tokens}"
            )
        if self.max_turns < 1:
            raise ValueError(f"rollout.max_turns must be >= 1, got {self.max_turns}")
        if self.max_batch_size is not None and self.max_batch_size < 1:
            raise ValueError(
                f"rollout.max_batch_size must be >= 1 when set, got {self.max_batch_size}"
            )
        if self.max_concurrent_envs < 1:
            raise ValueError(
                f"rollout.max_concurrent_envs must be >= 1, got {self.max_concurrent_envs}"
            )
        if self.prefill_chunk_size is not None and self.prefill_chunk_size < 1:
            raise ValueError(
                f"rollout.prefill_chunk_size must be >= 1 when set, got {self.prefill_chunk_size}"
            )
        if self.kv_cache_bits is not None and self.kv_cache_bits not in (4, 8, 16):
            raise ValueError(f"rollout.kv_cache_bits must be 4, 8, or 16, got {self.kv_cache_bits}")
        if self.kv_cache_group_size < 1:
            raise ValueError(
                f"rollout.kv_cache_group_size must be >= 1, got {self.kv_cache_group_size}"
            )
        if self.temperature < 0.0:
            raise ValueError(f"rollout.temperature must be >= 0, got {self.temperature}")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"rollout.top_p must be in (0, 1], got {self.top_p}")
        if self.turn_timeout_seconds <= 0.0:
            raise ValueError(
                f"rollout.turn_timeout_seconds must be > 0, got {self.turn_timeout_seconds}"
            )
        if self.episode_timeout_seconds <= 0.0:
            raise ValueError(
                f"rollout.episode_timeout_seconds must be > 0, got {self.episode_timeout_seconds}"
            )
        if self.env_obs_max_chars < 1:
            raise ValueError(
                f"rollout.env_obs_max_chars must be >= 1, got {self.env_obs_max_chars}"
            )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RolloutConfig:
        valid = {f.name for f in fields(cls)}
        _validate_keys("RolloutConfig", data, valid)
        kwargs = dict(data)
        if "stop_strings" in kwargs:
            kwargs["stop_strings"] = _to_tuple(kwargs["stop_strings"])
        return cls(**kwargs)


@dataclass(slots=True)
class EnvConfig:
    """Interactive RL environment and sandbox execution configuration."""

    env_type: str = "single_turn"
    runtime: Literal["auto", "podman", "docker", "local"] = "auto"
    tasks_dir: str | None = None
    task_ids: tuple[str, ...] = ()
    max_concurrent_sandboxes: int = 4
    command_timeout_seconds: float = 30.0
    setup_timeout_seconds: float = 120.0
    verify_timeout_seconds: float = 120.0
    image_override: str | None = None
    workdir: str = "/workspace"
    cleanup: bool = True
    prewarm_containers: int = 0
    persistent_shell: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.runtime not in ("auto", "podman", "docker", "local"):
            raise ValueError(f"env.runtime must be auto/podman/docker/local, got {self.runtime!r}")
        if self.max_concurrent_sandboxes < 1:
            raise ValueError(
                f"env.max_concurrent_sandboxes must be >= 1, got {self.max_concurrent_sandboxes}"
            )
        if self.prewarm_containers < 0:
            raise ValueError(
                f"env.prewarm_containers must be >= 0, got {self.prewarm_containers}"
            )
        if self.command_timeout_seconds <= 0.0:
            raise ValueError(
                f"env.command_timeout_seconds must be > 0, got {self.command_timeout_seconds}"
            )
        if self.setup_timeout_seconds <= 0.0:
            raise ValueError(
                f"env.setup_timeout_seconds must be > 0, got {self.setup_timeout_seconds}"
            )
        if self.verify_timeout_seconds <= 0.0:
            raise ValueError(
                f"env.verify_timeout_seconds must be > 0, got {self.verify_timeout_seconds}"
            )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EnvConfig:
        valid = {f.name for f in fields(cls)}
        _validate_keys("EnvConfig", data, valid)
        kwargs = dict(data)
        if "task_ids" in kwargs:
            kwargs["task_ids"] = _to_tuple(kwargs["task_ids"])
        if "extra" in kwargs and kwargs["extra"] is None:
            kwargs["extra"] = {}
        return cls(**kwargs)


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

    def validate(self) -> None:
        if self.muon_lr < 0.0 or self.adamw_lr < 0.0:
            raise ValueError("optimizer learning rates must be >= 0")
        if self.state_bits not in (8, 16, 32):
            raise ValueError(f"optimizer.state_bits must be 8, 16, or 32, got {self.state_bits}")
        if self.grad_clip_norm is not None and self.grad_clip_norm <= 0.0:
            raise ValueError(
                f"optimizer.grad_clip_norm must be > 0 when set, got {self.grad_clip_norm}"
            )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OptimizerConfig:
        valid = {f.name for f in fields(cls)}
        _validate_keys("OptimizerConfig", data, valid)
        kwargs = dict(data)
        if "freeze_patterns" in kwargs:
            kwargs["freeze_patterns"] = _to_tuple(kwargs["freeze_patterns"])
        return cls(**kwargs)


@dataclass(slots=True)
class DistributedConfig:
    """Distributed execution settings for single-Mac and JACCL TB5 RDMA clusters."""

    backend: Literal["auto", "jaccl", "ring", "mpi"] = "auto"
    mode: Literal["colocated", "dp", "disaggregated"] = "colocated"

    def validate(self) -> None:
        if self.backend not in ("auto", "jaccl", "ring", "mpi"):
            raise ValueError(f"distributed.backend invalid: {self.backend!r}")
        if self.mode not in ("colocated", "dp", "disaggregated"):
            raise ValueError(f"distributed.mode invalid: {self.mode!r}")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DistributedConfig:
        valid = {f.name for f in fields(cls)}
        _validate_keys("DistributedConfig", data, valid)
        return cls(**data)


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
    mis_ratio_min: float | None = None
    mis_ratio_max: float | None = None
    mis_seq_ratio_max: float | None = None
    prompts_per_step: int = 16
    micro_batch_size: int = 1
    logprob_chunk_size: int = 512
    gradient_checkpointing: bool = True
    max_train_seq_len: int | None = None
    dynamic_sampling: bool = False
    max_dynamic_resample_rounds: int = 2
    num_steps: int = 100
    verifier_workers: int = 8
    checkpoint_dir: str | None = None
    checkpoint_every: int = 0
    log_jsonl: str | None = None
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    distributed: DistributedConfig = field(default_factory=DistributedConfig)

    def validate(self) -> None:
        """Validate all training, rollout, environment, optimizer, and distributed invariants."""
        if self.loss_type not in ("grpo", "dr_grpo", "dapo"):
            raise ValueError(f"loss_type must be grpo/dr_grpo/dapo, got {self.loss_type!r}")
        if self.loss_reduction not in ("sequence", "token"):
            raise ValueError(f"loss_reduction must be sequence/token, got {self.loss_reduction!r}")
        if self.kl_beta < 0.0:
            raise ValueError(f"kl_beta must be >= 0, got {self.kl_beta}")
        if self.clip_low <= 0.0 or self.clip_high <= 0.0:
            raise ValueError("clip_low and clip_high must be > 0")
        if self.tis_max_ratio is not None and self.tis_max_ratio <= 0.0:
            raise ValueError(f"tis_max_ratio must be > 0 when set, got {self.tis_max_ratio}")
        if self.mis_ratio_min is not None and self.mis_ratio_min <= 0.0:
            raise ValueError(f"mis_ratio_min must be > 0 when set, got {self.mis_ratio_min}")
        if self.mis_ratio_max is not None and self.mis_ratio_max <= 0.0:
            raise ValueError(f"mis_ratio_max must be > 0 when set, got {self.mis_ratio_max}")
        if (
            self.mis_ratio_min is not None
            and self.mis_ratio_max is not None
            and self.mis_ratio_min >= self.mis_ratio_max
        ):
            raise ValueError(
                f"mis_ratio_min ({self.mis_ratio_min}) must be < "
                f"mis_ratio_max ({self.mis_ratio_max})"
            )
        if self.mis_seq_ratio_max is not None and self.mis_seq_ratio_max <= 1.0:
            raise ValueError(
                f"mis_seq_ratio_max must be > 1.0 when set, got {self.mis_seq_ratio_max}"
            )
        if self.prompts_per_step < 1:
            raise ValueError(f"prompts_per_step must be >= 1, got {self.prompts_per_step}")
        if self.micro_batch_size < 1:
            raise ValueError(f"micro_batch_size must be >= 1, got {self.micro_batch_size}")
        if self.logprob_chunk_size < 1:
            raise ValueError(f"logprob_chunk_size must be >= 1, got {self.logprob_chunk_size}")
        if self.max_train_seq_len is not None and self.max_train_seq_len < 2:
            raise ValueError(
                f"max_train_seq_len must be >= 2 when set, got {self.max_train_seq_len}"
            )
        if self.max_dynamic_resample_rounds < 0:
            raise ValueError(
                "max_dynamic_resample_rounds must be >= 0, "
                f"got {self.max_dynamic_resample_rounds}"
            )
        if self.num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {self.num_steps}")
        if self.verifier_workers < 1:
            raise ValueError(f"verifier_workers must be >= 1, got {self.verifier_workers}")
        if self.checkpoint_every < 0:
            raise ValueError(f"checkpoint_every must be >= 0, got {self.checkpoint_every}")
        self.rollout.validate()
        self.env.validate()
        self.optimizer.validate()
        self.distributed.validate()

    def to_dict(self) -> dict[str, Any]:
        """Serialize config to a JSON/TOML/YAML-compatible plain dict."""
        raw = asdict(self)
        raw["rollout"]["stop_strings"] = list(self.rollout.stop_strings)
        raw["env"]["task_ids"] = list(self.env.task_ids)
        raw["optimizer"]["freeze_patterns"] = list(self.optimizer.freeze_patterns)
        return raw

    @classmethod
    def from_verl(cls, data: dict[str, Any], *, validate: bool = True) -> TrainConfig:
        """Parse a veRL-style YAML/dict config (`data`, `actor_rollout_ref`, `algorithm`).

        Apple Silicon / MetalRL-specific knobs may optionally live under a `metalrl` block
        and interactive sandbox settings under an `env` block.
        """
        data_cfg = data.get("data") or {}
        arr_cfg = data.get("actor_rollout_ref") or {}
        model_cfg = arr_cfg.get("model") or {}
        roll_cfg = arr_cfg.get("rollout") or {}
        mt_cfg = roll_cfg.get("multi_turn") or {}
        actor_cfg = arr_cfg.get("actor") or {}
        optim_cfg = actor_cfg.get("optim") or {}
        algo_cfg = data.get("algorithm") or {}
        kl_ctrl = algo_cfg.get("kl_ctrl") or {}
        trainer_cfg = data.get("trainer") or {}
        env_raw = data.get("env") or {}
        metal_cfg = data.get("metalrl") or {}

        prompt_len = roll_cfg.get("prompt_length", data_cfg.get("max_prompt_length"))
        resp_len = roll_cfg.get("response_length", data_cfg.get("max_response_length"))
        max_new = int(resp_len) if resp_len is not None else 2048
        if "max_total_tokens" in metal_cfg and metal_cfg["max_total_tokens"] is not None:
            max_total: int | None = int(metal_cfg["max_total_tokens"])
        elif prompt_len is not None and resp_len is not None:
            max_total = int(prompt_len) + int(resp_len)
        else:
            max_total = None

        loss_agg = str(actor_cfg.get("loss_agg_mode", "token-mean")).lower()
        loss_reduction: Literal["sequence", "token"] = (
            "sequence" if loss_agg.startswith("seq") else "token"
        )

        clip_base = actor_cfg.get("clip_ratio")
        clip_low = float(
            actor_cfg.get("clip_ratio_low", clip_base if clip_base is not None else 0.2)
        )
        clip_high = float(
            actor_cfg.get("clip_ratio_high", clip_base if clip_base is not None else 0.28)
        )

        adv_est = algo_cfg.get("loss_type") or algo_cfg.get("adv_estimator")
        if adv_est is None:
            loss_type: Literal["grpo", "dr_grpo", "dapo"] = "dapo"
        elif str(adv_est).lower() == "grpo" and clip_high > clip_low and loss_reduction == "token":
            loss_type = "dapo"
        else:
            loss_type = _norm_loss_type(str(adv_est))

        kl_beta = 0.0
        if actor_cfg.get("use_kl_loss"):
            kl_beta = float(actor_cfg.get("kl_loss_coef", 0.0))
        elif algo_cfg.get("use_kl_in_reward"):
            kl_beta = float(kl_ctrl.get("kl_coef", algo_cfg.get("kl_coef", 0.0)))
        elif "kl_beta" in metal_cfg:
            kl_beta = float(metal_cfg["kl_beta"])

        base_lr = optim_cfg.get("lr")
        adamw_lr = float(
            metal_cfg.get("adamw_lr", base_lr if base_lr is not None else 2e-6)
        )
        muon_lr = float(
            metal_cfg.get("muon_lr", (float(base_lr) * 5.0) if base_lr is not None else 1e-5)
        )

        overlong_buf = algo_cfg.get("overlong_buffer") or {}
        overlong_penalty = float(
            metal_cfg.get(
                "overlong_penalty",
                overlong_buf.get("penalty_factor", 0.0) if overlong_buf.get("enable") else 0.0,
            )
        )
        filter_groups = algo_cfg.get("filter_groups") or {}

        env_extra = dict(env_raw.get("extra") or {})
        if isinstance(data_cfg, dict):
            for k in ("dataset", "dataset_id", "train_files", "num_problems", "max_prompt_length"):
                if k in data_cfg and data_cfg[k] is not None:
                    env_extra.setdefault(k, data_cfg[k])
        if isinstance(metal_cfg.get("benchmark"), dict):
            for k, v in metal_cfg["benchmark"].items():
                env_extra.setdefault(k, v)

        env_kwargs = {k: v for k, v in env_raw.items() if k != "extra"}
        env_kwargs["extra"] = env_extra
        env_obj = EnvConfig.from_dict(env_kwargs) if env_kwargs else EnvConfig()

        rollout = RolloutConfig(
            group_size=int(roll_cfg.get("n", 8)),
            max_new_tokens=max_new,
            temperature=float(roll_cfg.get("temperature", 1.0)),
            top_p=float(roll_cfg.get("top_p", 1.0)),
            rollout_precision=_norm_precision(roll_cfg.get("dtype")),
            max_total_tokens=max_total,
            max_turns=int(
                mt_cfg.get("max_assistant_turns", mt_cfg.get("max_turns", 1))
            ),
            max_batch_size=(
                int(metal_cfg["max_batch_size"])
                if metal_cfg.get("max_batch_size") is not None
                else None
            ),
            max_concurrent_envs=int(
                mt_cfg.get(
                    "max_concurrent_envs",
                    mt_cfg.get("concurrency", env_obj.max_concurrent_sandboxes),
                )
            ),
            prefill_chunk_size=(
                int(metal_cfg["prefill_chunk_size"])
                if metal_cfg.get("prefill_chunk_size") is not None
                else None
            ),
            kv_cache_bits=metal_cfg.get("kv_cache_bits"),
            kv_cache_group_size=int(metal_cfg.get("kv_cache_group_size", 64)),
            turn_timeout_seconds=float(
                mt_cfg.get("turn_timeout_seconds", mt_cfg.get("tool_timeout_sec", 60.0))
            ),
            episode_timeout_seconds=float(
                mt_cfg.get("episode_timeout_seconds", mt_cfg.get("agent_timeout_sec", 600.0))
            ),
            env_obs_max_chars=int(
                mt_cfg.get("env_obs_max_chars", mt_cfg.get("max_obs_chars", 8192))
            ),
            stop_strings=_to_tuple(roll_cfg.get("stop_strings", roll_cfg.get("stop"))),
            mask_truncated=bool(
                metal_cfg.get("mask_truncated", algo_cfg.get("mask_truncated", False))
            ),
            overlong_penalty=overlong_penalty,
        )

        optimizer = OptimizerConfig(
            muon_lr=muon_lr,
            adamw_lr=adamw_lr,
            weight_decay=float(optim_cfg.get("weight_decay", 0.0)),
            muon_momentum=float(metal_cfg.get("muon_momentum", 0.95)),
            muon_ns_steps=int(metal_cfg.get("muon_ns_steps", 5)),
            grad_clip_norm=(
                float(actor_cfg["grad_clip"])
                if actor_cfg.get("grad_clip") is not None
                else 1.0
            ),
            master_dtype=metal_cfg.get("master_dtype", "fp16"),
            state_bits=int(metal_cfg.get("state_bits", 8)),  # type: ignore[arg-type]
            stochastic_rounding=bool(metal_cfg.get("stochastic_rounding", True)),
            freeze_patterns=_to_tuple(metal_cfg.get("freeze_patterns", ("ngram", "ple"))),
        )

        dist_raw = metal_cfg.get("distributed")
        dist_obj = (
            DistributedConfig.from_dict(dist_raw)
            if isinstance(dist_raw, dict)
            else DistributedConfig()
        )

        max_train_seq = metal_cfg.get("max_train_seq_len", max_total)
        cfg = cls(
            model_path=str(model_cfg.get("path", "")),
            loss_type=loss_type,
            loss_reduction=loss_reduction,
            kl_beta=kl_beta,
            clip_low=clip_low,
            clip_high=clip_high,
            tis_max_ratio=metal_cfg.get("tis_max_ratio", 2.0),
            mis_ratio_min=metal_cfg.get("mis_ratio_min"),
            mis_ratio_max=metal_cfg.get("mis_ratio_max"),
            mis_seq_ratio_max=metal_cfg.get("mis_seq_ratio_max"),
            prompts_per_step=int(data_cfg.get("train_batch_size", 16)),
            micro_batch_size=int(
                actor_cfg.get(
                    "ppo_micro_batch_size_per_gpu",
                    actor_cfg.get("ppo_micro_batch_size", 1),
                )
            ),
            logprob_chunk_size=int(metal_cfg.get("logprob_chunk_size", 512)),
            gradient_checkpointing=bool(model_cfg.get("enable_gradient_checkpointing", True)),
            max_train_seq_len=int(max_train_seq) if max_train_seq is not None else None,
            dynamic_sampling=bool(filter_groups.get("enable", False)),
            max_dynamic_resample_rounds=int(
                filter_groups.get(
                    "max_num_gen_batches",
                    metal_cfg.get("max_dynamic_resample_rounds", 2),
                )
            ),
            num_steps=int(trainer_cfg.get("total_training_steps", 100)),
            verifier_workers=int(metal_cfg.get("verifier_workers", 8)),
            checkpoint_dir=trainer_cfg.get("default_local_dir"),
            checkpoint_every=int(trainer_cfg.get("save_freq", 0)),
            log_jsonl=trainer_cfg.get("log_jsonl"),
            rollout=rollout,
            env=env_obj,
            optimizer=optimizer,
            distributed=dist_obj,
        )
        if validate:
            cfg.validate()
        return cfg

    @classmethod
    def from_trl(cls, data: dict[str, Any], *, validate: bool = True) -> TrainConfig:
        """Parse a Hugging Face TRL `GRPOConfig` dict/YAML/JSON into `TrainConfig`."""
        metal_cfg = data.get("metalrl") or {}
        env_raw = data.get("env") or {}
        max_prompt = data.get("max_prompt_length")
        max_comp = int(data.get("max_completion_length", 512))
        max_total = (
            int(metal_cfg["max_total_tokens"])
            if metal_cfg.get("max_total_tokens") is not None
            else (int(max_prompt) + max_comp if max_prompt is not None else None)
        )
        eps_low = float(data.get("epsilon", 0.2))
        eps_high = float(data.get("epsilon_high", eps_low))
        lr = float(data.get("learning_rate", 2e-6))

        env_obj = (
            EnvConfig.from_dict(env_raw)
            if isinstance(env_raw, dict) and env_raw
            else EnvConfig()
        )
        rollout = RolloutConfig(
            group_size=int(data.get("num_generations", 8)),
            max_new_tokens=max_comp,
            temperature=float(data.get("temperature", 1.0)),
            top_p=float(data.get("top_p", 1.0)),
            max_total_tokens=max_total,
            max_turns=int(data.get("max_turns", metal_cfg.get("max_turns", 1))),
            max_batch_size=(
                int(metal_cfg["max_batch_size"])
                if metal_cfg.get("max_batch_size") is not None
                else None
            ),
            max_concurrent_envs=int(metal_cfg.get("max_concurrent_envs", 4)),
            prefill_chunk_size=(
                int(metal_cfg["prefill_chunk_size"])
                if metal_cfg.get("prefill_chunk_size") is not None
                else None
            ),
            stop_strings=_to_tuple(data.get("stop_strings")),
            mask_truncated=bool(
                data.get("mask_truncated_completions", metal_cfg.get("mask_truncated", False))
            ),
            overlong_penalty=float(metal_cfg.get("overlong_penalty", 0.0)),
        )
        optimizer = OptimizerConfig(
            muon_lr=float(metal_cfg.get("muon_lr", lr * 5.0)),
            adamw_lr=float(metal_cfg.get("adamw_lr", lr)),
            weight_decay=float(data.get("weight_decay", 0.0)),
            grad_clip_norm=(
                float(data["max_grad_norm"]) if data.get("max_grad_norm") is not None else 1.0
            ),
            state_bits=int(metal_cfg.get("state_bits", 8)),  # type: ignore[arg-type]
            stochastic_rounding=bool(metal_cfg.get("stochastic_rounding", True)),
            freeze_patterns=_to_tuple(metal_cfg.get("freeze_patterns", ("ngram", "ple"))),
        )
        loss_t = _norm_loss_type(data.get("loss_type", "dapo"))
        loss_red: Literal["sequence", "token"] = "sequence" if loss_t == "grpo" else "token"
        max_train_seq = metal_cfg.get("max_train_seq_len", max_total)

        cfg = cls(
            model_path=str(data.get("model_name_or_path", data.get("model_path", ""))),
            loss_type=loss_t,
            loss_reduction=loss_red,
            kl_beta=float(data.get("beta", 0.0)),
            clip_low=eps_low,
            clip_high=eps_high,
            tis_max_ratio=metal_cfg.get("tis_max_ratio", 2.0),
            mis_ratio_min=metal_cfg.get("mis_ratio_min"),
            mis_ratio_max=metal_cfg.get("mis_ratio_max"),
            mis_seq_ratio_max=metal_cfg.get("mis_seq_ratio_max"),
            prompts_per_step=int(data.get("per_device_train_batch_size", 16)),
            logprob_chunk_size=int(metal_cfg.get("logprob_chunk_size", 512)),
            gradient_checkpointing=bool(data.get("gradient_checkpointing", True)),
            max_train_seq_len=int(max_train_seq) if max_train_seq is not None else None,
            num_steps=int(data.get("max_steps", 100)),
            verifier_workers=int(metal_cfg.get("verifier_workers", 8)),
            checkpoint_dir=data.get("output_dir"),
            checkpoint_every=int(data.get("save_steps", 0)),
            log_jsonl=metal_cfg.get("log_jsonl"),
            rollout=rollout,
            env=env_obj,
            optimizer=optimizer,
        )
        if validate:
            cfg.validate()
        return cfg

    def to_verl_dict(self) -> dict[str, Any]:
        """Export this config as a veRL-compatible nested dictionary."""
        prompt_len = (
            max(1, self.rollout.max_total_tokens - self.rollout.max_new_tokens)
            if self.rollout.max_total_tokens is not None
            else None
        )
        return {
            "data": {
                "train_batch_size": self.prompts_per_step,
                **({"max_prompt_length": prompt_len} if prompt_len is not None else {}),
                "max_response_length": self.rollout.max_new_tokens,
            },
            "actor_rollout_ref": {
                "model": {
                    "path": self.model_path,
                    "enable_gradient_checkpointing": self.gradient_checkpointing,
                },
                "rollout": {
                    "n": self.rollout.group_size,
                    "response_length": self.rollout.max_new_tokens,
                    "temperature": self.rollout.temperature,
                    "top_p": self.rollout.top_p,
                    "dtype": self.rollout.rollout_precision,
                    "stop_strings": list(self.rollout.stop_strings),
                    "multi_turn": {
                        "enable": self.rollout.max_turns > 1,
                        "max_assistant_turns": self.rollout.max_turns,
                        "max_concurrent_envs": self.rollout.max_concurrent_envs,
                        "turn_timeout_seconds": self.rollout.turn_timeout_seconds,
                        "episode_timeout_seconds": self.rollout.episode_timeout_seconds,
                        "env_obs_max_chars": self.rollout.env_obs_max_chars,
                    },
                },
                "actor": {
                    "clip_ratio_low": self.clip_low,
                    "clip_ratio_high": self.clip_high,
                    "loss_agg_mode": "token-mean"
                    if self.loss_reduction == "token"
                    else "seq-mean-token-mean",
                    "ppo_micro_batch_size_per_gpu": self.micro_batch_size,
                    "use_kl_loss": self.kl_beta > 0.0,
                    "kl_loss_coef": self.kl_beta,
                    "grad_clip": self.optimizer.grad_clip_norm,
                    "optim": {
                        "lr": self.optimizer.adamw_lr,
                        "weight_decay": self.optimizer.weight_decay,
                    },
                },
            },
            "algorithm": {
                "adv_estimator": self.loss_type,
                "mask_truncated": self.rollout.mask_truncated,
                "filter_groups": {
                    "enable": self.dynamic_sampling,
                    "max_num_gen_batches": self.max_dynamic_resample_rounds,
                },
            },
            "trainer": {
                "total_training_steps": self.num_steps,
                "save_freq": self.checkpoint_every,
                "default_local_dir": self.checkpoint_dir,
                "log_jsonl": self.log_jsonl,
            },
            "env": {
                "env_type": self.env.env_type,
                "runtime": self.env.runtime,
                "tasks_dir": self.env.tasks_dir,
                "task_ids": list(self.env.task_ids),
                "max_concurrent_sandboxes": self.env.max_concurrent_sandboxes,
                "command_timeout_seconds": self.env.command_timeout_seconds,
                "setup_timeout_seconds": self.env.setup_timeout_seconds,
                "verify_timeout_seconds": self.env.verify_timeout_seconds,
                "workdir": self.env.workdir,
                "cleanup": self.env.cleanup,
                "prewarm_containers": self.env.prewarm_containers,
                "persistent_shell": self.env.persistent_shell,
                "extra": dict(self.env.extra),
            },
            "metalrl": {
                "muon_lr": self.optimizer.muon_lr,
                "adamw_lr": self.optimizer.adamw_lr,
                "state_bits": self.optimizer.state_bits,
                "master_dtype": self.optimizer.master_dtype,
                "stochastic_rounding": self.optimizer.stochastic_rounding,
                "freeze_patterns": list(self.optimizer.freeze_patterns),
                "logprob_chunk_size": self.logprob_chunk_size,
                "max_batch_size": self.rollout.max_batch_size,
                "prefill_chunk_size": self.rollout.prefill_chunk_size,
                "max_total_tokens": self.rollout.max_total_tokens,
                "max_train_seq_len": self.max_train_seq_len,
                "tis_max_ratio": self.tis_max_ratio,
                "mis_ratio_min": self.mis_ratio_min,
                "mis_ratio_max": self.mis_ratio_max,
                "mis_seq_ratio_max": self.mis_seq_ratio_max,
                "verifier_workers": self.verifier_workers,
                "overlong_penalty": self.rollout.overlong_penalty,
            },
        }

    def to_trl_dict(self) -> dict[str, Any]:
        """Export this config as a TRL `GRPOConfig`-compatible dictionary."""
        return {
            "model_name_or_path": self.model_path,
            "num_generations": self.rollout.group_size,
            "max_completion_length": self.rollout.max_new_tokens,
            "loss_type": self.loss_type,
            "beta": self.kl_beta,
            "epsilon": self.clip_low,
            "epsilon_high": self.clip_high,
            "temperature": self.rollout.temperature,
            "top_p": self.rollout.top_p,
            "learning_rate": self.optimizer.adamw_lr,
            "weight_decay": self.optimizer.weight_decay,
            "max_grad_norm": self.optimizer.grad_clip_norm,
            "per_device_train_batch_size": self.prompts_per_step,
            "max_steps": self.num_steps,
            "gradient_checkpointing": self.gradient_checkpointing,
            "mask_truncated_completions": self.rollout.mask_truncated,
            "output_dir": self.checkpoint_dir,
            "save_steps": self.checkpoint_every,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, validate: bool = True) -> TrainConfig:
        """Construct a validated `TrainConfig` from MetalRL, veRL, or TRL dict schemas."""
        if _is_verl_dict(data):
            return cls.from_verl(data, validate=validate)
        if _is_trl_dict(data):
            return cls.from_trl(data, validate=validate)

        valid = {f.name for f in fields(cls)}
        _validate_keys("TrainConfig", data, valid)
        kwargs = dict(data)
        if "rollout" in kwargs and isinstance(kwargs["rollout"], dict):
            kwargs["rollout"] = RolloutConfig.from_dict(kwargs["rollout"])
        if "env" in kwargs and isinstance(kwargs["env"], dict):
            kwargs["env"] = EnvConfig.from_dict(kwargs["env"])
        if "optimizer" in kwargs and isinstance(kwargs["optimizer"], dict):
            kwargs["optimizer"] = OptimizerConfig.from_dict(kwargs["optimizer"])
        if "distributed" in kwargs and isinstance(kwargs["distributed"], dict):
            kwargs["distributed"] = DistributedConfig.from_dict(kwargs["distributed"])
        cfg = cls(**kwargs)
        if validate:
            cfg.validate()
        return cfg

    @classmethod
    def from_file(cls, path: str | Path, *, validate: bool = True) -> TrainConfig:
        """Load a `TrainConfig` from a `.toml`, `.json`, or `.yaml`/`.yml` file."""
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        suffix = p.suffix.lower()
        if suffix == ".toml":
            data = tomllib.loads(text)
        elif suffix == ".json":
            data = json.loads(text)
        elif suffix in (".yaml", ".yml"):
            try:
                import yaml
            except ImportError as exc:
                raise ImportError(
                    "PyYAML is required to load YAML configs; install pyyaml or use .toml/.json"
                ) from exc
            data = yaml.safe_load(text) or {}
        else:
            raise ValueError(f"Unsupported config file extension {suffix!r} for {p}")
        if not isinstance(data, dict):
            raise ValueError(f"Config file {p} must deserialize to a mapping")
        return cls.from_dict(data, validate=validate)

    def to_file(self, path: str | Path) -> Path:
        """Write this `TrainConfig` to a `.toml`, `.json`, or `.yaml`/`.yml` file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = self.to_dict()
        suffix = p.suffix.lower()
        if suffix == ".json":
            p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        elif suffix == ".toml":
            p.write_text(_dump_toml(data), encoding="utf-8")
        elif suffix in (".yaml", ".yml"):
            try:
                import yaml
            except ImportError as exc:
                raise ImportError(
                    "PyYAML is required to save YAML configs; install pyyaml or use .toml/.json"
                ) from exc
            p.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        else:
            raise ValueError(f"Unsupported config file extension {suffix!r} for {p}")
        return p
