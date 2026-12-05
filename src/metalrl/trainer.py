"""Main RLVR training orchestrator decoupling Rollout, Verifier, Buffer, and Learner."""

from __future__ import annotations

import json
import statistics
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mlx.core as mx

from metalrl.buffer import InMemoryTrajectoryBuffer, TrajectoryBuffer, compute_group_advantages
from metalrl.config import TrainConfig
from metalrl.distributed import DistContext, init_distributed
from metalrl.rollout import RolloutEngine
from metalrl.types import PromptItem, RolloutBatch, TrainMetrics
from metalrl.verifier import Verifier, VerifierPool


class Learner(ABC):
    """Consumes scored rollout batches and updates model parameters."""

    @abstractmethod
    def update(self, batch: RolloutBatch, config: TrainConfig, dist: DistContext) -> float:
        """Run forward/backward + optimizer step and return scalar loss."""

    def update_with_metrics(
        self,
        batch: RolloutBatch,
        config: TrainConfig,
        dist: DistContext,
    ) -> tuple[float, dict[str, float]]:
        """Run update and optionally return extra scalar diagnostics."""
        return float(self.update(batch, config, dist)), {}

    def get_weights(self) -> object:
        """Expose current weights for colocated or distributed rollout sync."""
        return None


class RLVRTrainer:
    """Orchestrates the RLVR loop across colocated single-Mac and distributed topologies."""

    def __init__(
        self,
        config: TrainConfig,
        rollout_engine: RolloutEngine,
        verifier: Verifier,
        learner: Learner,
        *,
        buffer: TrajectoryBuffer | None = None,
        dist: DistContext | None = None,
        on_checkpoint: Callable[[int, TrainMetrics], None] | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self.rollout_engine = rollout_engine
        self.verifier_pool = VerifierPool(verifier, max_workers=config.verifier_workers)
        self.learner = learner
        self.buffer = buffer if buffer is not None else InMemoryTrajectoryBuffer()
        self.dist = dist if dist is not None else init_distributed(config.distributed.backend)
        self.on_checkpoint = on_checkpoint

    def _append_jsonl(self, metrics: TrainMetrics) -> None:
        if not self.config.log_jsonl or not self.dist.is_master:
            return
        log_path = Path(self.config.log_jsonl)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        record = asdict(metrics)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _rollout_and_score(
        self,
        prompts: Sequence[PromptItem],
    ) -> tuple[list[Any], list[float], float, float]:
        t0 = time.perf_counter()
        trajectories = self.rollout_engine.generate(prompts, self.config.rollout)
        self.rollout_engine.release_cache()
        t1 = time.perf_counter()

        prompts_by_id = {p.prompt_id: p for p in prompts}
        rewards = self.verifier_pool.score_batch(prompts_by_id, trajectories)
        if self.config.rollout.overlong_penalty != 0.0:
            penalty = abs(self.config.rollout.overlong_penalty)
            for i, traj in enumerate(trajectories):
                if traj.truncated and traj.env_reward is None:
                    traj.reward = float(traj.reward) - penalty
                    rewards[i] = traj.reward
        t2 = time.perf_counter()
        return trajectories, rewards, t1 - t0, t2 - t1

    @staticmethod
    def _split_active_groups(trajectories: Sequence[Any]) -> tuple[list[Any], int, int]:
        """Partition trajectories into informative (non-zero reward variance) prompt groups."""
        by_prompt: dict[str, list[Any]] = {}
        for traj in trajectories:
            by_prompt.setdefault(traj.prompt_id, []).append(traj)

        kept: list[Any] = []
        active_groups = 0
        for group in by_prompt.values():
            r_min = min(t.reward for t in group)
            r_max = max(t.reward for t in group)
            if (r_max - r_min) > 1e-8:
                kept.extend(group)
                active_groups += 1
        return kept, active_groups, len(by_prompt)

    def run_step(
        self,
        step: int,
        prompts: Sequence[PromptItem],
        *,
        extra_prompt_provider: Callable[[int], Sequence[PromptItem]] | None = None,
    ) -> TrainMetrics:
        """Execute one full RLVR step: rollout -> verify -> (dynamic sample) -> learner update."""
        trajectories, rewards, rollout_sec, verify_sec = self._rollout_and_score(prompts)

        kept_trajs, active_groups, total_groups = self._split_active_groups(trajectories)
        resample_rounds = 0
        filtered_zero_var_groups = total_groups - active_groups

        if self.config.dynamic_sampling:
            target_groups = max(1, len(prompts))
            seen_ids = {p.prompt_id for p in prompts}
            while (
                active_groups < target_groups
                and resample_rounds < self.config.max_dynamic_resample_rounds
                and extra_prompt_provider is not None
            ):
                resample_rounds += 1
                extra_prompts = [
                    p for p in extra_prompt_provider(resample_rounds) if p.prompt_id not in seen_ids
                ]
                if not extra_prompts:
                    extra_prompts = list(extra_prompt_provider(resample_rounds))
                if not extra_prompts:
                    break
                seen_ids.update(p.prompt_id for p in extra_prompts)
                ex_trajs, ex_rewards, ex_r_sec, ex_v_sec = self._rollout_and_score(extra_prompts)
                rollout_sec += ex_r_sec
                verify_sec += ex_v_sec
                rewards.extend(ex_rewards)
                ex_kept, ex_active, ex_total = self._split_active_groups(ex_trajs)
                kept_trajs.extend(ex_kept)
                active_groups += ex_active
                total_groups += ex_total
                filtered_zero_var_groups += ex_total - ex_active

            trajectories = kept_trajs

        t_adv = time.perf_counter()
        normalize_std = self.config.loss_type != "dr_grpo"
        compute_group_advantages(trajectories, normalize_std=normalize_std)
        verify_sec += time.perf_counter() - t_adv

        zero_adv = sum(1 for t in trajectories if abs(t.advantage) < 1e-8)
        zero_adv_frac = zero_adv / len(trajectories) if trajectories else 1.0
        active_group_frac = active_groups / max(1, total_groups)

        t_upd0 = time.perf_counter()
        self.buffer.put(RolloutBatch(step=step, trajectories=trajectories))
        batch = self.buffer.get()
        loss, extra = self.learner.update_with_metrics(batch, self.config, self.dist)
        self.rollout_engine.sync_weights(self.learner.get_weights())
        update_sec = time.perf_counter() - t_upd0

        mean_reward = sum(rewards) / len(rewards) if rewards else 0.0
        mean_tokens = (
            batch.total_completion_tokens / batch.num_trajectories
            if batch.num_trajectories > 0
            else 0.0
        )
        mean_trainable_tokens = (
            batch.total_trainable_tokens / batch.num_trajectories
            if batch.num_trajectories > 0
            else 0.0
        )
        merged_extra = dict(extra)
        merged_extra.setdefault("zero_adv_frac", zero_adv_frac)
        merged_extra.setdefault("active_group_frac", active_group_frac)
        merged_extra.setdefault("filtered_zero_var_groups", float(filtered_zero_var_groups))
        merged_extra.setdefault("dynamic_resample_rounds", float(resample_rounds))
        merged_extra.setdefault("mean_turns", batch.mean_turns)
        merged_extra.setdefault("truncated_frac", batch.truncated_frac)
        merged_extra.setdefault("mean_trainable_tokens", mean_trainable_tokens)

        traj_totals = [
            float(t.timing["total_seconds"])
            for t in trajectories
            if "total_seconds" in t.timing
        ]
        if traj_totals:
            p50 = float(statistics.median(traj_totals))
            max_t = float(max(traj_totals))
            merged_extra.setdefault("p50_traj_seconds", p50)
            merged_extra.setdefault("max_traj_seconds", max_t)
            merged_extra.setdefault("straggler_ratio", max_t / max(p50, 1e-6))
            merged_extra.setdefault(
                "gen_seconds_sum",
                sum(float(t.timing.get("gen_seconds", 0.0)) for t in trajectories),
            )
            merged_extra.setdefault(
                "env_seconds_sum",
                sum(float(t.timing.get("env_seconds", 0.0)) for t in trajectories),
            )
            merged_extra.setdefault(
                "env_verify_seconds_sum",
                sum(float(t.timing.get("verify_seconds", 0.0)) for t in trajectories),
            )

        merged_extra.setdefault("peak_mem_gb", mx.get_peak_memory() / 1e9)
        merged_extra.setdefault("active_mem_gb", mx.get_active_memory() / 1e9)

        metrics = TrainMetrics(
            step=step,
            loss=float(loss),
            mean_reward=mean_reward,
            mean_completion_tokens=mean_tokens,
            rollout_seconds=rollout_sec,
            verify_seconds=verify_sec,
            update_seconds=update_sec,
            extra=merged_extra,
        )
        self._append_jsonl(metrics)
        return metrics

    def train(
        self,
        prompt_provider: Callable[[int], Sequence[PromptItem]],
        on_step: Callable[[TrainMetrics], None] | None = None,
        *,
        start_step: int = 1,
    ) -> list[TrainMetrics]:
        """Run RLVR from `start_step` through `config.num_steps` (inclusive)."""
        history: list[TrainMetrics] = []
        for step in range(start_step, self.config.num_steps + 1):
            prompts = prompt_provider(step)
            extra_provider = (
                (lambda rnd, _s=step: prompt_provider(_s + rnd))
                if self.config.dynamic_sampling
                else None
            )
            metrics = self.run_step(step, prompts, extra_prompt_provider=extra_provider)
            history.append(metrics)
            if on_step is not None:
                on_step(metrics)
            if (
                self.on_checkpoint is not None
                and self.config.checkpoint_every > 0
                and step % self.config.checkpoint_every == 0
                and self.dist.is_master
            ):
                self.on_checkpoint(step, metrics)
        return history
