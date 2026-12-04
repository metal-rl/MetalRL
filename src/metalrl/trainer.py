"""Main RLVR training orchestrator decoupling Rollout, Verifier, Buffer, and Learner."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence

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
    ) -> None:
        self.config = config
        self.rollout_engine = rollout_engine
        self.verifier_pool = VerifierPool(verifier, max_workers=config.verifier_workers)
        self.learner = learner
        self.buffer = buffer if buffer is not None else InMemoryTrajectoryBuffer()
        self.dist = dist if dist is not None else init_distributed(config.distributed.backend)

    def run_step(self, step: int, prompts: Sequence[PromptItem]) -> TrainMetrics:
        """Execute one full RLVR step: rollout -> verify -> advantage -> learner update."""
        t0 = time.perf_counter()
        trajectories = self.rollout_engine.generate(prompts, self.config.rollout)
        self.rollout_engine.release_cache()
        t1 = time.perf_counter()

        prompts_by_id = {p.prompt_id: p for p in prompts}
        rewards = self.verifier_pool.score_batch(prompts_by_id, trajectories)
        normalize_std = self.config.loss_type != "dr_grpo"
        compute_group_advantages(trajectories, normalize_std=normalize_std)
        t2 = time.perf_counter()

        self.buffer.put(RolloutBatch(step=step, trajectories=trajectories))
        batch = self.buffer.get()
        loss = self.learner.update(batch, self.config, self.dist)
        self.rollout_engine.sync_weights(self.learner.get_weights())
        t3 = time.perf_counter()

        mean_reward = sum(rewards) / len(rewards) if rewards else 0.0
        mean_tokens = (
            batch.total_completion_tokens / batch.num_trajectories
            if batch.num_trajectories > 0
            else 0.0
        )
        return TrainMetrics(
            step=step,
            loss=float(loss),
            mean_reward=mean_reward,
            mean_completion_tokens=mean_tokens,
            rollout_seconds=t1 - t0,
            verify_seconds=t2 - t1,
            update_seconds=t3 - t2,
        )

    def train(
        self,
        prompt_provider: Callable[[int], Sequence[PromptItem]],
        on_step: Callable[[TrainMetrics], None] | None = None,
    ) -> list[TrainMetrics]:
        """Run `config.num_steps` iterations of RLVR."""
        history: list[TrainMetrics] = []
        for step in range(1, self.config.num_steps + 1):
            prompts = prompt_provider(step)
            metrics = self.run_step(step, prompts)
            history.append(metrics)
            if on_step is not None:
                on_step(metrics)
        return history
