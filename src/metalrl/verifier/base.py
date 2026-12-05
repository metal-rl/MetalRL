"""Deterministic reward verification running on CPU cores."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

from metalrl.types import PromptItem, Trajectory


class Verifier(ABC):
    """Computes a scalar verifiable reward for a single (prompt, completion) pair."""

    @abstractmethod
    def score(self, prompt: PromptItem, trajectory: Trajectory) -> float:
        """Return a scalar reward for the trajectory."""


class EnvRewardVerifier(Verifier):
    """Verifier that uses precomputed `trajectory.env_reward` from interactive environments."""

    def __init__(self, fallback: Verifier | None = None, default_reward: float = 0.0) -> None:
        self._fallback = fallback
        self._default_reward = float(default_reward)

    def score(self, prompt: PromptItem, trajectory: Trajectory) -> float:
        if trajectory.env_reward is not None:
            return float(trajectory.env_reward)
        if self._fallback is not None:
            return float(self._fallback.score(prompt, trajectory))
        return self._default_reward


class VerifierPool:
    """Evaluates trajectories concurrently while keeping the GPU free."""

    def __init__(self, verifier: Verifier, max_workers: int = 8) -> None:
        self._verifier = verifier
        self._max_workers = max(1, max_workers)

    def score_batch(
        self,
        prompts_by_id: dict[str, PromptItem],
        trajectories: Sequence[Trajectory],
    ) -> list[float]:
        """Score all trajectories and write rewards in-place."""
        if self._max_workers == 1 or len(trajectories) <= 1:
            rewards = [
                self._verifier.score(prompts_by_id[t.prompt_id], t) for t in trajectories
            ]
        else:
            def _eval(traj: Trajectory) -> float:
                return self._verifier.score(prompts_by_id[traj.prompt_id], traj)

            with ThreadPoolExecutor(max_workers=self._max_workers) as pool:
                rewards = list(pool.map(_eval, trajectories))

        for traj, reward in zip(trajectories, rewards, strict=True):
            traj.reward = float(reward)
        return rewards
