from collections.abc import Sequence

import mlx.core as mx

from metalrl.config import RolloutConfig, TrainConfig
from metalrl.distributed import DistContext
from metalrl.loss import rlvr_policy_loss
from metalrl.rollout import RolloutEngine
from metalrl.trainer import Learner, RLVRTrainer
from metalrl.types import PromptItem, RolloutBatch, Trajectory
from metalrl.verifier import Verifier


class DummyRollout(RolloutEngine):
    def __init__(self) -> None:
        self.synced = 0
        self.cache_released = 0

    def generate(self, prompts: Sequence[PromptItem], config: RolloutConfig) -> list[Trajectory]:
        out: list[Trajectory] = []
        for p in prompts:
            for i in range(config.group_size):
                ans = str(p.ground_truth) if i % 2 == 0 else "wrong"
                out.append(
                    Trajectory(
                        prompt_id=p.prompt_id,
                        prompt_tokens=p.prompt_tokens,
                        completion_tokens=[10 + i, 20 + i],
                        completion_text=ans,
                        old_logprobs=[-0.5, -0.5],
                    )
                )
        return out

    def sync_weights(self, weights: object) -> None:
        self.synced += 1

    def release_cache(self) -> None:
        self.cache_released += 1


class ExactMatchVerifier(Verifier):
    def score(self, prompt: PromptItem, trajectory: Trajectory) -> float:
        return 1.0 if trajectory.completion_text == str(prompt.ground_truth) else 0.0


class DummyLearner(Learner):
    def update(self, batch: RolloutBatch, config: TrainConfig, dist: DistContext) -> float:
        old_lp = mx.array([lp for t in batch.trajectories for lp in t.old_logprobs])
        new_lp = old_lp + 0.05
        adv = mx.array([t.advantage for t in batch.trajectories for _ in t.completion_tokens])
        mask = mx.ones_like(old_lp)
        loss = rlvr_policy_loss(
            new_lp,
            old_lp,
            adv,
            mask,
            clip_low=config.clip_low,
            clip_high=config.clip_high,
            tis_max_ratio=config.tis_max_ratio,
        )
        loss = dist.all_mean(loss)
        mx.eval(loss)
        return float(loss.item())


def test_trainer_end_to_end_smoke() -> None:
    cfg = TrainConfig(num_steps=2, verifier_workers=2, rollout=RolloutConfig(group_size=4))
    rollout = DummyRollout()
    trainer = RLVRTrainer(cfg, rollout, ExactMatchVerifier(), DummyLearner())

    prompts = [
        PromptItem(prompt_id="q1", prompt_text="1+1=?", prompt_tokens=[1, 2], ground_truth=2),
        PromptItem(prompt_id="q2", prompt_text="2+2=?", prompt_tokens=[3, 4], ground_truth=4),
    ]
    history = trainer.train(lambda _step: prompts)

    assert len(history) == 2
    assert rollout.cache_released == 2
    assert rollout.synced == 2
    assert history[0].mean_reward == 0.5
    assert history[0].mean_completion_tokens == 2.0
