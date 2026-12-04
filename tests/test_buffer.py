import math

from metalrl.buffer import InMemoryTrajectoryBuffer, compute_group_advantages
from metalrl.types import RolloutBatch, Trajectory


def _make_traj(prompt_id: str, reward: float) -> Trajectory:
    return Trajectory(
        prompt_id=prompt_id,
        prompt_tokens=[1, 2],
        completion_tokens=[3, 4],
        completion_text="ok",
        old_logprobs=[-0.5, -0.5],
        reward=reward,
    )


def test_group_advantage_grpo_and_dr_grpo() -> None:
    trajs = [
        _make_traj("p1", 0.0),
        _make_traj("p1", 1.0),
        _make_traj("p2", 2.0),
        _make_traj("p2", 2.0),
    ]
    compute_group_advantages(trajs, normalize_std=True, eps=0.0)
    assert math.isclose(trajs[0].advantage, -1.0, rel_tol=1e-6)
    assert math.isclose(trajs[1].advantage, 1.0, rel_tol=1e-6)

    compute_group_advantages(trajs, normalize_std=False)
    assert math.isclose(trajs[0].advantage, -0.5, rel_tol=1e-6)
    assert math.isclose(trajs[1].advantage, 0.5, rel_tol=1e-6)
    assert math.isclose(trajs[2].advantage, 0.0, abs_tol=1e-9)


def test_in_memory_buffer_fifo() -> None:
    buf = InMemoryTrajectoryBuffer()
    b1 = RolloutBatch(step=1, trajectories=[_make_traj("p1", 1.0)])
    b2 = RolloutBatch(step=2, trajectories=[_make_traj("p2", 0.0)])
    buf.put(b1)
    buf.put(b2)
    assert len(buf) == 2
    assert buf.get().step == 1
    assert buf.get().step == 2
    assert len(buf) == 0
