from metalrl.types import PromptItem, Trajectory
from metalrl.verifier import (
    CountdownVerifier,
    MathVerifier,
    extract_boxed,
    extract_countdown_expr,
    generate_countdown_problems,
    math_answers_equal,
    safe_eval_arithmetic,
)


def _traj(text: str, pid: str = "p0") -> Trajectory:
    return Trajectory(
        prompt_id=pid,
        prompt_tokens=[1],
        completion_tokens=[2],
        completion_text=text,
        old_logprobs=[-0.5],
    )


def test_countdown_verifier_and_generator() -> None:
    problems = generate_countdown_problems(16, num_operands=4, seed=123)
    assert len(problems) == 16

    verifier = CountdownVerifier(format_reward=0.1)
    for prob in problems:
        prompt = PromptItem(
            prompt_id=prob.problem_id,
            prompt_text=prob.format_prompt(),
            prompt_tokens=[1],
            ground_truth=prob,
        )
        # Reference expression must score 1.0
        r_ref = verifier.score(prompt, _traj(f"Thinking... <answer>{prob.reference_expr}</answer>"))
        assert r_ref == 1.0

    p0 = PromptItem(
        prompt_id="c0",
        prompt_text="",
        prompt_tokens=[1],
        ground_truth={"numbers": [2, 3, 4, 5], "target": 26},
    )
    assert verifier.score(p0, _traj("<answer>(5 + 2) × 4 - 2</answer>")) == 0.05  # wrong multiset
    assert verifier.score(p0, _traj("<answer>(5 * 4) + (3 * 2) = 26</answer>")) == 1.0
    assert (
        verifier.score(
            p0,
            _traj("Put it inside <answer>. Okay here: <answer>(5 * 4) + (3 * 2)</answer>"),
        )
        == 1.0
    )
    assert verifier.score(p0, _traj("<answer>5 + 4 + 3 + 2</answer>")) == 0.1
    assert verifier.score(p0, _traj("<answer>2 / (3 - 3) + 4 + 5</answer>")) == 0.0
    assert verifier.score(p0, _traj("no tags here")) == 0.0
    assert extract_countdown_expr("<answer>1 + 2 = 3</answer>") == "1 + 2"
    assert safe_eval_arithmetic("import os") is None


def test_math_verifier() -> None:
    assert extract_boxed(r"Hence the answer is \boxed{\frac{3}{4}}.") == r"\frac{3}{4}"
    assert math_answers_equal(r"\frac{3}{4}", "0.75")
    assert math_answers_equal("1,275", "1275")
    assert math_answers_equal("25%", "0.25")
    assert not math_answers_equal("12", "13")

    v = MathVerifier(format_reward=0.05)
    p = PromptItem(prompt_id="m0", prompt_text="", prompt_tokens=[1], ground_truth="33.3")
    assert v.score(p, _traj(r"Total is \boxed{\$33.30}")) == 1.0
    assert v.score(p, _traj("#### 33.3")) == 1.0
    assert v.score(p, _traj("<answer>30</answer>")) == 0.05
    assert v.score(p, _traj("I don't know")) == 0.0
