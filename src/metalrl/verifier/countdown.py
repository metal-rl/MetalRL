"""Countdown arithmetic puzzle verifier and solvable dataset generator for RLVR."""

from __future__ import annotations

import ast
import operator
import random
import re
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from metalrl.types import PromptItem, Trajectory
from metalrl.verifier.base import Verifier

_ANSWER_TAG_RE = re.compile(r"<answer>((?:(?!</?answer>).)*)</answer>", re.DOTALL | re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_NUMBER_RE = re.compile(r"\d+")

_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


@dataclass(slots=True)
class CountdownProblem:
    """Single solvable Countdown puzzle."""

    problem_id: str
    numbers: tuple[int, ...]
    target: int
    reference_expr: str

    def format_prompt(self) -> str:
        nums_str = ", ".join(str(n) for n in self.numbers)
        return (
            f"Using the numbers [{nums_str}], create an arithmetic equation that equals "
            f"{self.target}. Use each given number exactly once with only +, -, *, /, "
            "and parentheses. Put your final expression inside <answer>...</answer> tags, "
            "e.g. <answer>(8 + 2) * 3</answer>."
        )


def extract_countdown_expr(text: str) -> str | None:
    """Extract the final candidate expression from `<answer>...</answer>` or `\\boxed{...}`."""
    matches = _ANSWER_TAG_RE.findall(text)
    if matches:
        expr = matches[-1].strip()
    else:
        boxed = _BOXED_RE.findall(text)
        if not boxed:
            return None
        expr = boxed[-1].strip()

    # Strip optional "= target" suffix (e.g. "(8 + 2) * 3 = 30").
    if "=" in expr:
        expr = expr.split("=", 1)[0].strip()
    # Normalize unicode math symbols.
    expr = expr.replace("×", "*").replace("÷", "/").replace("−", "-").replace("–", "-")
    return expr or None


def safe_eval_arithmetic(expr: str) -> Fraction | None:
    """Safely evaluate a basic integer arithmetic expression using AST and exact Rationals."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None

    def _eval(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(
            node.value, bool
        ):
            return Fraction(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            val = _eval(node.operand)
            return val if isinstance(node.op, ast.UAdd) else -val
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Div) and right == 0:
                raise ZeroDivisionError("division by zero")
            return _BIN_OPS[type(node.op)](left, right)
        raise ValueError(f"Unsupported AST node: {type(node).__name__}")

    try:
        return _eval(tree)
    except (ValueError, ZeroDivisionError, OverflowError, RecursionError):
        return None


def _extract_ast_ints(expr: str) -> list[int] | None:
    """Return integer literals appearing in `expr` (preserving duplicates)."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None
    nums: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, int) and not isinstance(node.value, bool):
                nums.append(node.value)
            else:
                return None
    return nums


class CountdownVerifier(Verifier):
    """Deterministic verifier for the Countdown arithmetic game.

    Expected `prompt.ground_truth` format:
        `{"numbers": [a, b, c, d], "target": T}` or a `CountdownProblem`.
    """

    def __init__(
        self,
        *,
        format_reward: float = 0.1,
        require_all_numbers: bool = True,
    ) -> None:
        self.format_reward = format_reward
        self.require_all_numbers = require_all_numbers

    def score(self, prompt: PromptItem, trajectory: Trajectory) -> float:
        gt = prompt.ground_truth
        if isinstance(gt, CountdownProblem):
            expected_nums = list(gt.numbers)
            target = gt.target
        elif isinstance(gt, dict):
            expected_nums = [int(n) for n in gt["numbers"]]
            target = int(gt["target"])
        else:
            raise TypeError(f"Unsupported Countdown ground_truth: {type(gt).__name__}")

        expr = extract_countdown_expr(trajectory.completion_text)
        if expr is None:
            trajectory.metadata["countdown_status"] = "no_answer_tag"
            return 0.0

        used_nums = _extract_ast_ints(expr)
        val = safe_eval_arithmetic(expr)
        if used_nums is None or val is None:
            trajectory.metadata["countdown_status"] = "invalid_expr"
            return 0.0

        used_counter = Counter(used_nums)
        expected_counter = Counter(expected_nums)
        if self.require_all_numbers:
            nums_ok = used_counter == expected_counter
        else:
            nums_ok = all(used_counter[k] <= expected_counter[k] for k in used_counter)

        if not nums_ok:
            trajectory.metadata["countdown_status"] = "wrong_numbers"
            return self.format_reward * 0.5

        if val == Fraction(target):
            trajectory.metadata["countdown_status"] = "exact"
            return 1.0

        trajectory.metadata["countdown_status"] = "wrong_value"
        return self.format_reward


def generate_countdown_problems(
    count: int,
    *,
    num_operands: int = 4,
    min_num: int = 1,
    max_num: int = 25,
    min_target: int = 10,
    max_target: int = 150,
    seed: int = 42,
) -> list[CountdownProblem]:
    """Generate `count` guaranteed-solvable Countdown puzzles."""
    rng = random.Random(seed)
    ops = ("+", "-", "*", "/")
    problems: list[CountdownProblem] = []
    seen: set[tuple[tuple[int, ...], int]] = set()

    attempts = 0
    max_attempts = max(count * 50, 2000)
    while len(problems) < count and attempts < max_attempts:
        attempts += 1
        nums = [rng.randint(min_num, max_num) for _ in range(num_operands)]
        items: list[tuple[Fraction, str]] = [(Fraction(n), str(n)) for n in nums]
        rng.shuffle(items)

        valid = True
        while len(items) > 1:
            a_val, a_str = items.pop()
            b_val, b_str = items.pop()
            op = rng.choice(ops)
            if op == "+":
                val, expr = a_val + b_val, f"({a_str} + {b_str})"
            elif op == "-":
                if a_val >= b_val:
                    val, expr = a_val - b_val, f"({a_str} - {b_str})"
                else:
                    val, expr = b_val - a_val, f"({b_str} - {a_str})"
            elif op == "*":
                val, expr = a_val * b_val, f"({a_str} * {b_str})"
            else:
                if b_val != 0 and (a_val / b_val).denominator == 1:
                    val, expr = a_val / b_val, f"({a_str} / {b_str})"
                elif a_val != 0 and (b_val / a_val).denominator == 1:
                    val, expr = b_val / a_val, f"({b_str} / {a_str})"
                else:
                    valid = False
                    break
            items.append((val, expr))

        if not valid:
            continue
        final_val, final_expr = items[0]
        if final_val.denominator != 1:
            continue
        target = int(final_val)
        if not (min_target <= target <= max_target):
            continue

        key = (tuple(sorted(nums)), target)
        if key in seen:
            continue
        seen.add(key)
        rng.shuffle(nums)
        problems.append(
            CountdownProblem(
                problem_id=f"countdown_{len(problems):04d}",
                numbers=tuple(nums),
                target=target,
                reference_expr=final_expr,
            )
        )

    return problems


def load_hf_countdown_problems(
    dataset_id: str = "Jiayi-Pan/Countdown-Tasks-3to4",
    *,
    split: str = "train",
    limit: int = 256,
    seed: int = 42,
) -> list[CountdownProblem]:
    """Load open-source Countdown tasks from Hugging Face (`Jiayi-Pan/Countdown-Tasks-3to4`)."""
    from datasets import load_dataset

    ds = load_dataset(dataset_id, split=split)
    if seed is not None:
        ds = ds.shuffle(seed=seed)
    n = min(limit, len(ds)) if limit > 0 else len(ds)
    problems: list[CountdownProblem] = []
    for idx in range(n):
        row = ds[idx]
        nums = tuple(int(x) for x in row["nums"])
        target = int(row["target"])
        problems.append(
            CountdownProblem(
                problem_id=f"hf_countdown_{idx:05d}",
                numbers=nums,
                target=target,
                reference_expr="",
            )
        )
    return problems
