"""Deterministic mathematical equivalence verifier (GSM8K / MATH / boxed answers)."""

from __future__ import annotations

import math
import re
from fractions import Fraction

from metalrl.types import PromptItem, Trajectory
from metalrl.verifier.base import Verifier

_ANSWER_TAG_RE = re.compile(r"<answer>((?:(?!</?answer>).)*)</answer>", re.DOTALL | re.IGNORECASE)
_GSM8K_RE = re.compile(r"####\s*([^\n]+)")
_FRAC_RE = re.compile(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}")


def extract_boxed(text: str) -> str | None:
    """Extract the last `\\boxed{...}` content, handling nested braces cleanly."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        return None
    return text[start : pos - 1].strip()


def extract_math_answer(text: str) -> str | None:
    """Extract final math answer from `\\boxed{...}`, `<answer>...</answer>`, or `#### ...`."""
    boxed = extract_boxed(text)
    if boxed is not None:
        return boxed
    tags = _ANSWER_TAG_RE.findall(text)
    if tags:
        return tags[-1].strip()
    gsm = _GSM8K_RE.findall(text)
    if gsm:
        return gsm[-1].strip()
    return None


def _normalize_latex_number(raw: str) -> str:
    s = raw.strip()
    s = s.replace("\\$", "").replace("\\%", "%")
    s = s.replace("$", "").replace(",", "").replace("\\,", "").replace("\\!", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\text{", "").replace("\\mathrm{", "")
    if s.endswith("."):
        s = s[:-1]
    # Convert \frac{a}{b} -> (a)/(b)
    while _FRAC_RE.search(s):
        s = _FRAC_RE.sub(r"(\1)/(\2)", s)
    s = re.sub(r"\s+", "", s)
    return s


def _parse_numeric(s: str) -> Fraction | float | None:
    norm = _normalize_latex_number(s)
    if not norm:
        return None
    is_percent = norm.endswith("%")
    if is_percent:
        norm = norm[:-1]
    if norm.startswith("(") and norm.endswith(")"):
        norm = norm[1:-1]

    # Exact simple fraction a/b
    frac_match = re.fullmatch(r"\(?([+-]?\d+)\)?/\(?([+-]?\d+)\)?", norm)
    if frac_match:
        num, den = int(frac_match.group(1)), int(frac_match.group(2))
        if den == 0:
            return None
        val = Fraction(num, den)
        return val / 100 if is_percent else val

    try:
        val_f = Fraction(norm)
        return val_f / 100 if is_percent else val_f
    except (ValueError, ZeroDivisionError):
        pass

    try:
        fl = float(norm)
        if math.isfinite(fl):
            return fl / 100.0 if is_percent else fl
    except ValueError:
        pass
    return None


def math_answers_equal(pred: str, target: str, *, tol: float = 1e-4) -> bool:
    """Check equivalence between predicted and target math answers."""
    p_norm = _normalize_latex_number(pred)
    t_norm = _normalize_latex_number(target)
    if p_norm == t_norm:
        return True

    p_num = _parse_numeric(pred)
    t_num = _parse_numeric(target)
    if p_num is not None and t_num is not None:
        if isinstance(p_num, Fraction) and isinstance(t_num, Fraction):
            return p_num == t_num
        return abs(float(p_num) - float(t_num)) <= tol * max(1.0, abs(float(t_num)))
    return False


class MathVerifier(Verifier):
    """Deterministic verifier for boxed/tagged math reasoning tasks (GSM8K / MATH)."""

    def __init__(self, *, format_reward: float = 0.05, tol: float = 1e-4) -> None:
        self.format_reward = format_reward
        self.tol = tol

    def score(self, prompt: PromptItem, trajectory: Trajectory) -> float:
        pred = extract_math_answer(trajectory.completion_text)
        if pred is None:
            trajectory.metadata["math_status"] = "no_answer"
            return 0.0

        target = str(prompt.ground_truth)
        if math_answers_equal(pred, target, tol=self.tol):
            trajectory.metadata["math_status"] = "exact"
            return 1.0

        trajectory.metadata["math_status"] = "wrong"
        return self.format_reward


def load_hf_math_problems(
    dataset_id: str = "openai/gsm8k",
    *,
    subset: str | None = "main",
    split: str = "train",
    limit: int = 256,
    seed: int = 42,
) -> list[tuple[str, str, str]]:
    """Load open-source math problems from Hugging Face (GSM8K or MATH-style datasets).

    Returns a list of `(problem_id, prompt_text, ground_truth_answer)` tuples.
    """
    from datasets import load_dataset

    ds = (
        load_dataset(dataset_id, subset, split=split)
        if subset
        else load_dataset(dataset_id, split=split)
    )
    if seed is not None:
        ds = ds.shuffle(seed=seed)
    n = min(limit, len(ds)) if limit > 0 else len(ds)
    items: list[tuple[str, str, str]] = []
    for idx in range(n):
        row = ds[idx]
        question = str(row.get("question") or row.get("problem") or "").strip()
        raw_ans = str(row.get("answer") or row.get("solution") or "").strip()
        extracted = extract_math_answer(raw_ans) or raw_ans
        prompt = (
            f"{question}\n\nSolve step by step and put your final answer inside \\boxed{{...}}."
        )
        items.append((f"hf_math_{idx:05d}", prompt, extracted))
    return items
