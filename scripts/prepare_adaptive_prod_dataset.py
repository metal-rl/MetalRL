"""Build high-signal production 4-bucket dataset + zero-contamination held-out eval split.

Train (`data/adaptive_prod/train.jsonl`):
  - `dapo_math_hard`: 160 competition math problems from `BytedTsinghua-SIA/DAPO-Math-17k`
                      (strictly deduplicated against AIME 2024 & AIME 2025!)
  - `terminal`:       10 multi-turn local-sandbox Terminal-Bench tasks
  - `countdown_hard`: 40 4-number Countdown tasks (`Jiayi-Pan/Countdown-Tasks-3to4`)
  - `simple_cli`:     40 easy single-step shell/CLI/arithmetic tasks (T=1 speed anchor)

Held-Out Anti-Regression Eval (`data/adaptive_prod/eval_heldout.jsonl`, 24 unseen tasks):
  - `aime25`:         8 unseen competition math problems from `math-ai/aime25`
  - `terminal`:       6 unseen multi-turn Terminal-Bench tasks
  - `gsm8k`:          4 unseen standard math tasks from `openai/gsm8k` test split
  - `simple_cli`:     6 unseen easy CLI/arithmetic tasks (easy_mean_depth anchor)
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

from datasets import load_dataset
from prepare_looped_dataset import (
    _extract_gsm8k_answer,
    _simple_cli_tasks,
    _terminal_heldout_tasks,
    _terminal_train_tasks,
)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _extract_dapo_problem(raw_prompt: Any) -> str:
    if isinstance(raw_prompt, list) and raw_prompt and isinstance(raw_prompt[0], dict):
        content = str(raw_prompt[0].get("content", ""))
    else:
        content = str(raw_prompt)
    # Strip DAPO's default boilerplate header & footer so our <answer>...</answer> contract is unambiguous
    marker = "where $Answer is the answer to the problem."
    if marker in content:
        content = content.split(marker, 1)[1].strip()
    content = re.sub(
        r'\s*Remember to put your answer on its own line after\s*["\']?Answer:?["\']?\.?\s*$',
        "",
        content,
        flags=re.IGNORECASE,
    )
    return content.strip()


def _extra_simple_cli_train() -> list[dict[str, Any]]:
    extra = [
        ("What is 31 + 48? Put only the integer inside <answer>...</answer>.", "79"),
        ("What is 120 - 47? Put only the integer inside <answer>...</answer>.", "73"),
        ("What is 16 * 7? Put only the integer inside <answer>...</answer>.", "112"),
        ("What is 225 / 15? Put only the integer inside <answer>...</answer>.", "15"),
        ("What is 2^6? Put only the integer inside <answer>...</answer>.", "64"),
        ("What is 2^9? Put only the integer inside <answer>...</answer>.", "512"),
        ("What POSIX command lists files in a directory? Put only the command name inside <answer>...</answer>.", "ls"),
        ("What POSIX command prints text to stdout? Put only the command name inside <answer>...</answer>.", "echo"),
        ("What POSIX command concatenates and prints file contents? Put only the command name inside <answer>...</answer>.", "cat"),
        ("What POSIX command searches lines matching a pattern? Put only the command name inside <answer>...</answer>.", "grep"),
        ("What git subcommand creates a snapshot commit (one word after `git`)? Put only the word inside <answer>...</answer>.", "commit"),
        ("What git subcommand downloads changes from a remote without merging (one word after `git`)? Put only the word inside <answer>...</answer>.", "fetch"),
        ("What HTTP status code means Forbidden? Put only the 3-digit integer inside <answer>...</answer>.", "403"),
        ("What HTTP status code means Unauthorized? Put only the 3-digit integer inside <answer>...</answer>.", "401"),
        ("What is the default PostgreSQL TCP port number? Put only the integer inside <answer>...</answer>.", "5432"),
        ("What is the default Redis TCP port number? Put only the integer inside <answer>...</answer>.", "6379"),
        ("In Python, what keyword defines a function? Put only the keyword inside <answer>...</answer>.", "def"),
        ("In Python, what built-in function returns the largest item in an iterable? Put only the function name inside <answer>...</answer>.", "max"),
        ("What is 45 + 58? Put only the integer inside <answer>...</answer>.", "103"),
        ("What is 18 * 5? Put only the integer inside <answer>...</answer>.", "90"),
    ]
    return [
        {"id": f"simple_train_{20 + i:02d}", "bucket": "simple_cli", "difficulty": "easy", "prompt": q, "answer": a}
        for i, (q, a) in enumerate(extra)
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data/adaptive_prod")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dapo-train", type=int, default=160)
    parser.add_argument("--countdown-train", type=int, default=40)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    # Load AIME 2024 & AIME 2025 for strict contamination filtering + held-out eval
    aime24_ds = load_dataset("HuggingFaceH4/aime_2024", split="train")
    aime25_ds = load_dataset("math-ai/aime25", split="test")
    forbidden_snippets: set[str] = set()
    for row in list(aime24_ds) + list(aime25_ds):
        norm_p = _norm(str(row["problem"]))
        forbidden_snippets.add(norm_p[:80])
        forbidden_snippets.add(norm_p[-80:])

    # Held-out AIME 2025 (8 unseen competition problems)
    aime25_eval = [
        {
            "id": f"aime25_eval_{i:02d}",
            "bucket": "aime25",
            "difficulty": "hard",
            "prompt": (
                f"{aime25_ds[i]['problem']}\n\n"
                "Solve carefully step by step and put only the final integer answer inside <answer>...</answer>."
            ),
            "answer": str(int(str(aime25_ds[i]["answer"]).strip())),
        }
        for i in range(8)
    ]

    # Train: DAPO-Math-17k deduplicated against AIME 24/25 and de-duplicated by unique problem text
    dapo_ds = load_dataset("BytedTsinghua-SIA/DAPO-Math-17k", split="train[:12000]")
    seen_dapo: set[str] = set()
    dapo_candidates: list[dict[str, Any]] = []
    for row in dapo_ds:
        prob = _extract_dapo_problem(row["prompt"])
        if len(prob) < 40 or len(prob) > 900:
            continue
        np = _norm(prob)
        if np[:80] in forbidden_snippets or np[-80:] in forbidden_snippets:
            continue
        if np in seen_dapo:
            continue
        gt = str(row["reward_model"].get("ground_truth", "")).strip()
        if not re.fullmatch(r"-?\d+", gt):
            continue
        seen_dapo.add(np)
        dapo_candidates.append(
            {
                "bucket": "dapo_math_hard",
                "difficulty": "hard",
                "prompt": (
                    f"{prob}\n\n"
                    "Solve carefully step by step and put only the final integer answer inside <answer>...</answer>."
                ),
                "answer": str(int(gt)),
            }
        )
    rng.shuffle(dapo_candidates)
    dapo_train = []
    for i, item in enumerate(dapo_candidates[: args.dapo_train]):
        dapo_train.append({"id": f"dapo_train_{i:03d}", **item})

    # Countdown 4-number hard tasks
    cd_ds = load_dataset("Jiayi-Pan/Countdown-Tasks-3to4", split="train[:4000]")
    cd_4num = [r for r in cd_ds if len(r["nums"]) == 4]
    rng.shuffle(cd_4num)
    cd_train = [
        {
            "id": f"countdown_train_{i:03d}",
            "bucket": "countdown_hard",
            "difficulty": "hard",
            "nums": [int(x) for x in r["nums"]],
            "target": int(r["target"]),
            "prompt": (
                f"Using the numbers {[int(x) for x in r['nums']]}, create an arithmetic equation that equals {int(r['target'])}. "
                "You can use basic arithmetic operations (+, -, *, /) and parentheses, and each "
                "number must be used at most once. Put your final expression inside <answer>...</answer>."
            ),
        }
        for i, r in enumerate(cd_4num[: args.countdown_train])
    ]

    # GSM8K anti-regression held-out anchor (4 unseen test items)
    gsm_test = load_dataset("openai/gsm8k", "main", split="test")
    gsm_eval = [
        {
            "id": f"gsm8k_eval_{i:02d}",
            "bucket": "gsm8k",
            "difficulty": "medium",
            "prompt": (
                f"{gsm_test[i * 7]['question']}\n\n"
                "Solve step by step and put only the final numeric answer inside <answer>...</answer>."
            ),
            "answer": _extract_gsm8k_answer(gsm_test[i * 7]["answer"]),
        }
        for i in range(4)
    ]

    # Terminal-Bench train (10) & held-out eval (6)
    tb_train = _terminal_train_tasks()
    tb_eval = _terminal_heldout_tasks()

    # Simple CLI easy anchor: 40 train, 6 held-out eval
    s_train_base, s_eval_base = _simple_cli_tasks()
    simple_train = s_train_base + _extra_simple_cli_train()
    simple_eval = s_eval_base[:6]

    train_rows = dapo_train + tb_train + cd_train + simple_train
    eval_rows = aime25_eval + tb_eval + gsm_eval + simple_eval

    # Strict zero-overlap verification
    t_ids = {r["id"] for r in train_rows}
    e_ids = {r["id"] for r in eval_rows}
    assert t_ids.isdisjoint(e_ids), "ID overlap!"
    t_txt = {_norm(r.get("prompt") or r.get("instruction")) for r in train_rows}
    e_txt = {_norm(r.get("prompt") or r.get("instruction")) for r in eval_rows}
    assert t_txt.isdisjoint(e_txt), "Prompt text overlap!"

    (out_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8"
    )
    (out_dir / "eval_heldout.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n", encoding="utf-8"
    )

    def _counts(rows: list[dict[str, Any]]) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in rows:
            out[r["bucket"]] = out.get(r["bucket"], 0) + 1
        return out

    manifest = {
        "seed": args.seed,
        "train_total": len(train_rows),
        "train_by_bucket": _counts(train_rows),
        "eval_total": len(eval_rows),
        "eval_by_bucket": _counts(eval_rows),
        "aime24_25_dedup_verified": True,
        "zero_overlap_verified": True,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
