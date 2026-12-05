"""Depth Scaling Sweep (T = 1, 2, 3, 4, 5, 6) for Looped-Qwen4-35B-A3B on hard benchmarks.

Measures Pass@1, mean completion tokens, wall-clock latency, and peak VRAM across T=1..6
on AIME 2024 / AIME 2025 (and optional DAPO-Math hard slice) to find where recurrent depth
saturates or drifts before RLVR fine-tuning.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
from datasets import load_dataset

from metalrl.models.qwen4_loop import LoopedQwen4LanguageModel, load_looped_qwen4_35b
from metalrl.models.qwen4_moe import format_qwen4_prompt
from metalrl.rollout.decoding import async_decode_batch, prefill_tokens

_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_ANS_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)


def _extract_int_answer(text: str) -> str:
    m_ans = _ANS_RE.findall(text)
    if m_ans:
        nums = re.findall(r"-?\d+", m_ans[-1].replace(",", ""))
        if nums:
            return str(int(nums[-1]))
    m_box = _BOXED_RE.findall(text)
    if m_box:
        nums = re.findall(r"-?\d+", m_box[-1].replace(",", ""))
        if nums:
            return str(int(nums[-1]))
    nums = re.findall(r"-?\d+", text.replace(",", ""))
    return str(int(nums[-1])) if nums else ""


def _load_problems(suite: str, limit: int) -> list[dict[str, str]]:
    if suite == "aime24":
        ds = load_dataset("HuggingFaceH4/aime_2024", split="train")
        rows = [
            {
                "id": f"aime24_{i:02d}",
                "prompt": (
                    f"{row['problem']}\n\n"
                    "Solve carefully and put only the final integer answer inside <answer>...</answer>."
                ),
                "answer": str(int(str(row["answer"]).strip())),
            }
            for i, row in enumerate(ds)
        ]
    elif suite == "aime25":
        ds = load_dataset("math-ai/aime25", split="test")
        rows = [
            {
                "id": f"aime25_{i:02d}",
                "prompt": (
                    f"{row['problem']}\n\n"
                    "Solve carefully and put only the final integer answer inside <answer>...</answer>."
                ),
                "answer": str(int(str(row["answer"]).strip())),
            }
            for i, row in enumerate(ds)
        ]
    else:
        raise ValueError(f"Unsupported suite: {suite}")
    return rows[:limit] if limit > 0 else rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/Users/indenscale/.models/Qwen4-35B-A3B")
    parser.add_argument(
        "--sidecar",
        default="/Users/indenscale/.models/Looped-Qwen4-35B-A3B/mlx/default_t3",
    )
    parser.add_argument("--suite", choices=["aime24", "aime25"], default="aime24")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--out", default="runs/looped_qwen4_depth_sweep/sweep_report.json")
    args = parser.parse_args()

    max_d = max(args.depths)
    problems = _load_problems(args.suite, args.limit)
    print(f"Loaded {len(problems)} problems from {args.suite}; sweeping depths={args.depths}")

    t0 = time.perf_counter()
    model, tokenizer, _ = load_looped_qwen4_35b(
        args.model,
        args.sidecar,
        num_passes=max_d,
        max_passes=max_d,
        adaptive_depth=False,
        train_mode="sidecar",
    )
    lm: LoopedQwen4LanguageModel = model.language_model
    lm.eval()
    tok_eos = getattr(tokenizer, "eos_token_id", 248044)
    eos_ids = {tok_eos} if isinstance(tok_eos, int) else set(tok_eos or [248044])
    print(f"Loaded in {time.perf_counter()-t0:.1f}s | active={mx.get_active_memory()/1e9:.2f}GB | max_passes={lm.model.max_passes}")

    encoded = [
        (p, format_qwen4_prompt(tokenizer, p["prompt"], enable_thinking=args.enable_thinking)[1])
        for p in problems
    ]

    results: dict[str, Any] = {
        "suite": args.suite,
        "num_problems": len(problems),
        "max_tokens": args.max_tokens,
        "enable_thinking": args.enable_thinking,
        "depths": {},
    }

    for depth in args.depths:
        lm.active_num_passes = depth
        t_d0 = time.perf_counter()
        correct = 0
        total_toks = 0
        finished_n = 0
        per_item = []
        for p, prompt_ids in encoded:
            t_p0 = time.perf_counter()
            x = mx.array([prompt_ids], dtype=mx.int32)
            cache = lm.make_cache()
            next_logits = prefill_tokens(lm, x, cache, prefill_chunk_size=1024)
            comp_tokens, _, fin = async_decode_batch(
                lm,
                next_logits,
                cache,
                max_new_tokens=args.max_tokens,
                temperature=0.0,
                top_p=1.0,
                tokenizer=tokenizer,
                eos_token_ids=eos_ids,
                stop_strings=(),
            )
            del cache, next_logits
            mx.clear_cache()
            toks = comp_tokens[0]
            text = tokenizer.decode(toks, skip_special_tokens=True)
            pred = _extract_int_answer(text)
            ok = int(pred == p["answer"])
            correct += ok
            total_toks += len(toks)
            finished_n += int(fin[0])
            per_item.append(
                {
                    "id": p["id"],
                    "gold": p["answer"],
                    "pred": pred,
                    "ok": ok,
                    "tokens": len(toks),
                    "finished": bool(fin[0]),
                    "sec": round(time.perf_counter() - t_p0, 2),
                }
            )
        elapsed = time.perf_counter() - t_d0
        acc = correct / max(1, len(problems))
        mean_toks = total_toks / max(1, len(problems))
        peak_gb = mx.get_peak_memory() / 1e9
        results["depths"][str(depth)] = {
            "depth": depth,
            "correct": correct,
            "total": len(problems),
            "pass_at_1": round(acc, 4),
            "mean_tokens": round(mean_toks, 1),
            "finished_rate": round(finished_n / max(1, len(problems)), 3),
            "elapsed_sec": round(elapsed, 2),
            "tok_per_sec": round(total_toks / max(1e-3, elapsed), 1),
            "peak_vram_gb": round(peak_gb, 2),
            "items": per_item,
        }
        print(
            f"[T={depth}] pass@1={acc*100:5.1f}% ({correct:2d}/{len(problems)}) | "
            f"mean_tok={mean_toks:6.1f} | fin={finished_n}/{len(problems)} | "
            f"{elapsed:5.1f}s ({total_toks/max(1e-3,elapsed):.1f} tok/s) | peak={peak_gb:.2f}GB"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved sweep report to {out_path}")


if __name__ == "__main__":
    main()
