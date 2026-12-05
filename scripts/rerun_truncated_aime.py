"""Re-run only truncated AIME 2024 items with relaxed max_tokens=4096 for T=1, 3, 6.

Merges freshly completed results with already-finished items from `sweep_report.json`
to compare Pass@1, mean tokens, wall-clock seconds, and total layer-tokens (FLOPs proxy)
without artificial 1024-token truncation.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
from datasets import load_dataset

from metalrl.models.qwen4_loop import LoopedQwen4LanguageModel, load_looped_qwen4_35b
from metalrl.models.qwen4_moe import format_qwen4_prompt
from metalrl.rollout.decoding import async_decode_batch, prefill_tokens
from sweep_looped_depth import _extract_int_answer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prev", default="runs/looped_qwen4_depth_sweep/sweep_report.json")
    parser.add_argument("--out", default="runs/looped_qwen4_depth_sweep/sweep_relaxed_4096.json")
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 3, 6])
    parser.add_argument("--max-tokens", type=int, default=4096)
    args = parser.parse_args()

    prev = json.loads(Path(args.prev).read_text(encoding="utf-8"))
    ds = load_dataset("HuggingFaceH4/aime_2024", split="train")
    prob_map = {
        f"aime24_{i:02d}": {
            "id": f"aime24_{i:02d}",
            "prompt": (
                f"{row['problem']}\n\n"
                "Solve carefully and put only the final integer answer inside <answer>...</answer>."
            ),
            "answer": str(int(str(row["answer"]).strip())),
        }
        for i, row in enumerate(ds)
    }

    max_d = max(args.depths)
    t0 = time.perf_counter()
    model, tokenizer, _ = load_looped_qwen4_35b(
        num_passes=max_d,
        max_passes=max_d,
        adaptive_depth=False,
        train_mode="sidecar",
    )
    lm: LoopedQwen4LanguageModel = model.language_model
    lm.eval()
    tok_eos = getattr(tokenizer, "eos_token_id", 248044)
    eos_ids = {tok_eos} if isinstance(tok_eos, int) else set(tok_eos or [248044])
    print(f"Loaded in {time.perf_counter()-t0:.1f}s | re-running truncated items at max_tokens={args.max_tokens}")

    out: dict[str, Any] = {
        "suite": "aime24",
        "num_problems": 10,
        "max_tokens": args.max_tokens,
        "depths": {},
    }

    for depth in args.depths:
        lm.active_num_passes = depth
        prev_items = prev["depths"][str(depth)]["items"]
        merged_items: list[dict[str, Any]] = []
        rerun_cnt = 0
        for item in prev_items:
            if item["finished"]:
                merged_items.append(item)
                continue
            rerun_cnt += 1
            p = prob_map[item["id"]]
            _, prompt_ids = format_qwen4_prompt(tokenizer, p["prompt"], enable_thinking=False)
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
            sec = round(time.perf_counter() - t_p0, 2)
            print(f"  [T={depth}] {p['id']}: ok={ok} pred={pred} gold={p['answer']} toks={len(toks)} fin={fin[0]} ({sec}s)")
            merged_items.append(
                {
                    "id": p["id"],
                    "gold": p["answer"],
                    "pred": pred,
                    "ok": ok,
                    "tokens": len(toks),
                    "finished": bool(fin[0]),
                    "sec": sec,
                }
            )

        correct = sum(x["ok"] for x in merged_items)
        fin_n = sum(int(x["finished"]) for x in merged_items)
        tot_toks = sum(x["tokens"] for x in merged_items)
        tot_sec = sum(x["sec"] for x in merged_items)
        eff_layers = 12 + 16 * depth + 12
        layer_tokens = tot_toks * eff_layers
        out["depths"][str(depth)] = {
            "depth": depth,
            "effective_layers": eff_layers,
            "rerun_count": rerun_cnt,
            "correct": correct,
            "total": len(merged_items),
            "pass_at_1": round(correct / len(merged_items), 4),
            "finished_count": fin_n,
            "mean_tokens": round(tot_toks / len(merged_items), 1),
            "total_sec": round(tot_sec, 1),
            "layer_tokens_k": round(layer_tokens / 1000.0, 1),
            "items": merged_items,
        }
        print(
            f"==> [T={depth} | {eff_layers}L] pass@1={correct*10}% ({correct}/10) | "
            f"fin={fin_n}/10 | mean_tok={tot_toks/10:.1f} | total_sec={tot_sec:.1f}s | "
            f"compute={layer_tokens/1000:.1f}k layer-toks"
        )

    out_path = Path(args.out)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved relaxed 4096 report to {out_path}")


if __name__ == "__main__":
    main()
