"""Phase-2 Pass-Specific Core LoRA RLVR Trainer with Strict Large-N & Iso-Wall-Clock Audit.

Directly tests whether unlocking loop gates (`gs ~ 18%`, `gamma ~ 2%`) and attaching
per-pass LoRA adapters (`rank=16`, ~33 MB, active ONLY on `pass >= 1`) across `L12..27`
(GDN linear attention, QSA full attention, 256-expert MoE router `mlp.gate`, shared experts)
allows `Qwen4-35B-A3B` to genuinely learn iterative depth refinement under DAPO RLVR while
keeping `Pass 0 (T=1)` 100% bit-exact zero-forgetting.

Built-in `@Akhila_988`-grade scientific audit telemetry:
  - Live per-step gate opening (`gs_abs_mean`, `gamma_abs_mean`, `straight_through_pct`, `pass_lora_b_rms`).
  - Periodic 24-task held-out paired comparison against cached Stock `T=1` baseline.
  - Final 64-task strictly unseen audit (30 AIME 2024 + 20 AIME 2025 + 8 Terminal + 6 Anti-Regression)
    reporting paired McNemar exact `p`-values AND Iso-Wall-Clock solved count at `t = t_stock_T1`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx.utils import tree_flatten
from datasets import load_dataset

from metalrl.config import EnvConfig, OptimizerConfig, RolloutConfig, TrainConfig
from metalrl.distributed import init_distributed
from metalrl.env import TerminalBenchEnvironment, TerminalBenchTask, tasks_to_prompts
from metalrl.models.qwen4_loop import (
    LoopedQwen4LanguageModel,
    LoopedQwen4Learner,
    load_loop_checkpoint,
    load_looped_qwen4_35b,
    save_loop_checkpoint,
    sidecar_gate_stats,
)
from metalrl.models.qwen4_moe import format_qwen4_prompt
from metalrl.optim import HybridMuonAdamW
from metalrl.rollout import AgentRolloutEngine, MLXTurnGenerator
from metalrl.rollout.decoding import async_decode_batch, prefill_tokens
from metalrl.types import RolloutBatch, Trajectory
from metalrl.verifier import CountdownVerifier

_ANS_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_ANSWER_LINE_RE = re.compile(r"(?:^|\n)\s*(?:final\s+)?answer\s*[:：]\s*(.+)", re.IGNORECASE)

BUCKET_MAX_TOKENS: dict[str, int] = {
    "dapo_math_hard": 2048,
    "aime24": 2048,
    "aime25": 2048,
    "countdown_hard": 768,
    "gsm8k": 768,
    "terminal": 512,
    "simple_cli": 128,
}


def _mcnemar_exact(a_only: int, b_only: int) -> float:
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return round(min(1.0, p), 5)


def _extract_answer_tag(text: str) -> str:
    m = _ANS_RE.findall(text)
    if m:
        return m[-1].strip()
    mb = _BOXED_RE.findall(text)
    if mb:
        return mb[-1].strip()
    ma = _ANSWER_LINE_RE.findall(text)
    if ma:
        return ma[-1].strip()
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _verify_single_turn(row: dict[str, Any], completion: str, cd_verifier: CountdownVerifier) -> float:
    from metalrl.types import PromptItem

    bucket = row["bucket"]
    if bucket == "countdown_hard":
        item = PromptItem(
            prompt_id=row["id"],
            prompt_text=row["prompt"],
            prompt_tokens=[],
            ground_truth={"numbers": row["nums"], "target": row["target"]},
        )
        traj = Trajectory(
            prompt_id=row["id"],
            prompt_tokens=[],
            completion_tokens=[],
            completion_text=completion,
            old_logprobs=[],
        )
        return float(cd_verifier.score(item, traj))

    extracted = _extract_answer_tag(completion)
    gold = str(row["answer"]).strip()
    if bucket in ("dapo_math_hard", "aime24", "aime25", "gsm8k"):
        nums = re.findall(r"-?\d+(?:\.\d+)?", extracted.replace(",", ""))
        cand = nums[-1] if nums else extracted
        try:
            return 1.0 if abs(float(cand) - float(gold)) < 1e-4 else 0.0
        except ValueError:
            return 1.0 if cand.strip().lower() == gold.lower() else 0.0
    cleaned = extracted.strip().strip("`'\". ").lower()
    return 1.0 if cleaned == gold.lower() else 0.0


def _row_to_tb_task(row: dict[str, Any]) -> TerminalBenchTask:
    return TerminalBenchTask(
        task_id=row["id"],
        instruction=row["instruction"],
        setup_script=row["setup_script"],
        verify_script=row["verify_script"],
        base_image="python:3.12-slim",
    )


def _generate_single_turn(
    lm: LoopedQwen4LanguageModel,
    tokenizer: Any,
    prompt_ids: list[int],
    *,
    num_passes: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    eos_ids: set[int],
) -> tuple[list[int], list[float], str, bool]:
    lm.eval()
    lm.active_num_passes = num_passes
    x = mx.array([prompt_ids], dtype=mx.int32)
    cache = lm.make_cache()
    next_logits = prefill_tokens(lm, x, cache, prefill_chunk_size=1024)
    comp_tokens, comp_lps, finished = async_decode_batch(
        lm,
        next_logits,
        cache,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        tokenizer=tokenizer,
        eos_token_ids=eos_ids,
        stop_strings=(),
    )
    del cache, next_logits
    mx.clear_cache()
    toks = comp_tokens[0]
    text = tokenizer.decode(toks, skip_special_tokens=True)
    return toks, comp_lps[0], text, finished[0]


def _run_terminal_episode(
    model: Any,
    tokenizer: Any,
    row: dict[str, Any],
    *,
    num_passes: int,
    max_turns: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    eos_ids: set[int],
    runtime: str = "local",
) -> tuple[Trajectory, float]:
    lm: LoopedQwen4LanguageModel = model.language_model
    lm.eval()
    lm.active_num_passes = num_passes
    task = _row_to_tb_task(row)
    env_cfg = EnvConfig(
        env_type="terminal_bench",
        runtime=runtime,
        max_concurrent_sandboxes=1,
        persistent_shell=True,
    )
    env = TerminalBenchEnvironment(env_cfg, tasks=[task])
    try:
        prompts = tasks_to_prompts([task], tokenizer, template_kwargs={"enable_thinking": False})
        gen = MLXTurnGenerator(
            model,
            tokenizer,
            stop_strings=env.stop_strings,
            eos_token_ids=eos_ids,
            reuse_kv_cache=True,
        )
        rollout_cfg = RolloutConfig(
            group_size=1,
            max_new_tokens=max_new_tokens,
            max_total_tokens=4096,
            max_turns=max_turns,
            max_batch_size=1,
            max_concurrent_envs=1,
            prefill_chunk_size=1024,
            temperature=temperature,
            top_p=top_p,
            mask_truncated=False,
        )
        engine = AgentRolloutEngine(gen, env, tokenizer)
        trajs = engine.generate(prompts, rollout_cfg)
        engine.release_cache()
    finally:
        env.close()
    mx.clear_cache()
    traj = trajs[0]
    raw_reward = float(traj.metadata.get("env_reward", traj.reward))
    return traj, raw_reward


def _build_large_eval_suite(v2_eval_path: Path) -> list[dict[str, Any]]:
    """Build 64-task strictly unseen audit suite: 30 AIME24 + 20 AIME25 + 8 Terminal + 6 Easy/GSM8K."""
    v2_eval = [json.loads(l) for l in v2_eval_path.read_text().splitlines() if l.strip()]
    tb_eval = [r for r in v2_eval if r["bucket"] == "terminal"]  # 8
    gsm_eval = [r for r in v2_eval if r["bucket"] == "gsm8k"][:3]  # 3
    cli_eval = [r for r in v2_eval if r["bucket"] == "simple_cli"][:3]  # 3

    aime24_ds = load_dataset("HuggingFaceH4/aime_2024", split="train")
    aime24_rows = [
        {
            "id": f"aime24_{i:02d}",
            "bucket": "aime24",
            "difficulty": "hard",
            "prompt": (
                f"{aime24_ds[i]['problem']}\n\n"
                "Solve carefully step by step and put only the final integer answer inside <answer>...</answer>."
            ),
            "answer": str(int(str(aime24_ds[i]["answer"]).strip())),
        }
        for i in range(len(aime24_ds))  # all 30
    ]

    aime25_ds = load_dataset("math-ai/aime25", split="test")
    # 20 harder AIME 2025 problems: AIME I #6-#15 (5..14) + AIME II #6-#15 (20..29)
    a25_idx = list(range(5, 15)) + list(range(20, 30))
    aime25_rows = [
        {
            "id": f"aime25_{idx:02d}",
            "bucket": "aime25",
            "difficulty": "hard",
            "prompt": (
                f"{aime25_ds[idx]['problem']}\n\n"
                "Solve carefully step by step and put only the final integer answer inside <answer>...</answer>."
            ),
            "answer": str(int(str(aime25_ds[idx]["answer"]).strip())),
        }
        for idx in a25_idx
    ]
    return aime24_rows + aime25_rows + tb_eval + gsm_eval + cli_eval


def _run_eval_suite(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    *,
    num_passes: int,
    eos_ids: set[int],
    cd_verifier: CountdownVerifier,
    runtime: str,
    baseline_items: list[dict[str, Any]] | None = None,
    baseline_wall_sec: float | None = None,
) -> dict[str, Any]:
    lm: LoopedQwen4LanguageModel = model.language_model
    items: list[dict[str, Any]] = []
    by_bucket: dict[str, list[dict[str, Any]]] = {}
    t_suite0 = time.perf_counter()

    for row in rows:
        bucket = row["bucket"]
        t0 = time.perf_counter()
        max_tok = BUCKET_MAX_TOKENS.get(bucket, 768)
        if bucket == "terminal":
            traj, score = _run_terminal_episode(
                model,
                tokenizer,
                row,
                num_passes=num_passes,
                max_turns=5,
                max_new_tokens=max_tok,
                temperature=0.0,
                top_p=1.0,
                eos_ids=eos_ids,
                runtime=runtime,
            )
            n_tok = len(traj.completion_tokens)
        else:
            _, prompt_ids = format_qwen4_prompt(tokenizer, row["prompt"], enable_thinking=False)
            toks, _, text, _ = _generate_single_turn(
                lm,
                tokenizer,
                prompt_ids,
                num_passes=num_passes,
                max_new_tokens=max_tok,
                temperature=0.0,
                top_p=1.0,
                eos_ids=eos_ids,
            )
            score = _verify_single_turn(row, text, cd_verifier)
            n_tok = len(toks)
        sec = round(time.perf_counter() - t0, 2)
        cum_sec = round(time.perf_counter() - t_suite0, 2)
        rec = {
            "id": row["id"],
            "bucket": bucket,
            "passed": int(score >= 0.99),
            "tokens": int(n_tok),
            "sec": sec,
            "cum_sec": cum_sec,
        }
        items.append(rec)
        by_bucket.setdefault(bucket, []).append(rec)

    tot = max(1, len(items))
    n_pass = sum(x["passed"] for x in items)
    elapsed = round(time.perf_counter() - t_suite0, 1)
    summary: dict[str, Any] = {
        "num_passes": num_passes,
        "total": len(items),
        "passed": n_pass,
        "pass_rate": round(n_pass / tot, 4),
        "mean_tokens": round(sum(x["tokens"] for x in items) / tot, 1),
        "elapsed_sec": elapsed,
        "gates": sidecar_gate_stats(lm),
        "by_bucket": {
            b: {
                "n": len(b_items),
                "passed": sum(x["passed"] for x in b_items),
                "pass_rate": round(sum(x["passed"] for x in b_items) / len(b_items), 4),
                "mean_tokens": round(sum(x["tokens"] for x in b_items) / len(b_items), 1),
            }
            for b, b_items in sorted(by_bucket.items())
        },
        "items": items,
    }

    if baseline_items is not None and len(baseline_items) == len(items):
        base_only = sum(1 for a, b in zip(baseline_items, items, strict=True) if a["passed"] and not b["passed"])
        cur_only = sum(1 for a, b in zip(baseline_items, items, strict=True) if not a["passed"] and b["passed"])
        summary["vs_stock_t1"] = {
            "base_passed": sum(x["passed"] for x in baseline_items),
            "cur_passed": n_pass,
            "delta_pp": round((n_pass - sum(x["passed"] for x in baseline_items)) / tot * 100.0, 2),
            "base_only": base_only,
            "cur_only": cur_only,
            "mcnemar_p": _mcnemar_exact(base_only, cur_only),
            "wall_time_ratio": round(elapsed / max(0.1, float(baseline_wall_sec or elapsed)), 2),
            "iso_wall_clock_passed": sum(
                x["passed"] for x in items if x["cum_sec"] <= float(baseline_wall_sec or elapsed)
            ),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/Users/indenscale/.models/Qwen4-35B-A3B")
    parser.add_argument("--sidecar", default="/Users/indenscale/.models/Looped-Qwen4-35B-A3B/mlx/default_t3")
    parser.add_argument("--data-dir", default="data/adaptive_prod_v2")
    parser.add_argument("--out-dir", default="runs/pass_lora_v1")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--gate-init-scale", type=float, default=12.0)
    parser.add_argument("--mixer-gate-init-scale", type=float, default=20.0)
    parser.add_argument("--adamw-lr", type=float, default=2e-4)
    parser.add_argument("--muon-lr", type=float, default=5e-5)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=40)
    parser.add_argument("--runtime", choices=["local", "podman"], default="local")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    all_train = [json.loads(l) for l in (data_dir / "train.jsonl").read_text().splitlines() if l.strip()]
    # Train ONLY on hard buckets (Pass 0 / T=1 is already 100% bit-exact zero-forgetting!)
    hard_train = [r for r in all_train if r["bucket"] in ("dapo_math_hard", "terminal", "countdown_hard")]
    full_eval_64 = _build_large_eval_suite(data_dir / "eval_heldout.jsonl")
    # Compact 24-task mid-training eval slice: 10 AIME24 + 6 AIME25 + 8 Terminal
    mid_eval_24 = (
        [r for r in full_eval_64 if r["bucket"] == "aime24"][:10]
        + [r for r in full_eval_64 if r["bucket"] == "aime25"][:6]
        + [r for r in full_eval_64 if r["bucket"] == "terminal"]
    )

    t0 = time.perf_counter()
    print(
        f"[INIT] Loading Qwen4-35B-A3B + Pass-Specific Core LoRA (rank={args.lora_rank}, "
        f"gs_scale={args.gate_init_scale}x, gamma_scale={args.mixer_gate_init_scale}x) ...",
        flush=True,
    )
    model, tokenizer, _ = load_looped_qwen4_35b(
        args.model,
        args.sidecar,
        num_passes=3,
        max_passes=3,
        adaptive_depth=False,
        train_mode="pass_lora",
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        gate_init_scale=args.gate_init_scale,
        mixer_gate_init_scale=args.mixer_gate_init_scale,
    )
    lm: LoopedQwen4LanguageModel = model.language_model
    tok_eos = getattr(tokenizer, "eos_token_id", 248044)
    eos_ids = {tok_eos} if isinstance(tok_eos, int) else set(tok_eos or [248044])
    cd_verifier = CountdownVerifier()
    init_gates = sidecar_gate_stats(lm)
    n_trainable = sum(v.size for _, v in tree_flatten(lm.trainable_parameters()))
    print(
        f"[INIT] Loaded in {time.perf_counter() - t0:.1f}s | active_mem={mx.get_active_memory()/1e9:.2f}GB | "
        f"trainable_params={n_trainable/1e6:.2f}M | gates={init_gates}",
        flush=True,
    )

    start_step = 1
    if args.resume and (out_dir / "latest_ckpt.safetensors").exists() and (out_dir / "state.json").exists():
        load_loop_checkpoint(lm, out_dir / "latest_ckpt.safetensors")
        start_step = int(json.loads((out_dir / "state.json").read_text())["step"]) + 1
        print(f"[RESUME] Loaded latest_ckpt -> resuming at step {start_step} | gates={sidecar_gate_stats(lm)}", flush=True)
    elif not (out_dir / "ckpt_step_0000.safetensors").exists():
        save_loop_checkpoint(lm, out_dir / "ckpt_step_0000.safetensors")
        (out_dir / "state.json").write_text(json.dumps({"step": 0}) + "\n", encoding="utf-8")

    # Cache Stock T=1 baseline on mid_eval_24 once so every periodic eval reports paired McNemar & Iso-Wall-Clock
    mid_base_path = out_dir / "mid_eval_24_stock_t1.json"
    if mid_base_path.exists():
        mid_base = json.loads(mid_base_path.read_text(encoding="utf-8"))
        print(
            f"[EVAL-BASE] Loaded cached Stock T=1 mid-24 baseline: "
            f"{mid_base['passed']}/{mid_base['total']} ({mid_base['pass_rate']*100:.1f}%) in {mid_base['elapsed_sec']}s",
            flush=True,
        )
    else:
        print("[EVAL-BASE] Running Stock T=1 baseline on 24-task mid-eval suite (cached once) ...", flush=True)
        mid_base = _run_eval_suite(
            model, tokenizer, mid_eval_24, num_passes=1, eos_ids=eos_ids, cd_verifier=cd_verifier, runtime=args.runtime
        )
        mid_base_path.write_text(json.dumps(mid_base, indent=2) + "\n", encoding="utf-8")
        print(
            f"[EVAL-BASE] Stock T=1 mid-24: {mid_base['passed']}/{mid_base['total']} "
            f"({mid_base['pass_rate']*100:.1f}%) in {mid_base['elapsed_sec']}s | {mid_base['by_bucket']}",
            flush=True,
        )

    train_cfg = TrainConfig(
        loss_type="dapo",
        loss_reduction="token",
        kl_beta=0.0,
        prompts_per_step=1,
        logprob_chunk_size=128,
        gradient_checkpointing=True,
        max_train_seq_len=3072,
        num_steps=args.steps,
        rollout=RolloutConfig(
            group_size=args.group_size,
            max_new_tokens=2048,
            temperature=0.7,
            top_p=0.95,
            mask_truncated=False,
        ),
        optimizer=OptimizerConfig(
            muon_lr=args.muon_lr,
            adamw_lr=args.adamw_lr,
            state_bits=8,
            stochastic_rounding=True,
            grad_clip_norm=1.0,
        ),
    )
    optimizer = HybridMuonAdamW(train_cfg.optimizer)
    learner = LoopedQwen4Learner(model, optimizer, depth_loss_weight=0.0)
    dist = init_distributed()

    # 50% hard Olympiad math, 35% multi-turn sandboxed terminal, 15% hard 4-number countdown
    schedule = [
        "dapo_math_hard",
        "terminal",
        "dapo_math_hard",
        "terminal",
        "countdown_hard",
        "dapo_math_hard",
        "terminal",
        "dapo_math_hard",
        "dapo_math_hard",
        "terminal",
    ]
    rng = random.Random(args.seed)
    by_bucket: dict[str, list[dict[str, Any]]] = {}
    for r in hard_train:
        by_bucket.setdefault(r["bucket"], []).append(r)
    for rows in by_bucket.values():
        rng.shuffle(rows)
    cursors = {b: 0 for b in by_bucket}
    for prev_step in range(1, start_step):
        b = schedule[(prev_step - 1) % len(schedule)]
        cursors[b] += 1

    metrics_path = out_dir / "metrics.jsonl"
    eval_hist_path = out_dir / "eval_history.jsonl"

    print(
        f"[TRAIN] Starting Phase-2 Pass-LoRA RLVR (T=3, group_size={args.group_size}): "
        f"steps {start_step}..{args.steps}",
        flush=True,
    )
    for step in range(start_step, args.steps + 1):
        step_t0 = time.perf_counter()
        bucket = schedule[(step - 1) % len(schedule)]
        pool = by_bucket[bucket]
        row = pool[cursors[bucket] % len(pool)]
        cursors[bucket] += 1
        max_tok = BUCKET_MAX_TOKENS[bucket]

        if bucket != "terminal":
            _, prompt_ids = format_qwen4_prompt(tokenizer, row["prompt"], enable_thinking=False)
        else:
            prompt_ids = []

        trajs: list[Trajectory] = []
        raw_scores: list[float] = []
        for _ in range(args.group_size):
            if bucket == "terminal":
                traj, v_score = _run_terminal_episode(
                    model,
                    tokenizer,
                    row,
                    num_passes=3,
                    max_turns=5,
                    max_new_tokens=max_tok,
                    temperature=0.7,
                    top_p=0.95,
                    eos_ids=eos_ids,
                    runtime=args.runtime,
                )
                traj.metadata["chosen_depth"] = 3
            else:
                toks, lps, text, fin = _generate_single_turn(
                    lm,
                    tokenizer,
                    prompt_ids,
                    num_passes=3,
                    max_new_tokens=max_tok,
                    temperature=0.7,
                    top_p=0.95,
                    eos_ids=eos_ids,
                )
                v_score = _verify_single_turn(row, text, cd_verifier)
                traj = Trajectory(
                    prompt_id=row["id"],
                    prompt_tokens=prompt_ids,
                    completion_tokens=toks,
                    completion_text=text,
                    old_logprobs=lps,
                    finished=fin,
                    truncated=not fin,
                    metadata={"chosen_depth": 3, "bucket": bucket},
                )
            traj.reward = float(v_score)
            raw_scores.append(float(v_score))
            trajs.append(traj)

        mean_r = sum(raw_scores) / len(raw_scores)
        for t, s_val in zip(trajs, raw_scores, strict=True):
            t.advantage = s_val - mean_r

        batch = RolloutBatch(step=step, trajectories=trajs)
        loss_val, lm_metrics = learner.update_with_metrics(batch, train_cfg, dist)
        gates = sidecar_gate_stats(lm)
        peak_gb = mx.get_peak_memory() / 1e9
        step_sec = time.perf_counter() - step_t0

        rec = {
            "step": step,
            "bucket": bucket,
            "task_id": row["id"],
            "raw_scores": raw_scores,
            "pass_rate": round(mean_r, 3),
            "loss": round(float(loss_val), 5),
            "grad_norm": round(float(lm_metrics.get("sidecar_grad_norm", 0.0)), 4),
            "approx_kl": round(float(lm_metrics.get("approx_kl", 0.0)), 5),
            **gates,
            "peak_vram_gb": round(peak_gb, 2),
            "step_sec": round(step_sec, 1),
        }
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(
            f"[step {step:03d}/{args.steps}] {bucket:14s} scores={raw_scores} "
            f"grad={rec['grad_norm']:.3f} gs={gates['gs_abs_mean']:.4f} "
            f"gam={gates['gamma_abs_mean']:.4f} loraB={gates['pass_lora_b_rms']:.5f} "
            f"peak={peak_gb:.2f}GB ({step_sec:.1f}s)",
            flush=True,
        )

        if step % args.save_every == 0 or step == args.steps:
            ckpt = save_loop_checkpoint(lm, out_dir / f"ckpt_step_{step:04d}.safetensors")
            save_loop_checkpoint(lm, out_dir / "latest_ckpt.safetensors")
            (out_dir / "state.json").write_text(json.dumps({"step": step}) + "\n", encoding="utf-8")
            print(f"  [CKPT] Saved {ckpt}", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            print(f"  [EVAL @ step {step}] Running 24-task paired mid-eval (T=3 vs cached Stock T=1) ...", flush=True)
            ev = _run_eval_suite(
                model,
                tokenizer,
                mid_eval_24,
                num_passes=3,
                eos_ids=eos_ids,
                cd_verifier=cd_verifier,
                runtime=args.runtime,
                baseline_items=mid_base["items"],
                baseline_wall_sec=mid_base["elapsed_sec"],
            )
            ev["step"] = step
            ev_compact = {k: v for k, v in ev.items() if k != "items"}
            with eval_hist_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(ev_compact, ensure_ascii=False) + "\n")
            vs = ev["vs_stock_t1"]
            print(
                f"  [EVAL @ step {step}] T=3 {ev['passed']}/{ev['total']} ({ev['pass_rate']*100:.1f}%) "
                f"vs T=1 {vs['base_passed']}/{ev['total']} (delta={vs['delta_pp']:+.1f}pp, "
                f"flips={vs['base_only']}v{vs['cur_only']}, McNemar p={vs['mcnemar_p']:.4f}) | "
                f"IsoTime@{mid_base['elapsed_sec']}s={vs['iso_wall_clock_passed']}/{ev['total']} "
                f"({vs['wall_time_ratio']}x wall) | gs={ev['gates']['gs_abs_mean']:.4f}",
                flush=True,
            )

    # Final 64-task @Akhila_988-grade paired audit (Stock T=1 vs Init Unlocked T=3 vs Trained Pass-LoRA T=3)
    print("\n[FINAL AUDIT] Running 64-task unseen paired audit (Stock T=1 vs Trained Pass-LoRA T=3) ...", flush=True)
    stock_64 = _run_eval_suite(
        model, tokenizer, full_eval_64, num_passes=1, eos_ids=eos_ids, cd_verifier=cd_verifier, runtime=args.runtime
    )
    trained_64 = _run_eval_suite(
        model,
        tokenizer,
        full_eval_64,
        num_passes=3,
        eos_ids=eos_ids,
        cd_verifier=cd_verifier,
        runtime=args.runtime,
        baseline_items=stock_64["items"],
        baseline_wall_sec=stock_64["elapsed_sec"],
    )
    final_report = {
        "steps": args.steps,
        "lora_rank": args.lora_rank,
        "gate_init_scale": args.gate_init_scale,
        "stock_t1_64": stock_64,
        "trained_pass_lora_t3_64": trained_64,
    }
    (out_dir / "final_audit_64.json").write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")
    vs64 = trained_64["vs_stock_t1"]
    print(
        f"[FINAL AUDIT 64] Stock T=1: {stock_64['passed']}/64 ({stock_64['pass_rate']*100:.1f}%, {stock_64['elapsed_sec']}s) | "
        f"Pass-LoRA T=3: {trained_64['passed']}/64 ({trained_64['pass_rate']*100:.1f}%, {trained_64['elapsed_sec']}s, "
        f"delta={vs64['delta_pp']:+.1f}pp, flips={vs64['base_only']}v{vs64['cur_only']}, McNemar p={vs64['mcnemar_p']:.4f}) | "
        f"IsoTime={vs64['iso_wall_clock_passed']}/64 | gates={trained_64['gates']}",
        flush=True,
    )
    print("[DONE] Phase-2 Pass-Specific Core LoRA RLVR + 64-task audit completed!", flush=True)


if __name__ == "__main__":
    main()
