"""End-to-end Looped-Qwen4-35B-A3B + Adaptive Depth RLVR training & held-out anti-regression eval.

Runs on Apple Silicon via MetalRL:
  1. Loads Qwen4-35B-A3B (0-VRAM mmap PLE offload) + Open-Channel v4 Looped Sidecar + AdaptiveDepthRouter
  2. Evaluates strictly held-out anti-regression suite BEFORE RLVR (Stock T=1 & Static Looped T=3)
  3. Runs multi-bucket DAPO RLVR (terminal + math + countdown + simple_cli) with depth-cost reward
  4. Evaluates the exact same held-out suite AFTER RLVR (Adaptive Depth) to verify gains & zero regression
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx.utils import tree_flatten

from metalrl.config import EnvConfig, OptimizerConfig, RolloutConfig, TrainConfig
from metalrl.distributed import init_distributed
from metalrl.env import TerminalBenchEnvironment, TerminalBenchTask, tasks_to_prompts
from metalrl.models.qwen4_loop import (
    LoopedQwen4LanguageModel,
    LoopedQwen4Learner,
    load_looped_qwen4_35b,
)
from metalrl.models.qwen4_moe import format_qwen4_prompt
from metalrl.optim import HybridMuonAdamW
from metalrl.rollout import AgentRolloutEngine, MLXTurnGenerator
from metalrl.rollout.decoding import async_decode_batch, prefill_tokens
from metalrl.types import PromptItem, RolloutBatch, Trajectory
from metalrl.verifier import CountdownVerifier

_ANS_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)


def _extract_answer_tag(text: str) -> str:
    matches = _ANS_RE.findall(text)
    if matches:
        return matches[-1].strip()
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _verify_single_turn(row: dict[str, Any], completion: str, cd_verifier: CountdownVerifier) -> float:
    bucket = row["bucket"]
    if bucket == "countdown":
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
    if bucket == "math":
        nums = re.findall(r"-?\d+(?:\.\d+)?", extracted.replace(",", ""))
        cand = nums[-1] if nums else extracted
        try:
            return 1.0 if abs(float(cand) - float(gold)) < 1e-4 else 0.0
        except ValueError:
            return 1.0 if cand.strip().lower() == gold.lower() else 0.0
    # simple_cli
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
) -> tuple[Trajectory, float]:
    lm: LoopedQwen4LanguageModel = model.language_model
    lm.eval()
    lm.active_num_passes = num_passes
    task = _row_to_tb_task(row)
    env_cfg = EnvConfig(
        env_type="terminal_bench",
        runtime="local",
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


def evaluate_suite(
    model: Any,
    tokenizer: Any,
    eval_rows: list[dict[str, Any]],
    *,
    mode: str,  # "t1" | "t3" | "adaptive"
    max_new_tokens: int,
    terminal_max_turns: int,
    eos_ids: set[int],
    cd_verifier: CountdownVerifier,
) -> dict[str, Any]:
    lm: LoopedQwen4LanguageModel = model.language_model
    by_bucket: dict[str, list[dict[str, Any]]] = {}
    t_start = time.perf_counter()

    for row in eval_rows:
        bucket = row["bucket"]
        t0 = time.perf_counter()
        if bucket == "terminal":
            task = _row_to_tb_task(row)
            p_item = tasks_to_prompts([task], tokenizer, template_kwargs={"enable_thinking": False})[0]
            prompt_ids = p_item.prompt_tokens
        else:
            _, prompt_ids = format_qwen4_prompt(tokenizer, row["prompt"], enable_thinking=False)

        if mode == "t1":
            depth = 1
        elif mode == "t3":
            depth = lm.model.max_passes
        else:
            depth, _, _ = lm.predict_depth(mx.array([prompt_ids], dtype=mx.int32), greedy=True)

        if bucket == "terminal":
            traj, score = _run_terminal_episode(
                model,
                tokenizer,
                row,
                num_passes=depth,
                max_turns=terminal_max_turns,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                top_p=1.0,
                eos_ids=eos_ids,
            )
            n_tok = len(traj.completion_tokens)
        else:
            toks, _, text, _ = _generate_single_turn(
                lm,
                tokenizer,
                prompt_ids,
                num_passes=depth,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                top_p=1.0,
                eos_ids=eos_ids,
            )
            score = _verify_single_turn(row, text, cd_verifier)
            n_tok = len(toks)

        by_bucket.setdefault(bucket, []).append(
            {
                "id": row["id"],
                "difficulty": row["difficulty"],
                "pass": float(score >= 0.99),
                "score": float(score),
                "depth": int(depth),
                "tokens": int(n_tok),
                "sec": round(time.perf_counter() - t0, 2),
            }
        )

    summary_buckets: dict[str, dict[str, float]] = {}
    all_items: list[dict[str, Any]] = []
    for b, items in by_bucket.items():
        all_items.extend(items)
        n = max(1, len(items))
        summary_buckets[b] = {
            "n": len(items),
            "pass_rate": round(sum(x["pass"] for x in items) / n, 4),
            "mean_depth": round(sum(x["depth"] for x in items) / n, 3),
            "mean_tokens": round(sum(x["tokens"] for x in items) / n, 1),
            "mean_sec": round(sum(x["sec"] for x in items) / n, 2),
        }

    easy_depths = [x["depth"] for x in all_items if x["difficulty"] == "easy"]
    hard_depths = [x["depth"] for x in all_items if x["difficulty"] != "easy"]
    total_n = max(1, len(all_items))
    return {
        "mode": mode,
        "total_n": len(all_items),
        "overall_pass_rate": round(sum(x["pass"] for x in all_items) / total_n, 4),
        "overall_mean_depth": round(sum(x["depth"] for x in all_items) / total_n, 3),
        "easy_mean_depth": round(sum(easy_depths) / max(1, len(easy_depths)), 3),
        "hard_mean_depth": round(sum(hard_depths) / max(1, len(hard_depths)), 3),
        "overall_mean_tokens": round(sum(x["tokens"] for x in all_items) / total_n, 1),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "by_bucket": summary_buckets,
    }


def _select_eval_subset(rows: list[dict[str, Any]], per_bucket: int) -> list[dict[str, Any]]:
    if per_bucket <= 0:
        return rows
    out: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for r in rows:
        b = r["bucket"]
        if counts.get(b, 0) < per_bucket:
            out.append(r)
            counts[b] = counts.get(b, 0) + 1
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/Users/indenscale/.models/Qwen4-35B-A3B")
    parser.add_argument(
        "--sidecar",
        default="/Users/indenscale/.models/Looped-Qwen4-35B-A3B/mlx/default_t3",
    )
    parser.add_argument("--data-dir", default="data/looped_qwen4")
    parser.add_argument("--out-dir", default="runs/looped_qwen4_adaptive")
    parser.add_argument("--train-mode", choices=["sidecar", "full"], default="sidecar")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=320)
    parser.add_argument("--terminal-max-turns", type=int, default=5)
    parser.add_argument("--depth-penalty", type=float, default=0.08)
    parser.add_argument("--eval-per-bucket", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    train_rows = [json.loads(l) for l in (data_dir / "train.jsonl").read_text().splitlines() if l.strip()]
    eval_rows_all = [
        json.loads(l) for l in (data_dir / "eval_heldout.jsonl").read_text().splitlines() if l.strip()
    ]
    eval_rows = _select_eval_subset(eval_rows_all, args.eval_per_bucket)

    t0 = time.perf_counter()
    print(f"Loading Looped-Qwen4-35B-A3B (train_mode={args.train_mode}) ...")
    model, tokenizer, _ = load_looped_qwen4_35b(
        args.model,
        args.sidecar,
        num_passes=3,
        adaptive_depth=True,
        train_mode=args.train_mode,
    )
    lm: LoopedQwen4LanguageModel = model.language_model
    tok_eos = getattr(tokenizer, "eos_token_id", 248044)
    eos_ids = {tok_eos} if isinstance(tok_eos, int) else set(tok_eos or [248044])
    cd_verifier = CountdownVerifier()
    print(
        f"Loaded in {time.perf_counter() - t0:.1f}s | active_mem={mx.get_active_memory()/1e9:.2f}GB"
    )

    # 1. Pre-RLVR Baseline Held-Out Eval (Stock T=1 & Static Looped T=3)
    print(f"\n=== Pre-RLVR Held-Out Eval ({len(eval_rows)} unseen tasks) ===")
    eval_t1 = evaluate_suite(
        model,
        tokenizer,
        eval_rows,
        mode="t1",
        max_new_tokens=args.max_tokens,
        terminal_max_turns=args.terminal_max_turns,
        eos_ids=eos_ids,
        cd_verifier=cd_verifier,
    )
    print(f"[Stock T=1]      pass={eval_t1['overall_pass_rate']:.3f} depth={eval_t1['overall_mean_depth']:.2f} sec={eval_t1['elapsed_sec']}s | {eval_t1['by_bucket']}")
    eval_t3 = evaluate_suite(
        model,
        tokenizer,
        eval_rows,
        mode="t3",
        max_new_tokens=args.max_tokens,
        terminal_max_turns=args.terminal_max_turns,
        eos_ids=eos_ids,
        cd_verifier=cd_verifier,
    )
    print(f"[Static T=3]     pass={eval_t3['overall_pass_rate']:.3f} depth={eval_t3['overall_mean_depth']:.2f} sec={eval_t3['elapsed_sec']}s | {eval_t3['by_bucket']}")

    # 2. Multi-Bucket Adaptive-Depth RLVR Training
    train_cfg = TrainConfig(
        loss_type="dapo",
        loss_reduction="token",
        kl_beta=0.0,
        prompts_per_step=1,
        logprob_chunk_size=128,
        gradient_checkpointing=True,
        max_train_seq_len=4096,
        num_steps=args.steps,
        rollout=RolloutConfig(
            group_size=args.group_size,
            max_new_tokens=args.max_tokens,
            temperature=0.7,
            top_p=0.95,
            mask_truncated=False,
        ),
        optimizer=OptimizerConfig(
            muon_lr=5e-5,
            adamw_lr=5e-4 if args.train_mode == "sidecar" else 5e-6,
            state_bits=8,
            stochastic_rounding=True,
        ),
    )
    optimizer = HybridMuonAdamW(train_cfg.optimizer)
    learner = LoopedQwen4Learner(
        model, optimizer, depth_loss_weight=1.0, depth_entropy_coef=0.01
    )
    dist = init_distributed()

    # Round-robin across buckets so every 4 steps covers all 4 buckets evenly
    rng = random.Random(args.seed)
    by_bucket_train: dict[str, list[dict[str, Any]]] = {}
    for r in train_rows:
        by_bucket_train.setdefault(r["bucket"], []).append(r)
    for b_rows in by_bucket_train.values():
        rng.shuffle(b_rows)
    bucket_order = ["terminal", "simple_cli", "countdown", "math"]
    bucket_cursors = {b: 0 for b in bucket_order}

    metrics_path = out_dir / "metrics.jsonl"
    print(f"\n=== Starting Adaptive-Depth RLVR ({args.steps} steps, G={args.group_size}) ===")
    for step in range(1, args.steps + 1):
        step_t0 = time.perf_counter()
        bucket = bucket_order[(step - 1) % len(bucket_order)]
        pool = by_bucket_train[bucket]
        row = pool[bucket_cursors[bucket] % len(pool)]
        bucket_cursors[bucket] += 1

        trajs: list[Trajectory] = []
        raw_scores: list[float] = []
        eff_rewards: list[float] = []
        depths_used: list[int] = []

        if bucket == "terminal":
            task = _row_to_tb_task(row)
            p_item = tasks_to_prompts([task], tokenizer, template_kwargs={"enable_thinking": False})[0]
            prompt_ids = p_item.prompt_tokens
        else:
            _, prompt_ids = format_qwen4_prompt(tokenizer, row["prompt"], enable_thinking=False)

        # Sample group rollouts — ensure depth exploration across T in {1, 2, 3}
        for g_idx in range(args.group_size):
            # First step per bucket forces stratified depth coverage (1, 2, 3) for clean credit assignment,
            # thereafter samples from AdaptiveDepthRouter policy
            if step <= len(bucket_order) and args.group_size == 3:
                chosen_d = g_idx + 1
            else:
                chosen_d, _, _ = lm.predict_depth(
                    mx.array([prompt_ids], dtype=mx.int32), greedy=False, temperature=1.0
                )
            depths_used.append(chosen_d)

            if bucket == "terminal":
                traj, v_score = _run_terminal_episode(
                    model,
                    tokenizer,
                    row,
                    num_passes=chosen_d,
                    max_turns=args.terminal_max_turns,
                    max_new_tokens=args.max_tokens,
                    temperature=0.7,
                    top_p=0.95,
                    eos_ids=eos_ids,
                )
                traj.metadata["chosen_depth"] = chosen_d
            else:
                toks, lps, text, fin = _generate_single_turn(
                    lm,
                    tokenizer,
                    prompt_ids,
                    num_passes=chosen_d,
                    max_new_tokens=args.max_tokens,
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
                    metadata={"chosen_depth": chosen_d, "bucket": bucket},
                )

            depth_cost = args.depth_penalty * ((chosen_d - 1) / max(1, lm.model.max_passes - 1))
            eff_r = float(v_score) - depth_cost
            traj.reward = eff_r
            raw_scores.append(float(v_score))
            eff_rewards.append(eff_r)
            trajs.append(traj)

        mean_r = sum(eff_rewards) / max(1, len(eff_rewards))
        for t, r_val in zip(trajs, eff_rewards, strict=True):
            t.advantage = r_val - mean_r

        batch = RolloutBatch(step=step, trajectories=trajs)
        loss_val, lm_metrics = learner.update_with_metrics(batch, train_cfg, dist)
        peak_gb = mx.get_peak_memory() / 1e9
        step_sec = time.perf_counter() - step_t0

        rec = {
            "step": step,
            "bucket": bucket,
            "task_id": row["id"],
            "depths": depths_used,
            "raw_scores": raw_scores,
            "eff_rewards": [round(x, 3) for x in eff_rewards],
            "mean_pass": round(sum(raw_scores) / max(1, len(raw_scores)), 3),
            "mean_depth": round(sum(depths_used) / max(1, len(depths_used)), 3),
            "loss": round(float(loss_val), 5),
            "grad_norm": round(float(lm_metrics.get("grad_norm", 0.0)), 4),
            "approx_kl": round(float(lm_metrics.get("approx_kl", 0.0)), 5),
            "peak_vram_gb": round(peak_gb, 2),
            "step_sec": round(step_sec, 2),
        }
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(
            f"step {step:02d}/{args.steps} [{bucket:10s}] depths={depths_used} "
            f"scores={raw_scores} grad={rec['grad_norm']:.4f} kl={rec['approx_kl']:.5f} "
            f"peak={peak_gb:.2f}GB ({step_sec:.1f}s)"
        )

    # Save trained sidecar + depth_router checkpoint
    save_dict: dict[str, mx.array] = {}
    for k, v in tree_flatten(lm.model.sidecar.parameters()):
        save_dict[f"sidecar.{k}"] = v
    if lm.depth_router is not None:
        for k, v in tree_flatten(lm.depth_router.parameters()):
            save_dict[f"depth_router.{k}"] = v
    mx.save_safetensors(str(out_dir / "looped_adaptive_ckpt.safetensors"), save_dict)

    # 3. Post-RLVR Held-Out Anti-Regression Eval
    print(f"\n=== Post-RLVR Held-Out Anti-Regression Eval ({len(eval_rows)} unseen tasks) ===")
    eval_post = evaluate_suite(
        model,
        tokenizer,
        eval_rows,
        mode="adaptive",
        max_new_tokens=args.max_tokens,
        terminal_max_turns=args.terminal_max_turns,
        eos_ids=eos_ids,
        cd_verifier=cd_verifier,
    )
    print(
        f"[RLVR Adaptive]  pass={eval_post['overall_pass_rate']:.3f} "
        f"depth={eval_post['overall_mean_depth']:.2f} "
        f"(easy={eval_post['easy_mean_depth']:.2f}, hard={eval_post['hard_mean_depth']:.2f}) "
        f"sec={eval_post['elapsed_sec']}s | {eval_post['by_bucket']}"
    )

    report = {
        "train_mode": args.train_mode,
        "steps": args.steps,
        "group_size": args.group_size,
        "depth_penalty": args.depth_penalty,
        "baseline_t1": eval_t1,
        "baseline_t3": eval_t3,
        "rlvr_adaptive": eval_post,
    }
    (out_dir / "eval_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\nSaved eval_report.json & checkpoint to {out_dir}")


if __name__ == "__main__":
    main()
