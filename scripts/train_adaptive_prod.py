"""Tier-1 Production Trainer for Qwen4-35B-A3B-Adaptive-Looping on Apple Silicon (M5 Ultra).

Key production features:
  - 0-LoRA base preservation: freezes 99.97% of Qwen4-35B-A3B (0-VRAM mmap PLE),
    trains only 23.4 MB Open-Channel v4 Sidecar + AdaptiveDepthRouter (~75-78 GB VRAM).
  - Contrastive paired depth exploration per step (`depths = [1, 3, router_sample]`)
    so the router never suffers premature collapse to all-T=1 or all-T=3.
  - Per-bucket generous token budgets (`2048` on competition math, `768` on countdown,
    `512 x 5 turns` on multi-turn sandboxed Terminal-Bench, `128` on easy CLI anchor).
  - Periodic checkpointing (`--save-every`) + periodic held-out anti-regression eval
    (`--eval-every`) tracking Pass@1, Easy vs Hard mean depth, and wall-clock latency.
  - Full `--resume` support for unattended overnight runs on Mac Studio.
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
from mlx.utils import tree_flatten, tree_unflatten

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
from metalrl.types import RolloutBatch, Trajectory
from metalrl.verifier import CountdownVerifier

_ANS_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_ANSWER_LINE_RE = re.compile(r"(?:^|\n)\s*(?:final\s+)?answer\s*[:：]\s*(.+)", re.IGNORECASE)

BUCKET_MAX_TOKENS: dict[str, int] = {
    "dapo_math_hard": 2048,
    "aime25": 2048,
    "aime25_finals": 2048,
    "countdown_hard": 768,
    "gsm8k": 768,
    "terminal": 512,
    "simple_cli": 128,
}


def _compute_gibbs_target(
    raw_scores: list[float],
    depths: list[int],
    bucket: str,
    *,
    depth_penalty: float,
    tau: float = 0.08,
    eps_smooth: float = 0.03,
) -> tuple[list[float], list[float] | None, float]:
    """Compute conditional compute-discounted rewards and bounded Gibbs-KL target distribution q*.

    Returns `(eff_rewards, target_probs_or_None, sample_weight)`:
      - When all depths fail (`max(raw_scores) == 0`), returns `target_probs = None` (zero router update).
      - When `T>1` beats `T=1`, assigns `sample_weight = 2.5` so depth-beneficial hard prompts are never
        drowned out by easy `T=1` ties.
      - When a hard bucket happens to tie `[1, 1, 1]`, applies mild `sample_weight = 0.35`; easy anchors
        (`simple_cli`) apply full `1.0` weight toward `T=1`.
    """
    import math

    eff_r = [
        (float(s) - depth_penalty * ((d - 1) / 2.0)) if s > 0.0 else 0.0
        for s, d in zip(raw_scores, depths, strict=True)
    ]
    if max(raw_scores) <= 0.0:
        return eff_r, None, 0.0

    m = max(eff_r)
    exps = [math.exp((r - m) / tau) for r in eff_r]
    z = sum(exps)
    k = len(depths)
    q = [(1.0 - eps_smooth) * (e / z) + (eps_smooth / k) for e in exps]

    if max(raw_scores[1:]) > raw_scores[0]:
        sample_w = 2.5
    elif bucket == "simple_cli":
        sample_w = 1.0
    elif raw_scores[0] > max(raw_scores[1:]):
        sample_w = 1.0
    else:
        # All-correct tie on a hard bucket: gentle efficiency nudge without overriding domain features
        sample_w = 0.35
    return eff_r, q, sample_w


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
    if bucket in ("dapo_math_hard", "aime25", "aime25_finals", "gsm8k"):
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


def evaluate_heldout(
    model: Any,
    tokenizer: Any,
    eval_rows: list[dict[str, Any]],
    *,
    mode: str,  # "t1" | "t3" | "adaptive"
    eos_ids: set[int],
    cd_verifier: CountdownVerifier,
    runtime: str,
) -> dict[str, Any]:
    lm: LoopedQwen4LanguageModel = model.language_model
    by_bucket: dict[str, list[dict[str, Any]]] = {}
    t_start = time.perf_counter()

    for row in eval_rows:
        bucket = row["bucket"]
        t0 = time.perf_counter()
        max_tok = BUCKET_MAX_TOKENS.get(bucket, 768)
        if bucket == "terminal":
            task = _row_to_tb_task(row)
            prompt_ids = tasks_to_prompts([task], tokenizer, template_kwargs={"enable_thinking": False})[0].prompt_tokens
        else:
            _, prompt_ids = format_qwen4_prompt(tokenizer, row["prompt"], enable_thinking=False)

        probs_out: list[float] = []
        if mode == "t1":
            depth = 1
        elif mode == "t3":
            depth = 3
        else:
            depth, _, probs_out = lm.predict_depth(mx.array([prompt_ids], dtype=mx.int32), greedy=True)

        if bucket == "terminal":
            traj, score = _run_terminal_episode(
                model,
                tokenizer,
                row,
                num_passes=depth,
                max_turns=5,
                max_new_tokens=max_tok,
                temperature=0.0,
                top_p=1.0,
                eos_ids=eos_ids,
                runtime=runtime,
            )
            n_tok = len(traj.completion_tokens)
        else:
            toks, _, text, _ = _generate_single_turn(
                lm,
                tokenizer,
                prompt_ids,
                num_passes=depth,
                max_new_tokens=max_tok,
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
                "depth": int(depth),
                "probs": [round(p, 3) for p in probs_out],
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
        }

    easy_d = [x["depth"] for x in all_items if x["difficulty"] == "easy"]
    hard_d = [x["depth"] for x in all_items if x["difficulty"] == "hard"]
    tot_n = max(1, len(all_items))
    return {
        "mode": mode,
        "total_n": len(all_items),
        "overall_pass_rate": round(sum(x["pass"] for x in all_items) / tot_n, 4),
        "overall_mean_depth": round(sum(x["depth"] for x in all_items) / tot_n, 3),
        "easy_mean_depth": round(sum(easy_d) / max(1, len(easy_d)), 3),
        "hard_mean_depth": round(sum(hard_d) / max(1, len(hard_d)), 3),
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
        "by_bucket": summary_buckets,
    }


def _save_ckpt(lm: LoopedQwen4LanguageModel, out_dir: Path, step: int) -> Path:
    save_dict: dict[str, mx.array] = {}
    for k, v in tree_flatten(lm.model.sidecar.parameters()):
        save_dict[f"sidecar.{k}"] = v
    if lm.depth_router is not None:
        for k, v in tree_flatten(lm.depth_router.parameters()):
            save_dict[f"depth_router.{k}"] = v
    step_path = out_dir / f"ckpt_step_{step:04d}.safetensors"
    latest_path = out_dir / "latest_ckpt.safetensors"
    mx.save_safetensors(str(step_path), save_dict)
    mx.save_safetensors(str(latest_path), save_dict)
    (out_dir / "state.json").write_text(json.dumps({"step": step}) + "\n", encoding="utf-8")
    return step_path


def _load_ckpt(lm: LoopedQwen4LanguageModel, ckpt_path: Path) -> None:
    loaded = mx.load(str(ckpt_path))
    sc_items = [(k[len("sidecar.") :], v) for k, v in loaded.items() if k.startswith("sidecar.")]
    dr_items = [(k[len("depth_router.") :], v) for k, v in loaded.items() if k.startswith("depth_router.")]
    if sc_items:
        lm.model.sidecar.update(tree_unflatten(sc_items))
    if dr_items and lm.depth_router is not None:
        lm.depth_router.update(tree_unflatten(dr_items))
    mx.eval(lm.model.sidecar.parameters())
    if lm.depth_router is not None:
        mx.eval(lm.depth_router.parameters())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/Users/indenscale/.models/Qwen4-35B-A3B")
    parser.add_argument("--sidecar", default="/Users/indenscale/.models/Looped-Qwen4-35B-A3B/mlx/default_t3")
    parser.add_argument("--data-dir", default="data/adaptive_prod_v2")
    parser.add_argument("--out-dir", default="runs/adaptive_prod_v2")
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--depth-penalty", type=float, default=0.20)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--eval-every", type=int, default=30)
    parser.add_argument("--router-lr", type=float, default=2e-3)
    parser.add_argument("--runtime", choices=["local", "podman"], default="local")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    train_rows = [json.loads(l) for l in (data_dir / "train.jsonl").read_text().splitlines() if l.strip()]
    eval_rows = [json.loads(l) for l in (data_dir / "eval_heldout.jsonl").read_text().splitlines() if l.strip()]

    t0 = time.perf_counter()
    print(f"[INIT] Loading Qwen4-35B-A3B + Open-Channel v4 Sidecar + AdaptiveDepthRouter ...", flush=True)
    model, tokenizer, _ = load_looped_qwen4_35b(
        args.model,
        args.sidecar,
        num_passes=3,
        max_passes=3,
        adaptive_depth=True,
        train_mode="sidecar",
    )
    lm: LoopedQwen4LanguageModel = model.language_model
    tok_eos = getattr(tokenizer, "eos_token_id", 248044)
    eos_ids = {tok_eos} if isinstance(tok_eos, int) else set(tok_eos or [248044])
    cd_verifier = CountdownVerifier()
    print(
        f"[INIT] Loaded in {time.perf_counter() - t0:.1f}s | active_mem={mx.get_active_memory()/1e9:.2f}GB | "
        f"train={len(train_rows)} eval={len(eval_rows)}",
        flush=True,
    )

    start_step = 1
    if args.resume and (out_dir / "latest_ckpt.safetensors").exists() and (out_dir / "state.json").exists():
        _load_ckpt(lm, out_dir / "latest_ckpt.safetensors")
        start_step = int(json.loads((out_dir / "state.json").read_text())["step"]) + 1
        print(f"[RESUME] Loaded latest_ckpt -> resuming at step {start_step}", flush=True)

    train_cfg = TrainConfig(
        loss_type="dapo",
        loss_reduction="token",
        kl_beta=0.0,
        prompts_per_step=1,
        logprob_chunk_size=128,
        gradient_checkpointing=True,
        max_train_seq_len=3072,
        num_steps=args.steps,
        rollout=RolloutConfig(group_size=3, max_new_tokens=2048, temperature=0.7, top_p=0.95, mask_truncated=False),
        optimizer=OptimizerConfig(muon_lr=3e-5, adamw_lr=3e-4, state_bits=8, stochastic_rounding=True),
    )
    optimizer = HybridMuonAdamW(train_cfg.optimizer)
    learner = LoopedQwen4Learner(
        model,
        optimizer,
        depth_loss_weight=1.0,
        depth_entropy_coef=0.02,
        router_lr=args.router_lr,
        router_weight_decay=1e-2,
    )
    dist = init_distributed()

    # High-signal schedule: 40% multi-turn terminal (+22pp depth gain), 30% hard Olympiad math,
    # 10% hard 4-num countdown, 20% simple_cli (T=1 speed anchor).
    schedule = [
        "terminal",
        "simple_cli",
        "dapo_math_hard",
        "terminal",
        "dapo_math_hard",
        "simple_cli",
        "terminal",
        "countdown_hard",
        "dapo_math_hard",
        "terminal",
    ]
    rng = random.Random(args.seed)
    by_bucket: dict[str, list[dict[str, Any]]] = {}
    for r in train_rows:
        by_bucket.setdefault(r["bucket"], []).append(r)
    for rows in by_bucket.values():
        rng.shuffle(rows)
    cursors = {b: 0 for b in by_bucket}
    # Advance cursors cleanly if resuming
    for prev_step in range(1, start_step):
        b = schedule[(prev_step - 1) % len(schedule)]
        cursors[b] += 1

    metrics_path = out_dir / "metrics.jsonl"
    eval_hist_path = out_dir / "eval_history.jsonl"

    if start_step == 1 and not (out_dir / "ckpt_step_0000.safetensors").exists():
        _save_ckpt(lm, out_dir, 0)
        print(f"[INIT] Saved baseline checkpoint {out_dir / 'ckpt_step_0000.safetensors'}", flush=True)

    print(f"[TRAIN] Starting Tier-1 Adaptive-Looping RLVR: steps {start_step}..{args.steps}", flush=True)
    for step in range(start_step, args.steps + 1):
        step_t0 = time.perf_counter()
        bucket = schedule[(step - 1) % len(schedule)]
        pool = by_bucket[bucket]
        row = pool[cursors[bucket] % len(pool)]
        cursors[bucket] += 1
        max_tok = BUCKET_MAX_TOKENS[bucket]

        if bucket == "terminal":
            task = _row_to_tb_task(row)
            prompt_ids = tasks_to_prompts([task], tokenizer, template_kwargs={"enable_thinking": False})[0].prompt_tokens
        else:
            _, prompt_ids = format_qwen4_prompt(tokenizer, row["prompt"], enable_thinking=False)

        # Log live router distribution before contrastive head-to-head depth sweep
        _, _, router_probs = lm.predict_depth(
            mx.array([prompt_ids], dtype=mx.int32), greedy=True, temperature=1.0
        )
        # Full contrastive depth sweep [T=1, T=2, T=3]: zero exploration collapse, compares all 3 depth tiers!
        depths_plan = [1, 2, 3]

        trajs: list[Trajectory] = []
        raw_scores: list[float] = []
        eff_rewards: list[float] = []

        for chosen_d in depths_plan:
            if bucket == "terminal":
                traj, v_score = _run_terminal_episode(
                    model,
                    tokenizer,
                    row,
                    num_passes=chosen_d,
                    max_turns=5,
                    max_new_tokens=max_tok,
                    temperature=0.7,
                    top_p=0.95,
                    eos_ids=eos_ids,
                    runtime=args.runtime,
                )
                traj.metadata["chosen_depth"] = chosen_d
            else:
                toks, lps, text, fin = _generate_single_turn(
                    lm,
                    tokenizer,
                    prompt_ids,
                    num_passes=chosen_d,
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
                    metadata={"chosen_depth": chosen_d, "bucket": bucket},
                )
            raw_scores.append(float(v_score))
            trajs.append(traj)

        # Bounded Gibbs-KL target for AdaptiveDepthRouter + pure correctness advantage for Sidecar
        eff_rewards, q_target, sample_w = _compute_gibbs_target(
            raw_scores, depths_plan, bucket, depth_penalty=args.depth_penalty
        )
        mean_raw = sum(raw_scores) / len(raw_scores)
        for t, s_val, r_val in zip(trajs, raw_scores, eff_rewards, strict=True):
            t.reward = r_val
            t.advantage = s_val - mean_raw
            if q_target is not None:
                t.metadata["depth_target_probs"] = q_target
                t.metadata["depth_sample_weight"] = sample_w

        batch = RolloutBatch(step=step, trajectories=trajs)
        loss_val, lm_metrics = learner.update_with_metrics(batch, train_cfg, dist)
        peak_gb = mx.get_peak_memory() / 1e9
        step_sec = time.perf_counter() - step_t0

        rec = {
            "step": step,
            "bucket": bucket,
            "task_id": row["id"],
            "depths": depths_plan,
            "router_probs": [round(p, 3) for p in router_probs],
            "target_probs": [round(p, 3) for p in q_target] if q_target is not None else None,
            "sample_w": round(sample_w, 2),
            "raw_scores": raw_scores,
            "eff_rewards": [round(x, 3) for x in eff_rewards],
            "loss": round(float(loss_val), 5),
            "grad_norm": round(float(lm_metrics.get("grad_norm", 0.0)), 4),
            "sidecar_grad_norm": round(float(lm_metrics.get("sidecar_grad_norm", 0.0)), 4),
            "router_grad_norm": round(float(lm_metrics.get("router_grad_norm", 0.0)), 4),
            "approx_kl": round(float(lm_metrics.get("approx_kl", 0.0)), 5),
            "peak_vram_gb": round(peak_gb, 2),
            "step_sec": round(step_sec, 1),
        }
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(
            f"[step {step:03d}/{args.steps}] {bucket:14s} p={[round(p,2) for p in router_probs]} "
            f"q={[round(p,2) for p in q_target] if q_target else None} scores={raw_scores} "
            f"s_grad={rec['sidecar_grad_norm']:.3f} r_grad={rec['router_grad_norm']:.3f} "
            f"peak={peak_gb:.2f}GB ({step_sec:.1f}s)",
            flush=True,
        )

        if step % args.save_every == 0 or step == args.steps:
            ckpt = _save_ckpt(lm, out_dir, step)
            print(f"  [CKPT] Saved {ckpt}", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            print(f"  [EVAL @ step {step}] Running 24-task held-out anti-regression suite ...", flush=True)
            ev = evaluate_heldout(
                model,
                tokenizer,
                eval_rows,
                mode="adaptive",
                eos_ids=eos_ids,
                cd_verifier=cd_verifier,
                runtime=args.runtime,
            )
            ev["step"] = step
            with eval_hist_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")
            print(
                f"  [EVAL @ step {step}] pass={ev['overall_pass_rate']:.3f} "
                f"depth={ev['overall_mean_depth']:.2f} "
                f"(easy={ev['easy_mean_depth']:.2f}, hard={ev['hard_mean_depth']:.2f}) "
                f"sec={ev['elapsed_sec']}s | {ev['by_bucket']}",
                flush=True,
            )

    print("[DONE] Production Adaptive-Looping RLVR completed!", flush=True)


if __name__ == "__main__":
    main()
