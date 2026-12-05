"""Standardized benchmark aggregation, hardware telemetry, and Markdown diff reporting."""

from __future__ import annotations

import json
import platform
import subprocess
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlx.core as mx

from metalrl import __version__
from metalrl.config import TrainConfig
from metalrl.env.terminal_bench import detect_container_runtime
from metalrl.types import TrainMetrics


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3.0,
        )
        return out.strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def collect_system_info() -> dict[str, Any]:
    """Capture Apple Silicon, MLX, Python, git, and sandbox runtime metadata."""
    info = mx.device_info()
    mem_bytes = int(info.get("memory_size", 0))
    ws_bytes = int(info.get("max_recommended_working_set_size", 0))
    return {
        "metalrl_version": __version__,
        "git_sha": _git_sha(),
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "machine": platform.machine(),
        "mlx_version": mx.__version__,
        "architecture": str(info.get("architecture", "unknown")),
        "unified_mem_gb": round(mem_bytes / (1024**3), 2) if mem_bytes else 0.0,
        "mlx_working_set_gb": round(ws_bytes / (1024**3), 2) if ws_bytes else 0.0,
        "sandbox_runtime": detect_container_runtime("auto") or "local",
    }


def _mean(vals: Sequence[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def summarize_benchmark_metrics(
    benchmark_id: str,
    config: TrainConfig,
    history: Sequence[TrainMetrics],
    *,
    warmup_steps: int = 1,
    system_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate per-step `TrainMetrics` into a standardized MetalRL benchmark report."""
    sys_info = system_info if system_info is not None else collect_system_info()
    eff_warmup = warmup_steps if len(history) > warmup_steps else 0
    measured = list(history[eff_warmup:])
    trajs_per_step = max(1, config.prompts_per_step * config.rollout.group_size)

    rollout_s_list = [m.rollout_seconds for m in measured]
    verify_s_list = [m.verify_seconds for m in measured]
    update_s_list = [m.update_seconds for m in measured]
    step_s_list = [m.rollout_seconds + m.verify_seconds + m.update_seconds for m in measured]

    mean_comp_toks = _mean([m.mean_completion_tokens for m in measured])
    mean_train_toks = _mean(
        [m.extra.get("mean_trainable_tokens", m.mean_completion_tokens) for m in measured]
    )

    total_rollout_s = sum(rollout_s_list)
    total_step_s = sum(step_s_list)
    total_comp_toks = sum(m.mean_completion_tokens * trajs_per_step for m in measured)
    total_train_toks = sum(
        m.extra.get("mean_trainable_tokens", m.mean_completion_tokens)
        * m.extra.get("active_trajs", float(trajs_per_step))
        for m in measured
    )
    active_update_s = sum(
        m.update_seconds
        for m in measured
        if m.extra.get("active_trajs", float(trajs_per_step)) > 0.0
    )

    rollout_tok_s = total_comp_toks / total_rollout_s if total_rollout_s > 0.0 else 0.0
    train_tok_s = (
        total_train_toks / active_update_s
        if total_train_toks > 0.0 and active_update_s > 1e-3
        else 0.0
    )
    e2e_train_tok_s = total_train_toks / total_step_s if total_step_s > 0.0 else 0.0

    peak_mem_gb = max((m.extra.get("peak_mem_gb", 0.0) for m in history), default=0.0)
    active_mem_gb = _mean([m.extra.get("active_mem_gb", 0.0) for m in measured])

    step1 = history[0] if history else None
    step1_ratio = float(step1.extra.get("ratio_mean", 1.0)) if step1 is not None else 1.0
    step1_kl = float(step1.extra.get("approx_kl", 0.0)) if step1 is not None else 0.0
    step1_active = float(step1.extra.get("active_trajs", 0.0)) if step1 is not None else 0.0

    summary: dict[str, float] = {
        "measured_steps": float(len(measured)),
        "warmup_steps": float(eff_warmup),
        "step_s": _mean(step_s_list),
        "rollout_s": _mean(rollout_s_list),
        "verify_s": _mean(verify_s_list),
        "update_s": _mean(update_s_list),
        "rollout_tok_s": rollout_tok_s,
        "train_tok_s": train_tok_s,
        "e2e_train_tok_s": e2e_train_tok_s,
        "mean_completion_tokens": mean_comp_toks,
        "mean_trainable_tokens": mean_train_toks,
        "trainable_token_ratio": mean_train_toks / max(mean_comp_toks, 1e-6)
        if mean_comp_toks > 0.0
        else 0.0,
        "mean_turns": _mean([m.extra.get("mean_turns", 1.0) for m in measured]),
        "truncated_frac": _mean([m.extra.get("truncated_frac", 0.0) for m in measured]),
        "p50_traj_s": _mean([m.extra.get("p50_traj_seconds", 0.0) for m in measured]),
        "max_traj_s": _mean([m.extra.get("max_traj_seconds", 0.0) for m in measured]),
        "straggler_ratio": _mean([m.extra.get("straggler_ratio", 1.0) for m in measured]),
        "gen_seconds_sum": _mean([m.extra.get("gen_seconds_sum", 0.0) for m in measured]),
        "env_seconds_sum": _mean([m.extra.get("env_seconds_sum", 0.0) for m in measured]),
        "peak_mem_gb": peak_mem_gb,
        "active_mem_gb": active_mem_gb,
        "mean_reward": _mean([m.mean_reward for m in measured]),
        "approx_kl": _mean([m.extra.get("approx_kl", 0.0) for m in measured]),
        "ratio_mean": _mean([m.extra.get("ratio_mean", 1.0) for m in measured]),
        "clip_frac": _mean([m.extra.get("clip_frac", 0.0) for m in measured]),
        "grad_norm": _mean([m.extra.get("grad_norm", 0.0) for m in measured]),
        "zero_adv_frac": _mean([m.extra.get("zero_adv_frac", 0.0) for m in measured]),
    }

    gates = {
        "step1_active_trajs": step1_active,
        "step1_ratio_mean": step1_ratio,
        "step1_approx_kl": step1_kl,
        "on_policy_ratio_ok": (step1_active == 0.0) or (abs(step1_ratio - 1.0) <= 0.05),
        "on_policy_kl_ok": (step1_active == 0.0) or (step1_kl <= 0.02),
    }

    verl_metrics: dict[str, float] = {
        "timing_s/gen": summary["rollout_s"],
        "timing_s/verify": summary["verify_s"],
        "timing_s/update_actor": summary["update_s"],
        "timing_s/step": summary["step_s"],
        "perf/throughput": summary["e2e_train_tok_s"],
        "perf/rollout_throughput": summary["rollout_tok_s"],
        "perf/train_throughput": summary["train_tok_s"],
        "perf/max_memory_allocated_gb": summary["peak_mem_gb"],
        "critic/rewards/mean": summary["mean_reward"],
        "actor/ppo_kl": summary["approx_kl"],
        "actor/pg_clipfrac": summary["clip_frac"],
        "actor/grad_norm": summary["grad_norm"],
        "response_length/mean": summary["mean_completion_tokens"],
        "response_length/trainable_mean": summary["mean_trainable_tokens"],
        "response_length/clip_ratio": summary["truncated_frac"],
        "multi_turn/mean_turns": summary["mean_turns"],
        "multi_turn/p50_traj_s": summary["p50_traj_s"],
        "multi_turn/max_traj_s": summary["max_traj_s"],
        "multi_turn/straggler_ratio": summary["straggler_ratio"],
    }

    return {
        "schema_version": 1,
        "benchmark_id": benchmark_id,
        "system": sys_info,
        "config": config.to_verl_dict(),
        "summary": summary,
        "verl_metrics": verl_metrics,
        "gates": gates,
        "steps": [asdict(m) for m in history],
    }


def save_benchmark_result(result: dict[str, Any], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


def load_benchmark_result(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


_COMPARE_FIELDS: tuple[tuple[str, str, str, bool | None], ...] = (
    # (key, label, fmt, higher_is_better)
    ("step_s", "Step Time (s)", "{:.2f}", False),
    ("rollout_s", "Rollout Time (s)", "{:.2f}", False),
    ("update_s", "Update Time (s)", "{:.2f}", False),
    ("rollout_tok_s", "Rollout Throughput (tok/s)", "{:.1f}", True),
    ("train_tok_s", "Train Throughput (tok/s)", "{:.1f}", True),
    ("e2e_train_tok_s", "E2E Train Throughput (tok/s)", "{:.1f}", True),
    ("peak_mem_gb", "Peak UMA Memory (GB)", "{:.2f}", False),
    ("mean_turns", "Mean Turns", "{:.2f}", None),
    ("straggler_ratio", "Straggler Ratio (max/p50)", "{:.2f}x", False),
    ("truncated_frac", "Truncated Fraction", "{:.3f}", False),
    ("mean_reward", "Mean Reward", "{:.4f}", True),
    ("approx_kl", "Approx KL", "{:.5f}", False),
)


def format_summary_markdown(result: dict[str, Any]) -> str:
    """Format a single benchmark report as a compact Markdown table."""
    bid = result.get("benchmark_id", "unknown")
    sys_info = result.get("system", {})
    s = result.get("summary", {})
    gates = result.get("gates", {})

    header = (
        f"### Benchmark: `{bid}`\n"
        f"- Host: `{sys_info.get('architecture', 'unknown')}` "
        f"({sys_info.get('unified_mem_gb', 0.0):.1f} GB UMA) | "
        f"MLX `{sys_info.get('mlx_version', '?')}` | "
        f"git `{sys_info.get('git_sha', '?')}` | "
        f"sandbox `{sys_info.get('sandbox_runtime', '?')}`\n"
        f"- Gates: ratio_ok=`{gates.get('on_policy_ratio_ok')}` "
        f"(step1={gates.get('step1_ratio_mean', 1.0):.4f}), "
        f"kl_ok=`{gates.get('on_policy_kl_ok')}` "
        f"(step1={gates.get('step1_approx_kl', 0.0):.5f})\n\n"
        "| Metric | Value |\n| :--- | ---: |"
    )
    rows = [header]
    for key, label, fmt, _ in _COMPARE_FIELDS:
        val = float(s.get(key, 0.0))
        rows.append(f"| {label} | {fmt.format(val)} |")
    return "\n".join(rows)


def compare_benchmarks(base: dict[str, Any], candidate: dict[str, Any]) -> str:
    """Render a Markdown comparison table between a baseline and candidate benchmark JSON."""
    b_id = base.get("benchmark_id", "base")
    c_id = candidate.get("benchmark_id", "candidate")
    b_sha = base.get("system", {}).get("git_sha", "?")
    c_sha = candidate.get("system", {}).get("git_sha", "?")
    bs = base.get("summary", {})
    cs = candidate.get("summary", {})

    lines = [
        f"### Benchmark Comparison: `{b_id}` (`{b_sha}`) vs `{c_id}` (`{c_sha}`)\n",
        "| Metric | Baseline | Candidate | Delta | Change |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for key, label, fmt, higher_is_better in _COMPARE_FIELDS:
        bv = float(bs.get(key, 0.0))
        cv = float(cs.get(key, 0.0))
        diff = cv - bv
        if abs(bv) > 1e-9:
            pct = (diff / abs(bv)) * 100.0
            pct_str = f"{pct:+.1f}%"
        else:
            pct_str = "n/a"

        tag = ""
        if higher_is_better is not None and abs(diff) > 1e-9:
            improved = (diff > 0) if higher_is_better else (diff < 0)
            tag = " (better)" if improved else " (worse)"

        diff_str = f"{diff:+.3f}" if abs(diff) < 10.0 else f"{diff:+.1f}"
        lines.append(
            f"| {label} | {fmt.format(bv)} | {fmt.format(cv)} | {diff_str} | {pct_str}{tag} |"
        )
    return "\n".join(lines)
