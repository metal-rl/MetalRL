"""Standardized MetalRL Benchmark v1 runner and Markdown comparison CLI."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from metalrl.benchmark import (
    collect_system_info,
    compare_benchmarks,
    format_summary_markdown,
    load_benchmark_result,
    save_benchmark_result,
    summarize_benchmark_metrics,
)
from metalrl.config import TrainConfig
from metalrl.env import (
    TerminalBenchEnvironment,
    builtin_terminal_bench_tasks,
    load_terminal_bench_tasks,
    tasks_to_prompts,
)
from metalrl.optim import HybridMuonAdamW
from metalrl.rollout import AgentRolloutEngine, MLXTurnGenerator
from metalrl.trainer import RLVRTrainer
from metalrl.types import PromptItem, Trajectory
from metalrl.verifier import (
    CountdownVerifier,
    EnvRewardVerifier,
    Verifier,
    generate_countdown_problems,
    load_hf_countdown_problems,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_CONFIG_DIR = REPO_ROOT / "configs" / "benchmarks"
DEFAULT_RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"


class _ParityRewardVerifier(Verifier):
    """Deterministic reward verifier guaranteeing non-zero advantages on synthetic length stress."""

    def __init__(self) -> None:
        self._counter = 0

    def score(self, prompt: PromptItem, trajectory: Trajectory) -> float:
        del prompt, trajectory
        self._counter += 1
        return 1.0 if (self._counter % 2 == 1) else 0.0


def _discover_benchmark_configs() -> dict[str, Path]:
    if not BENCH_CONFIG_DIR.is_dir():
        return {}
    found: dict[str, Path] = {}
    for ext in ("*.yaml", "*.yml", "*.toml", "*.json"):
        for p in sorted(BENCH_CONFIG_DIR.glob(ext)):
            found.setdefault(p.stem, p)
    return dict(sorted(found.items()))


def _cmd_list() -> int:
    configs = _discover_benchmark_configs()
    if not configs:
        print(f"No benchmark configs found in {BENCH_CONFIG_DIR}")
        return 1
    print(f"{'Benchmark ID':<42} {'Tier':<5} {'Family':<10} {'Ctx':<7} {'Turns':<6} {'Workload'}")
    print("-" * 96)
    for bid, path in configs.items():
        cfg = TrainConfig.from_file(path, validate=True)
        extra = cfg.env.extra
        tier = str(extra.get("tier", "-"))
        fam = str(extra.get("model_family", "-"))
        ctx = str(cfg.rollout.max_total_tokens or cfg.rollout.max_new_tokens)
        turns = str(cfg.rollout.max_turns)
        workload = str(extra.get("workload", cfg.env.env_type))
        print(f"{bid:<42} {tier:<5} {fam:<10} {ctx:<7} {turns:<6} {workload}")
    return 0


def _load_model_stack(
    model_family: str,
    cfg: TrainConfig,
    *,
    dequantize_experts: bool = False,
) -> tuple[Any, Any, Any, Any, set[int], dict[str, Any]]:
    """Return `(model, tokenizer, single_turn_rollout, learner, eos_ids, template_kwargs)`."""
    optimizer = HybridMuonAdamW(cfg.optimizer)
    if model_family == "inkling2":
        from metalrl.models.inkling2_mini import (
            Inkling2MiniLearner,
            Inkling2MiniRolloutEngine,
            load_inkling2_mini,
        )

        model, tokenizer, _ = load_inkling2_mini(
            cfg.model_path,
            dequantize_experts=dequantize_experts,
        )
        rollout = Inkling2MiniRolloutEngine(model, tokenizer, stop_strings=cfg.rollout.stop_strings)
        learner = Inkling2MiniLearner(model, optimizer)
        eos_ids = {200006}
        tok_eos = getattr(tokenizer, "eos_token_id", None)
        if isinstance(tok_eos, int):
            eos_ids.add(tok_eos)
        return model, tokenizer, rollout, learner, eos_ids, {"reasoning_effort": "none"}

    if model_family == "qwen4":
        from metalrl.models.qwen4_moe import (
            Qwen4FullParamLearner,
            Qwen4TextRolloutEngine,
            load_qwen4_35b,
        )

        model, tokenizer, _ = load_qwen4_35b(cfg.model_path)
        rollout = Qwen4TextRolloutEngine(model, tokenizer, stop_strings=cfg.rollout.stop_strings)
        learner = Qwen4FullParamLearner(model, optimizer)
        tok_eos = getattr(tokenizer, "eos_token_id", 248044)
        eos_ids = {tok_eos} if isinstance(tok_eos, int) else set(tok_eos or [248044])
        return model, tokenizer, rollout, learner, eos_ids, {"enable_thinking": False}

    if model_family == "mlx_lm":
        from metalrl.models.mlx_lm_model import (
            MLXLMLearner,
            MLXLMRolloutEngine,
            load_mlx_lm_model,
        )

        model, tokenizer = load_mlx_lm_model(cfg.model_path)
        rollout = MLXLMRolloutEngine(model, tokenizer, stop_strings=cfg.rollout.stop_strings)
        learner = MLXLMLearner(model, optimizer)
        tok_eos = getattr(tokenizer, "eos_token_ids", None) or getattr(
            tokenizer, "eos_token_id", None
        )
        if isinstance(tok_eos, int):
            eos_ids = {tok_eos}
        elif tok_eos:
            eos_ids = {int(x) for x in tok_eos}
        else:
            eos_ids = set()
        return model, tokenizer, rollout, learner, eos_ids, {}

    raise ValueError(f"Unsupported model_family: {model_family!r}")


def _build_workload(
    workload: str,
    model_family: str,
    model: Any,
    tokenizer: Any,
    single_rollout: Any,
    eos_ids: set[int],
    template_kwargs: dict[str, Any],
    cfg: TrainConfig,
    *,
    reuse_kv_cache: bool = True,
) -> tuple[list[PromptItem], Any, Verifier]:
    extra = cfg.env.extra

    if workload in ("terminal_bench_builtin", "terminal_bench"):
        if workload == "terminal_bench" and cfg.env.tasks_dir:
            tasks = load_terminal_bench_tasks(cfg.env.tasks_dir, task_ids=cfg.env.task_ids)
        else:
            tasks = builtin_terminal_bench_tasks()
            if cfg.env.task_ids:
                wanted = set(cfg.env.task_ids)
                tasks = [t for t in tasks if t.task_id in wanted]
        if not tasks:
            raise RuntimeError(
                "No Terminal-Bench tasks found. Pass --tasks-dir or use a builtin benchmark."
            )
        env = TerminalBenchEnvironment(cfg.env, tasks=tasks)
        prompts = tasks_to_prompts(tasks, tokenizer, template_kwargs=template_kwargs)
        turn_gen = MLXTurnGenerator(
            model,
            tokenizer,
            stop_strings=env.stop_strings,
            eos_token_ids=eos_ids,
            reuse_kv_cache=reuse_kv_cache,
        )
        rollout = AgentRolloutEngine(turn_gen, env, tokenizer)
        return prompts, rollout, EnvRewardVerifier()

    if workload == "synthetic":
        prompt_len = int(extra.get("synthetic_prompt_tokens", 1024))
        base_seed = "Summarize the following system telemetry carefully:\n" + (
            "metric=ok latency_ms=12.4 active_workers=8 queue_depth=0\n" * 64
        )
        try:
            seed_ids = list(tokenizer.encode(base_seed, add_special_tokens=False))
        except TypeError:
            seed_ids = list(tokenizer.encode(base_seed))
        if not seed_ids:
            seed_ids = [1, 2, 3, 4]
        repeated = (seed_ids * ((prompt_len // len(seed_ids)) + 1))[:prompt_len]
        prompts = [
            PromptItem(
                prompt_id=f"synth_ctx{prompt_len}_{i}",
                prompt_text=f"synthetic_prompt_{prompt_len}_{i}",
                prompt_tokens=repeated,
            )
            for i in range(max(4, cfg.prompts_per_step))
        ]
        return prompts, single_rollout, _ParityRewardVerifier()

    # Default: countdown
    num_problems = int(extra.get("num_problems", 32))
    dataset_id = extra.get("dataset_id")
    if dataset_id:
        problems = load_hf_countdown_problems(str(dataset_id), limit=num_problems, seed=42)
    else:
        problems = generate_countdown_problems(num_problems, num_operands=4, seed=42)

    prompts = []
    for prob in problems:
        text = prob.format_prompt()
        if model_family == "inkling2":
            from metalrl.models.inkling2_mini import format_inkling2_prompt

            _, token_ids = format_inkling2_prompt(tokenizer, text, reasoning_effort="none")
        elif model_family == "qwen4":
            from metalrl.models.qwen4_moe import format_qwen4_prompt

            _, token_ids = format_qwen4_prompt(tokenizer, text, enable_thinking=False)
        else:
            from metalrl.models.mlx_lm_model import format_mlx_lm_prompt

            _, token_ids = format_mlx_lm_prompt(tokenizer, text)
        prompts.append(
            PromptItem(
                prompt_id=prob.problem_id,
                prompt_text=text,
                prompt_tokens=token_ids,
                ground_truth=prob,
            )
        )
    return prompts, single_rollout, CountdownVerifier()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MetalRL Benchmark Suite v1 runner")
    parser.add_argument("--list", action="store_true", help="List registered benchmark configs")
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("BASE_JSON", "CANDIDATE_JSON"),
        help="Compare two benchmark JSON files in Markdown",
    )
    parser.add_argument("--id", default=None, help="Benchmark ID from configs/benchmarks/")
    parser.add_argument("--config", default=None, help="Explicit path to a benchmark TOML config")
    parser.add_argument("--model", default=None, help="Override model path / HF repo id")
    parser.add_argument(
        "--model-family",
        choices=["inkling2", "qwen4", "mlx_lm"],
        default=None,
        help="Override model adapter family",
    )
    parser.add_argument("--tasks-dir", default=None, help="Override Terminal-Bench tasks directory")
    parser.add_argument(
        "--runtime",
        choices=["auto", "podman", "docker", "local"],
        default=None,
        help="Override sandbox runtime",
    )
    parser.add_argument("--steps", type=int, default=None, help="Override num_steps")
    parser.add_argument(
        "--max-batch-size", type=int, default=None, help="Override rollout max_batch_size"
    )
    parser.add_argument(
        "--micro-batch-size", type=int, default=None, help="Override learner micro_batch_size"
    )
    parser.add_argument("--dequantize-experts", action="store_true")
    parser.add_argument("--no-kv-reuse", action="store_true")
    parser.add_argument("--output", default=None, help="Output JSON path")
    args = parser.parse_args(argv)

    if args.list:
        return _cmd_list()

    if args.compare:
        base = load_benchmark_result(args.compare[0])
        cand = load_benchmark_result(args.compare[1])
        print(compare_benchmarks(base, cand))
        return 0

    configs = _discover_benchmark_configs()
    if args.config:
        cfg_path = Path(args.config)
    elif args.id:
        if args.id not in configs:
            parser.error(f"Unknown benchmark id {args.id!r}. Run with --list to see valid IDs.")
        cfg_path = configs[args.id]
    else:
        parser.error("Provide --list, --compare, --id, or --config")

    cfg = TrainConfig.from_file(cfg_path, validate=False)
    extra = dict(cfg.env.extra)
    benchmark_id = str(extra.get("benchmark_id") or cfg_path.stem)
    model_family = str(args.model_family or extra.get("model_family") or "mlx_lm")
    workload = str(extra.get("workload") or cfg.env.env_type)
    warmup_steps = int(extra.get("warmup_steps", 1))

    if args.model:
        cfg.model_path = args.model
    if args.tasks_dir:
        cfg.env.tasks_dir = args.tasks_dir
    if args.runtime:
        cfg.env.runtime = args.runtime
    if args.steps is not None:
        cfg.num_steps = args.steps
    if args.max_batch_size is not None:
        cfg.rollout.max_batch_size = args.max_batch_size
    if args.micro_batch_size is not None:
        cfg.micro_batch_size = args.micro_batch_size
    cfg.validate()

    print(f"Running benchmark `{benchmark_id}` ({model_family} | {workload}) ...")
    model, tokenizer, single_rollout, learner, eos_ids, tmpl_kwargs = _load_model_stack(
        model_family,
        cfg,
        dequantize_experts=args.dequantize_experts,
    )
    prompts, rollout, verifier = _build_workload(
        workload,
        model_family,
        model,
        tokenizer,
        single_rollout,
        eos_ids,
        tmpl_kwargs,
        cfg,
        reuse_kv_cache=not args.no_kv_reuse,
    )

    trainer = RLVRTrainer(cfg, rollout, verifier, learner)

    def _provider(step: int) -> list[PromptItem]:
        n = len(prompts)
        k = min(cfg.prompts_per_step, n)
        offset = ((step - 1) * k) % n
        return [prompts[(offset + i) % n] for i in range(k)]

    def _on_step(m) -> None:
        step_s = m.rollout_seconds + m.verify_seconds + m.update_seconds
        print(
            f"  [step {m.step:02d}/{cfg.num_steps}] step={step_s:.1f}s "
            f"(rollout={m.rollout_seconds:.1f}s update={m.update_seconds:.1f}s) "
            f"reward={m.mean_reward:.4f} toks={m.mean_completion_tokens:.0f} "
            f"turns={m.extra.get('mean_turns', 1.0):.1f} "
            f"kl={m.extra.get('approx_kl', 0.0):.5f} "
            f"peak={m.extra.get('peak_mem_gb', 0.0):.2f}GB"
        )

    history = trainer.train(_provider, on_step=_on_step)
    result = summarize_benchmark_metrics(
        benchmark_id,
        cfg,
        history,
        warmup_steps=warmup_steps,
        system_info=collect_system_info(),
    )

    if args.output:
        out_path = Path(args.output)
    else:
        ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        out_path = DEFAULT_RESULTS_DIR / f"{ts}_{benchmark_id}.json"

    saved = save_benchmark_result(result, out_path)
    print()
    print(format_summary_markdown(result))
    print(f"\nSaved benchmark report to: {saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
