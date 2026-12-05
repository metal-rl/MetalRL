"""End-to-end concurrent multi-turn Terminal-Bench RLVR training script for MetalRL."""

from __future__ import annotations

import argparse
import time

import mlx.core as mx

from metalrl.checkpoint import latest_checkpoint, load_checkpoint, save_checkpoint
from metalrl.config import EnvConfig, OptimizerConfig, RolloutConfig, TrainConfig
from metalrl.env import (
    TerminalBenchEnvironment,
    builtin_terminal_bench_tasks,
    load_terminal_bench_tasks,
    tasks_to_prompts,
)
from metalrl.optim import HybridMuonAdamW
from metalrl.rollout import AgentRolloutEngine, MLXTurnGenerator
from metalrl.trainer import RLVRTrainer
from metalrl.types import PromptItem
from metalrl.verifier import EnvRewardVerifier


def _build_config(args: argparse.Namespace) -> TrainConfig:
    if args.config:
        cfg = TrainConfig.from_file(args.config, validate=False)
    else:
        cfg = TrainConfig(
            loss_type="dapo",
            loss_reduction="token",
            kl_beta=0.0,
            prompts_per_step=2,
            logprob_chunk_size=128,
            gradient_checkpointing=True,
            max_train_seq_len=16384,
            num_steps=20,
            rollout=RolloutConfig(
                group_size=4,
                max_new_tokens=1024,
                max_total_tokens=16384,
                max_turns=12,
                max_batch_size=4,
                max_concurrent_envs=8,
                prefill_chunk_size=2048,
                temperature=0.8,
                top_p=0.95,
                mask_truncated=True,
            ),
            env=EnvConfig(
                env_type="terminal_bench",
                runtime="auto",
                max_concurrent_sandboxes=8,
            ),
            optimizer=OptimizerConfig(state_bits=8, stochastic_rounding=True),
        )

    if args.model:
        cfg.model_path = args.model
    if args.steps is not None:
        cfg.num_steps = args.steps
    if args.prompts_per_step is not None:
        cfg.prompts_per_step = args.prompts_per_step
    if args.group_size is not None:
        cfg.rollout.group_size = args.group_size
    if args.max_turns is not None:
        cfg.rollout.max_turns = args.max_turns
    if args.max_tokens is not None:
        cfg.rollout.max_new_tokens = args.max_tokens
    if args.max_total_tokens is not None:
        cfg.rollout.max_total_tokens = args.max_total_tokens
    if args.max_batch_size is not None:
        cfg.rollout.max_batch_size = args.max_batch_size
    if args.max_concurrent_envs is not None:
        cfg.rollout.max_concurrent_envs = args.max_concurrent_envs
        cfg.env.max_concurrent_sandboxes = args.max_concurrent_envs
    if args.prefill_chunk_size is not None:
        cfg.rollout.prefill_chunk_size = args.prefill_chunk_size
    if args.tasks_dir is not None:
        cfg.env.tasks_dir = args.tasks_dir
    if args.task_ids:
        cfg.env.task_ids = tuple(args.task_ids)
    if args.runtime is not None:
        cfg.env.runtime = args.runtime
    if args.persistent_shell:
        cfg.env.persistent_shell = True
    if args.checkpoint_dir is not None:
        cfg.checkpoint_dir = args.checkpoint_dir
    if args.checkpoint_every is not None:
        cfg.checkpoint_every = args.checkpoint_every
    if args.log_jsonl is not None:
        cfg.log_jsonl = args.log_jsonl

    cfg.validate()
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run multi-turn Terminal-Bench RLVR training on Apple Silicon"
    )
    parser.add_argument("--config", default=None, help="Path to TOML/JSON/YAML TrainConfig")
    parser.add_argument("--model", default=None, help="Model path or Hugging Face repo id")
    parser.add_argument(
        "--model-family",
        choices=["inkling2", "qwen4", "mlx_lm"],
        default="mlx_lm",
        help="Model adapter family (use mlx_lm for MiniCPM5-15B-A2.5B, Qwen3, Llama, etc.)",
    )
    parser.add_argument("--tasks-dir", default=None, help="Terminal-Bench tasks root directory")
    parser.add_argument("--task-ids", nargs="*", default=None, help="Optional subset of task IDs")
    parser.add_argument(
        "--runtime",
        choices=["auto", "podman", "docker", "local"],
        default=None,
        help="Sandbox runtime backend",
    )
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--prompts-per-step", type=int, default=None)
    parser.add_argument("--group-size", type=int, default=None)
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--max-total-tokens", type=int, default=None)
    parser.add_argument("--max-batch-size", type=int, default=None)
    parser.add_argument("--max-concurrent-envs", type=int, default=None)
    parser.add_argument("--prefill-chunk-size", type=int, default=None)
    parser.add_argument("--no-kv-reuse", action="store_true")
    parser.add_argument(
        "--persistent-shell",
        action="store_true",
        help="Keep a stateful shell process across turns (preserves cd & env vars)",
    )
    parser.add_argument("--dequantize-experts", action="store_true")
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--checkpoint-every", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--log-jsonl", default=None)
    args = parser.parse_args()

    cfg = _build_config(args)
    if not cfg.model_path:
        parser.error("Provide --model or set model_path in --config")

    t0 = time.perf_counter()
    print(f"Loading {args.model_family} model from {cfg.model_path} ...")
    if args.model_family == "inkling2":
        from metalrl.models.inkling2_mini import Inkling2MiniLearner, load_inkling2_mini

        model, tokenizer, _ = load_inkling2_mini(
            cfg.model_path,
            dequantize_experts=args.dequantize_experts,
        )
        optimizer = HybridMuonAdamW(cfg.optimizer)
        learner = Inkling2MiniLearner(model, optimizer)
        eos_ids = {200006}
        tok_eos = getattr(tokenizer, "eos_token_id", None)
        if isinstance(tok_eos, int):
            eos_ids.add(tok_eos)
        template_kwargs = {"reasoning_effort": "none"}
        ckpt_module = model.language_model
    elif args.model_family == "qwen4":
        from metalrl.models.qwen4_moe import Qwen4FullParamLearner, load_qwen4_35b

        model, tokenizer, _ = load_qwen4_35b(cfg.model_path)
        optimizer = HybridMuonAdamW(cfg.optimizer)
        learner = Qwen4FullParamLearner(model, optimizer)
        tok_eos = getattr(tokenizer, "eos_token_id", 248044)
        eos_ids = {tok_eos} if isinstance(tok_eos, int) else set(tok_eos or [248044])
        template_kwargs = {"enable_thinking": False}
        ckpt_module = model.language_model
    else:
        from metalrl.models.mlx_lm_model import MLXLMLearner, load_mlx_lm_model

        model, tokenizer = load_mlx_lm_model(cfg.model_path)
        optimizer = HybridMuonAdamW(cfg.optimizer)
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
        template_kwargs = {}
        ckpt_module = model

    active_gb = mx.get_active_memory() / 1e9
    print(f"Loaded in {time.perf_counter() - t0:.1f}s | active_mem={active_gb:.2f}GB")

    if cfg.env.tasks_dir:
        tasks = load_terminal_bench_tasks(cfg.env.tasks_dir, task_ids=cfg.env.task_ids)
    else:
        tasks = builtin_terminal_bench_tasks()
        if cfg.env.task_ids:
            wanted = set(cfg.env.task_ids)
            tasks = [t for t in tasks if t.task_id in wanted]

    if not tasks:
        raise RuntimeError("No Terminal-Bench tasks found matching configuration")

    env = TerminalBenchEnvironment(cfg.env, tasks=tasks)
    if cfg.env.prewarm_containers > 0:
        warmed = env.prewarm(tasks)
        print(f"Pre-warmed {warmed} standby container(s) ({env.resolved_runtime})")
    print(f"Loaded {len(tasks)} Terminal-Bench tasks | sandbox_runtime={env.resolved_runtime}")

    prompts = tasks_to_prompts(tasks, tokenizer, template_kwargs=template_kwargs)
    turn_gen = MLXTurnGenerator(
        model,
        tokenizer,
        stop_strings=env.stop_strings,
        eos_token_ids=eos_ids,
        reuse_kv_cache=not args.no_kv_reuse,
    )
    rollout = AgentRolloutEngine(turn_gen, env, tokenizer)
    verifier = EnvRewardVerifier()

    start_step = 1
    if args.resume and cfg.checkpoint_dir:
        ckpt = latest_checkpoint(cfg.checkpoint_dir)
        if ckpt is not None:
            meta = load_checkpoint(ckpt, ckpt_module, optimizer)
            start_step = int(meta["step"]) + 1
            print(f"Resumed from {ckpt} -> starting at step {start_step}")

    def _on_ckpt(step: int, metrics) -> None:
        if cfg.checkpoint_dir:
            saved = save_checkpoint(
                cfg.checkpoint_dir,
                step,
                ckpt_module,
                optimizer,
                trainable_only=True,
                extra={"mean_reward": metrics.mean_reward, "loss": metrics.loss},
            )
            print(f"  [checkpoint] saved {saved}")

    trainer = RLVRTrainer(cfg, rollout, verifier, learner, on_checkpoint=_on_ckpt)

    def _prompt_provider(step: int) -> list[PromptItem]:
        n = len(prompts)
        k = min(cfg.prompts_per_step, n)
        offset = ((step - 1) * k) % n
        return [prompts[(offset + i) % n] for i in range(k)]

    def _on_step(m) -> None:
        print(
            f"[step {m.step:03d}] loss={m.loss:+.4f} reward={m.mean_reward:.4f} "
            f"turns={m.extra.get('mean_turns', 1.0):.1f} "
            f"toks={m.mean_completion_tokens:.0f} "
            f"(train={m.extra.get('mean_trainable_tokens', 0.0):.0f}) "
            f"trunc={m.extra.get('truncated_frac', 0.0):.2f} "
            f"rollout={m.rollout_seconds:.1f}s "
            f"(p50={m.extra.get('p50_traj_seconds', 0.0):.1f}s "
            f"max={m.extra.get('max_traj_seconds', 0.0):.1f}s "
            f"strag={m.extra.get('straggler_ratio', 1.0):.2f}x) "
            f"update={m.update_seconds:.1f}s peak={m.extra.get('peak_mem_gb', 0.0):.2f}GB"
        )

    try:
        trainer.train(_prompt_provider, on_step=_on_step, start_step=start_step)
    finally:
        env.close()


if __name__ == "__main__":
    main()
