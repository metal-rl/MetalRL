"""End-to-end full-parameter RLVR training script for Qwen4-35B-A3B on Apple Silicon."""

from __future__ import annotations

import argparse
import time

import mlx.core as mx
from mlx.utils import tree_flatten

from metalrl.checkpoint import latest_checkpoint, load_checkpoint, save_checkpoint
from metalrl.config import OptimizerConfig, RolloutConfig, TrainConfig
from metalrl.models.qwen4_moe import (
    Qwen4FullParamLearner,
    Qwen4TextRolloutEngine,
    format_qwen4_prompt,
    load_qwen4_35b,
)
from metalrl.optim import HybridMuonAdamW, QuantizedTensor8Bit, classify_parameters
from metalrl.trainer import RLVRTrainer
from metalrl.types import PromptItem
from metalrl.verifier import (
    CountdownVerifier,
    MathVerifier,
    generate_countdown_problems,
    load_hf_countdown_problems,
    load_hf_math_problems,
)

_TEXT_TO_SVG_TASKS = [
    (
        "badge_icon",
        "Output ONLY a compact <svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 256 256'> "
        "with a light gray background, a dark blue rounded square in the center, and a yellow "
        "triangle inside it. No explanation.",
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">'
        '<rect width="256" height="256" fill="#e5e7eb"/>'
        '<rect x="44" y="44" width="168" height="168" rx="24" fill="#1e3a8a"/>'
        '<polygon points="128,76 76,176 180,176" fill="#facc15"/>'
        "</svg>",
    ),
]

_DEFAULT_MATH_TASKS = [
    (
        "math_0000",
        "A store sells notebooks for $4 each and pens for $1.50 each. "
        "Maya buys 7 notebooks and 6 pens, then gets a 10% discount on the total. "
        "How much does she pay in dollars? Put your final answer in \\boxed{...}.",
        "33.3",
    ),
    (
        "math_0001",
        "Two trains start 360 miles apart and travel toward each other. "
        "One travels at 55 mph and the other at 65 mph. "
        "After how many hours do they meet? Put your final answer in \\boxed{...}.",
        "3",
    ),
]


def _build_task(
    task: str,
    tokenizer: object,
    num_problems: int,
    seed: int,
    *,
    dataset_id: str | None = None,
    dataset_subset: str | None = None,
    dataset_split: str = "train",
) -> tuple[list[PromptItem], object, tuple[str, ...]]:
    prompts: list[PromptItem] = []
    if task == "countdown":
        if dataset_id:
            problems = load_hf_countdown_problems(
                dataset_id, split=dataset_split, limit=num_problems, seed=seed
            )
        else:
            problems = generate_countdown_problems(num_problems, num_operands=4, seed=seed)
        for prob in problems:
            text = prob.format_prompt()
            _, token_ids = format_qwen4_prompt(tokenizer, text, enable_thinking=False)
            prompts.append(
                PromptItem(
                    prompt_id=prob.problem_id,
                    prompt_text=text,
                    prompt_tokens=token_ids,
                    ground_truth=prob,
                )
            )
        return prompts, CountdownVerifier(), ("</answer>",)

    if task == "math":
        math_rows = (
            load_hf_math_problems(
                dataset_id,
                subset=dataset_subset,
                split=dataset_split,
                limit=num_problems,
                seed=seed,
            )
            if dataset_id
            else _DEFAULT_MATH_TASKS
        )
        for pid, text, gt in math_rows:
            _, token_ids = format_qwen4_prompt(tokenizer, text, enable_thinking=False)
            prompts.append(
                PromptItem(
                    prompt_id=pid,
                    prompt_text=text,
                    prompt_tokens=token_ids,
                    ground_truth=gt,
                )
            )
        return prompts, MathVerifier(), ()

    from metalrl.verifier.svg import SVGVerifier, render_svg_to_rgb

    for pid, text, ref_svg in _TEXT_TO_SVG_TASKS:
        target_rgb = render_svg_to_rgb(ref_svg, size=256)
        assert target_rgb is not None
        _, token_ids = format_qwen4_prompt(tokenizer, text, enable_thinking=False)
        prompts.append(
            PromptItem(
                prompt_id=pid,
                prompt_text=text,
                prompt_tokens=token_ids,
                ground_truth=target_rgb,
            )
        )
    return prompts, SVGVerifier(render_size=256), ("</svg>",)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Qwen4-35B-A3B full-parameter RLVR on MLX")
    parser.add_argument(
        "--model",
        required=True,
        help="Local path or Hugging Face repo id for Qwen4-35B-A3B",
    )
    parser.add_argument("--task", choices=["countdown", "math", "svg"], default="countdown")
    parser.add_argument(
        "--dataset",
        default=None,
        help="Optional Hugging Face dataset id (e.g. Jiayi-Pan/Countdown-Tasks-3to4, openai/gsm8k)",
    )
    parser.add_argument("--dataset-subset", default=None)
    parser.add_argument("--dataset-split", default="train")
    parser.add_argument("--num-problems", type=int, default=128)
    parser.add_argument("--prompts-per-step", type=int, default=1)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--muon-lr", type=float, default=5e-6)
    parser.add_argument("--adamw-lr", type=float, default=1e-6)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--state-bits", type=int, choices=[8, 16, 32], default=8)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--no-batched-rollout", action="store_true")
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--checkpoint-every", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--log-jsonl", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"Loading {args.model} ...")
    model, tokenizer, _ = load_qwen4_35b(args.model)
    active_gb = mx.get_active_memory() / 1e9
    print(f"Loaded in {time.perf_counter() - t0:.1f}s | active_mem={active_gb:.2f}GB")

    flat_trainable = dict(tree_flatten(model.language_model.trainable_parameters()))
    groups = classify_parameters(flat_trainable)
    muon_params = sum(flat_trainable[k].size for k in groups.muon)
    adamw_params = sum(flat_trainable[k].size for k in groups.adamw)
    frozen_params = sum(flat_trainable[k].size for k in groups.frozen)
    print(
        f"Trainable split: muon={muon_params / 1e9:.2f}B ({len(groups.muon)} tensors) | "
        f"adamw={adamw_params / 1e9:.2f}B ({len(groups.adamw)} tensors) | "
        f"frozen_in_lm={frozen_params / 1e9:.2f}B"
    )
    del flat_trainable

    prompts, verifier, stop_strings = _build_task(
        args.task,
        tokenizer,
        num_problems=args.num_problems,
        seed=args.seed,
        dataset_id=args.dataset,
        dataset_subset=args.dataset_subset,
        dataset_split=args.dataset_split,
    )
    print(f"Prepared {len(prompts)} {args.task} prompts.")

    cfg = TrainConfig(
        model_path=args.model,
        loss_type="dapo",
        loss_reduction="token",
        kl_beta=0.0,
        prompts_per_step=args.prompts_per_step,
        num_steps=args.steps,
        logprob_chunk_size=args.chunk_size,
        gradient_checkpointing=not args.no_grad_ckpt,
        verifier_workers=4,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_every=args.checkpoint_every,
        log_jsonl=args.log_jsonl,
        rollout=RolloutConfig(
            group_size=args.group_size,
            max_new_tokens=args.max_tokens,
            temperature=0.8,
            top_p=0.95,
        ),
        optimizer=OptimizerConfig(
            muon_lr=args.muon_lr,
            adamw_lr=args.adamw_lr,
            grad_clip_norm=args.grad_clip,
            state_bits=args.state_bits,
            stochastic_rounding=True,
        ),
    )

    rollout = Qwen4TextRolloutEngine(
        model,
        tokenizer,
        stop_strings=stop_strings,
        batched=not args.no_batched_rollout,
    )
    optimizer = HybridMuonAdamW(cfg.optimizer)
    learner = Qwen4FullParamLearner(model, optimizer)

    start_step = 1
    if args.resume and args.checkpoint_dir:
        ckpt = latest_checkpoint(args.checkpoint_dir)
        if ckpt is not None:
            meta = load_checkpoint(ckpt, model.language_model, optimizer)
            start_step = int(meta["step"]) + 1
            print(f"Resumed from {ckpt} -> starting at step {start_step}")

    def _on_ckpt(step: int, metrics) -> None:
        if args.checkpoint_dir:
            saved = save_checkpoint(
                args.checkpoint_dir,
                step,
                model.language_model,
                optimizer,
                trainable_only=True,
                extra={"mean_reward": metrics.mean_reward, "loss": metrics.loss},
            )
            print(f"  [checkpoint] saved {saved}")

    trainer = RLVRTrainer(cfg, rollout, verifier, learner, on_checkpoint=_on_ckpt)

    def _prompt_provider(step: int) -> list[PromptItem]:
        n = len(prompts)
        k = min(args.prompts_per_step, n)
        offset = ((step - 1) * k) % n
        return [prompts[(offset + i) % n] for i in range(k)]

    def _nbytes(v) -> int:
        if isinstance(v, QuantizedTensor8Bit):
            return v.data.nbytes + v.scales.nbytes
        return v.nbytes

    def _on_step(m) -> None:
        w_gb = sum(v.nbytes for _, v in tree_flatten(model.parameters())) / 1e9
        mu_gb = sum(_nbytes(v) for v in optimizer._muon_buf.values()) / 1e9
        ad_gb = (
            sum(_nbytes(v) for v in optimizer._adam_m.values())
            + sum(v.nbytes for v in optimizer._adam_v.values())
        ) / 1e9
        print(
            f"[step {m.step:03d}] loss={m.loss:+.4f} reward={m.mean_reward:.4f} "
            f"toks={m.mean_completion_tokens:.1f} gnorm={m.extra.get('grad_norm', 0.0):.3f} "
            f"clip={m.extra.get('clip_frac', 0.0):.2f} kl={m.extra.get('approx_kl', 0.0):.4f} "
            f"rollout={m.rollout_seconds:.1f}s verify={m.verify_seconds:.2f}s "
            f"update={m.update_seconds:.1f}s peak={m.extra.get('peak_mem_gb', 0.0):.2f}GB "
            f"(weights={w_gb:.1f}G muon={mu_gb:.1f}G adam={ad_gb:.1f}G)"
        )

    trainer.train(_prompt_provider, on_step=_on_step, start_step=start_step)


if __name__ == "__main__":
    main()
