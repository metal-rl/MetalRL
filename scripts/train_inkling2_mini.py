"""End-to-end RLVR training script for Inkling-2-Mini (26.4B Looped MoE) on Apple Silicon."""

from __future__ import annotations

import argparse
import time

import mlx.core as mx
from mlx.utils import tree_flatten

from metalrl.checkpoint import latest_checkpoint, load_checkpoint, save_checkpoint
from metalrl.config import OptimizerConfig, RolloutConfig, TrainConfig
from metalrl.models.inkling2_mini import (
    Inkling2MiniLearner,
    Inkling2MiniRolloutEngine,
    format_inkling2_prompt,
    load_inkling2_mini,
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
    (
        "math_0002",
        "What is the sum of all integers from 1 to 50? Put your final answer in \\boxed{...}.",
        "1275",
    ),
    (
        "math_0003",
        "If 3x + 7 = 40, what is the value of 2x - 5? Put your final answer in \\boxed{...}.",
        "17",
    ),
]


def _build_prompts(
    task: str,
    tokenizer: object,
    num_problems: int,
    reasoning_effort: str,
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
            _, token_ids = format_inkling2_prompt(
                tokenizer,
                text,
                reasoning_effort=reasoning_effort,
            )
            prompts.append(
                PromptItem(
                    prompt_id=prob.problem_id,
                    prompt_text=text,
                    prompt_tokens=token_ids,
                    ground_truth=prob,
                )
            )
        return prompts, CountdownVerifier(), ("</answer>",)

    math_rows = (
        load_hf_math_problems(
            dataset_id, subset=dataset_subset, split=dataset_split, limit=num_problems, seed=seed
        )
        if dataset_id
        else _DEFAULT_MATH_TASKS
    )
    for pid, text, gt in math_rows:
        _, token_ids = format_inkling2_prompt(
            tokenizer,
            text,
            reasoning_effort=reasoning_effort,
        )
        prompts.append(
            PromptItem(
                prompt_id=pid,
                prompt_text=text,
                prompt_tokens=token_ids,
                ground_truth=gt,
            )
        )
    return prompts, MathVerifier(), ()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Inkling-2-Mini RLVR on Apple Silicon")
    parser.add_argument(
        "--model",
        required=True,
        help="Local path or Hugging Face repo id for Inkling-2-Mini (e.g. Inkling-2-Mini-nvfp4)",
    )
    parser.add_argument("--task", choices=["countdown", "math"], default="countdown")
    parser.add_argument(
        "--dataset",
        default=None,
        help="Optional Hugging Face dataset id (e.g. Jiayi-Pan/Countdown-Tasks-3to4, openai/gsm8k)",
    )
    parser.add_argument("--dataset-subset", default=None)
    parser.add_argument("--dataset-split", default="train")
    parser.add_argument("--num-problems", type=int, default=128)
    parser.add_argument("--prompts-per-step", type=int, default=2)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--muon-lr", type=float, default=1e-5)
    parser.add_argument("--adamw-lr", type=float, default=2e-6)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--state-bits", type=int, choices=[8, 16, 32], default=8)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--reasoning-effort", default="none")
    parser.add_argument(
        "--dequantize-experts",
        action="store_true",
        help="Dequantize NVFP4/MXFP8 experts to BF16 for full 26B parameter RLVR (128GB+ Macs)",
    )
    parser.add_argument(
        "--freeze-embeddings",
        action="store_true",
        help="Freeze embed_tokens and lm_head to reduce memory further",
    )
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--checkpoint-every", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--log-jsonl", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"Loading {args.model} (dequantize_experts={args.dequantize_experts}) ...")
    model, tokenizer, _ = load_inkling2_mini(
        args.model,
        dequantize_experts=args.dequantize_experts,
        freeze_embeddings=args.freeze_embeddings,
    )
    active_gb = mx.get_active_memory() / 1e9
    print(f"Loaded in {time.perf_counter() - t0:.1f}s | active_mem={active_gb:.2f}GB")

    flat_trainable = dict(tree_flatten(model.language_model.trainable_parameters()))
    groups = classify_parameters(flat_trainable)
    muon_params = sum(flat_trainable[k].size for k in groups.muon)
    adamw_params = sum(flat_trainable[k].size for k in groups.adamw)
    print(
        f"Trainable split: muon={muon_params / 1e9:.2f}B ({len(groups.muon)} tensors) | "
        f"adamw={adamw_params / 1e9:.2f}B ({len(groups.adamw)} tensors)"
    )
    del flat_trainable

    prompts, verifier, stop_strings = _build_prompts(
        args.task,
        tokenizer,
        num_problems=args.num_problems,
        reasoning_effort=args.reasoning_effort,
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
            temperature=args.temperature,
            top_p=args.top_p,
        ),
        optimizer=OptimizerConfig(
            muon_lr=args.muon_lr,
            adamw_lr=args.adamw_lr,
            grad_clip_norm=args.grad_clip,
            state_bits=args.state_bits,
            stochastic_rounding=True,
        ),
    )

    rollout = Inkling2MiniRolloutEngine(model, tokenizer, stop_strings=stop_strings)
    optimizer = HybridMuonAdamW(cfg.optimizer)
    learner = Inkling2MiniLearner(model, optimizer)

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
            f"(muon={mu_gb:.2f}G adam={ad_gb:.2f}G)"
        )

    trainer.train(_prompt_provider, on_step=_on_step, start_step=start_step)


if __name__ == "__main__":
    main()
