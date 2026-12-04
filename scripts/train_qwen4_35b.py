"""End-to-end full-parameter RLVR smoke/benchmark script for Qwen4-35B-A3B on Apple Silicon."""

from __future__ import annotations

import argparse
import time

import mlx.core as mx
from mlx.utils import tree_flatten

from metalrl.config import OptimizerConfig, RolloutConfig, TrainConfig
from metalrl.models.qwen4_moe import (
    Qwen4FullParamLearner,
    Qwen4TextRolloutEngine,
    load_qwen4_35b,
)
from metalrl.optim import HybridMuonAdamW, classify_parameters
from metalrl.trainer import RLVRTrainer
from metalrl.types import PromptItem
from metalrl.verifier.svg import SVGVerifier, render_svg_to_rgb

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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Qwen4-35B-A3B full-parameter RLVR on MLX")
    parser.add_argument(
        "--model",
        required=True,
        help="Local path or Hugging Face repo id for Qwen4-35B-A3B",
    )
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--muon-lr", type=float, default=5e-6)
    parser.add_argument("--adamw-lr", type=float, default=1e-6)
    parser.add_argument("--state-bits", type=int, choices=[8, 16, 32], default=8)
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

    prompts: list[PromptItem] = []
    for pid, text, ref_svg in _TEXT_TO_SVG_TASKS:
        target_rgb = render_svg_to_rgb(ref_svg, size=256)
        assert target_rgb is not None
        messages = [{"role": "user", "content": text}]
        if hasattr(tokenizer, "apply_chat_template"):
            try:
                rendered = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                rendered = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            if "<think>" not in rendered and "</think>" not in rendered:
                rendered = rendered + "<think>\n</think>\n"
            token_ids = tokenizer.encode(rendered, add_special_tokens=False)
        else:
            token_ids = tokenizer.encode(text)
        prompts.append(
            PromptItem(
                prompt_id=pid,
                prompt_text=text,
                prompt_tokens=token_ids,
                ground_truth=target_rgb,
            )
        )

    cfg = TrainConfig(
        model_path=args.model,
        loss_type="dapo",
        kl_beta=0.0,
        num_steps=args.steps,
        logprob_chunk_size=128,
        verifier_workers=4,
        rollout=RolloutConfig(
            group_size=args.group_size,
            max_new_tokens=args.max_tokens,
            temperature=0.8,
            top_p=0.95,
        ),
        optimizer=OptimizerConfig(
            muon_lr=args.muon_lr,
            adamw_lr=args.adamw_lr,
            state_bits=args.state_bits,
            stochastic_rounding=True,
        ),
    )

    rollout = Qwen4TextRolloutEngine(model, tokenizer, stop_strings=("</svg>",))
    verifier = SVGVerifier(render_size=256)
    optimizer = HybridMuonAdamW(cfg.optimizer)
    learner = Qwen4FullParamLearner(model, optimizer)
    trainer = RLVRTrainer(cfg, rollout, verifier, learner)

    def _on_step(m) -> None:
        from metalrl.optim import QuantizedTensor8Bit

        peak_gb = mx.get_peak_memory() / 1e9
        cur_gb = mx.get_active_memory() / 1e9
        w_gb = sum(v.nbytes for _, v in tree_flatten(model.parameters())) / 1e9
        def _nbytes(v) -> int:
            if isinstance(v, QuantizedTensor8Bit):
                return v.data.nbytes + v.scales.nbytes
            return v.nbytes

        mu_gb = sum(_nbytes(v) for v in optimizer._muon_buf.values()) / 1e9
        ad_gb = (
            sum(_nbytes(v) for v in optimizer._adam_m.values())
            + sum(v.nbytes for v in optimizer._adam_v.values())
        ) / 1e9
        print(
            f"[step {m.step:03d}] loss={m.loss:+.4f} reward={m.mean_reward:.4f} "
            f"toks={m.mean_completion_tokens:.1f} "
            f"rollout={m.rollout_seconds:.1f}s verify={m.verify_seconds:.2f}s "
            f"update={m.update_seconds:.1f}s active={cur_gb:.2f}GB peak={peak_gb:.2f}GB "
            f"(weights={w_gb:.1f}G muon={mu_gb:.1f}G adam={ad_gb:.1f}G)"
        )

    trainer.train(lambda _s: prompts, on_step=_on_step)


if __name__ == "__main__":
    main()
