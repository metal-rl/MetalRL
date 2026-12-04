"""End-to-end smoke/training script for Unlimited-SVG full-parameter RLVR on Apple Silicon."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mlx.core as mx
from PIL import Image

from metalrl.config import OptimizerConfig, RolloutConfig, TrainConfig
from metalrl.models.unlimited_svg import (
    UnlimitedSVGLearner,
    UnlimitedSVGRolloutEngine,
    load_unlimited_svg,
    prepare_svg_prompt,
)
from metalrl.optim import HybridMuonAdamW
from metalrl.trainer import RLVRTrainer
from metalrl.verifier.svg import SVGVerifier, render_svg_to_rgb

_DEMO_SVGS = [
    (
        "red_circle",
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">'
        '<rect width="256" height="256" fill="#ffffff"/>'
        '<circle cx="128" cy="128" r="80" fill="#e63946"/>'
        "</svg>",
    ),
    (
        "blue_badge",
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">'
        '<rect width="256" height="256" fill="#ffffff"/>'
        '<rect x="36" y="36" width="184" height="184" rx="28" fill="#1d3557"/>'
        '<circle cx="128" cy="128" r="44" fill="#f1faee"/>'
        "</svg>",
    ),
]


def _load_demo_images(image_dir: str | None) -> list[tuple[str, Image.Image]]:
    if image_dir is not None:
        paths = sorted(
            p for p in Path(image_dir).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
        return [(p.stem, Image.open(p).convert("RGB")) for p in paths]

    items: list[tuple[str, Image.Image]] = []
    for name, svg in _DEMO_SVGS:
        rgb = render_svg_to_rgb(svg, size=512)
        assert rgb is not None
        img = Image.fromarray((rgb * 255.0).clip(0, 255).astype("uint8"), mode="RGB")
        items.append((name, img))
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Unlimited-SVG full-parameter RLVR on MLX")
    parser.add_argument("--model", default="baidu/Unlimited-SVG", help="HF repo or local path")
    parser.add_argument("--image-dir", default=None, help="Directory of PNG/JPG images")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--muon-lr", type=float, default=1e-5)
    parser.add_argument("--adamw-lr", type=float, default=2e-6)
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"Loading {args.model} ...")
    model, processor, model_cfg = load_unlimited_svg(args.model)
    active_gb = mx.get_active_memory() / 1e9
    print(f"Loaded in {time.perf_counter() - t0:.1f}s | active_mem={active_gb:.2f}GB")

    images = _load_demo_images(args.image_dir)
    prompts = [
        prepare_svg_prompt(model, processor, model_cfg, prompt_id=name, image=img)
        for name, img in images
    ]
    print(f"Prepared {len(prompts)} cached vision prompts.")

    cfg = TrainConfig(
        model_path=args.model,
        loss_type="dapo",
        kl_beta=0.0,
        num_steps=args.steps,
        logprob_chunk_size=256,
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
        ),
    )

    tokenizer = getattr(processor, "tokenizer", processor)
    rollout = UnlimitedSVGRolloutEngine(model, tokenizer)
    verifier = SVGVerifier(render_size=256)
    optimizer = HybridMuonAdamW(cfg.optimizer)
    learner = UnlimitedSVGLearner(model, optimizer)
    trainer = RLVRTrainer(cfg, rollout, verifier, learner)

    def _on_step(m) -> None:
        peak_gb = mx.get_peak_memory() / 1e9
        print(
            f"[step {m.step:03d}] loss={m.loss:+.4f} reward={m.mean_reward:.4f} "
            f"toks={m.mean_completion_tokens:.1f} "
            f"rollout={m.rollout_seconds:.1f}s verify={m.verify_seconds:.2f}s "
            f"update={m.update_seconds:.1f}s peak_mem={peak_gb:.2f}GB"
        )

    trainer.train(lambda _s: prompts, on_step=_on_step)


if __name__ == "__main__":
    main()
