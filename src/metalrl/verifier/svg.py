"""SVG rendering and visual-fidelity verifier for Unlimited-SVG RLVR."""

from __future__ import annotations

import re
from dataclasses import dataclass
from io import BytesIO

import numpy as np
import resvg_py
from PIL import Image

from metalrl.types import PromptItem, Trajectory
from metalrl.verifier.base import Verifier

_SVG_RE = re.compile(r"<svg\b[^>]*>.*?</svg>", re.DOTALL | re.IGNORECASE)


def extract_svg(text: str) -> str | None:
    """Extract the first complete `<svg>...</svg>` block from model output."""
    match = _SVG_RE.search(text)
    if match is None:
        return None
    return match.group(0)


def render_svg_to_rgb(
    svg_code: str,
    size: int = 256,
    background: str = "#ffffff",
) -> np.ndarray | None:
    """Render an SVG string into an [H, W, 3] float32 RGB array in [0, 1]."""
    try:
        png_bytes = resvg_py.svg_to_bytes(
            svg_string=svg_code,
            width=size,
            height=size,
            background=background,
            skip_system_fonts=True,
        )
    except ValueError:
        return None

    with Image.open(BytesIO(png_bytes)) as img:
        rgb = img.convert("RGB")
        if rgb.size != (size, size):
            rgb = rgb.resize((size, size), Image.Resampling.BILINEAR)
        return np.asarray(rgb, dtype=np.float32) / 255.0


def load_target_rgb(target: Image.Image | np.ndarray | str, size: int = 256) -> np.ndarray:
    """Load and normalize a reference image to [size, size, 3] float32 in [0, 1]."""
    if isinstance(target, np.ndarray):
        arr = target.astype(np.float32)
        if arr.max() > 1.0:
            arr = arr / 255.0
        if arr.shape[:2] == (size, size) and arr.ndim == 3 and arr.shape[2] == 3:
            return arr
        img = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8)).convert("RGB")
    elif isinstance(target, str):
        img = Image.open(target).convert("RGB")
    else:
        img = target.convert("RGB")

    if img.size != (size, size):
        img = img.resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def _patch_ssim(pred: np.ndarray, target: np.ndarray, patch: int = 8) -> float:
    """Fast non-overlapping patch SSIM over RGB channels."""
    h, w, c = pred.shape
    ph = (h // patch) * patch
    pw = (w // patch) * patch
    p = pred[:ph, :pw, :].reshape(ph // patch, patch, pw // patch, patch, c)
    t = target[:ph, :pw, :].reshape(ph // patch, patch, pw // patch, patch, c)

    mu_p = p.mean(axis=(1, 3))
    mu_t = t.mean(axis=(1, 3))
    var_p = ((p - mu_p[:, None, :, None, :]) ** 2).mean(axis=(1, 3))
    var_t = ((t - mu_t[:, None, :, None, :]) ** 2).mean(axis=(1, 3))
    cov = ((p - mu_p[:, None, :, None, :]) * (t - mu_t[:, None, :, None, :])).mean(axis=(1, 3))

    c1 = 0.01**2
    c2 = 0.03**2
    num = (2.0 * mu_p * mu_t + c1) * (2.0 * cov + c2)
    den = (mu_p**2 + mu_t**2 + c1) * (var_p + var_t + c2)
    return float(np.clip((num / den).mean(), 0.0, 1.0))


def _edge_similarity(pred: np.ndarray, target: np.ndarray) -> float:
    """Gradient-magnitude L1 similarity to reward crisp SVG strokes and boundaries."""
    dx_p = np.abs(pred[:, 1:, :] - pred[:, :-1, :])
    dx_t = np.abs(target[:, 1:, :] - target[:, :-1, :])
    dy_p = np.abs(pred[1:, :, :] - pred[:-1, :, :])
    dy_t = np.abs(target[1:, :, :] - target[:-1, :, :])
    err = 0.5 * (np.abs(dx_p - dx_t).mean() + np.abs(dy_p - dy_t).mean())
    return float(np.clip(1.0 - err, 0.0, 1.0))


@dataclass(slots=True)
class SVGRewardWeights:
    """Weights combining syntax validity and multi-level visual fidelity."""

    valid: float = 0.1
    l1: float = 0.35
    ssim: float = 0.35
    edge: float = 0.20
    max_chars_before_penalty: int = 24000
    length_penalty_scale: float = 0.05


class SVGVerifier(Verifier):
    """Renders generated SVG code and scores visual fidelity against the target image."""

    def __init__(
        self,
        render_size: int = 256,
        background: str = "#ffffff",
        weights: SVGRewardWeights | None = None,
    ) -> None:
        self.render_size = render_size
        self.background = background
        self.weights = weights if weights is not None else SVGRewardWeights()

    def score(self, prompt: PromptItem, trajectory: Trajectory) -> float:
        svg_code = extract_svg(trajectory.completion_text)
        if svg_code is None:
            trajectory.metadata["valid_svg"] = 0.0
            return 0.0

        pred_rgb = render_svg_to_rgb(svg_code, size=self.render_size, background=self.background)
        if pred_rgb is None:
            trajectory.metadata["valid_svg"] = 0.0
            return 0.0

        target_rgb = load_target_rgb(prompt.ground_truth, size=self.render_size)
        l1_sim = float(np.clip(1.0 - np.abs(pred_rgb - target_rgb).mean(), 0.0, 1.0))
        ssim = _patch_ssim(pred_rgb, target_rgb)
        edge_sim = _edge_similarity(pred_rgb, target_rgb)

        w = self.weights
        over_chars = max(0, len(svg_code) - w.max_chars_before_penalty)
        len_pen = w.length_penalty_scale * (over_chars / max(1, w.max_chars_before_penalty))

        reward = w.valid + w.l1 * l1_sim + w.ssim * ssim + w.edge * edge_sim - len_pen
        trajectory.metadata["valid_svg"] = 1.0
        trajectory.metadata["l1_sim"] = l1_sim
        trajectory.metadata["ssim"] = ssim
        trajectory.metadata["edge_sim"] = edge_sim
        return float(max(0.0, reward))
