"""Generate a publication-grade 3-panel SVG training curve from a MetalRL JSONL metrics log."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _polyline(
    xs: list[float],
    ys: list[float],
    x0: float,
    y0: float,
    w: float,
    h: float,
    ymin: float,
    ymax: float,
) -> str:
    if not xs:
        return ""
    xmin, xmax = min(xs), max(xs)
    xspan = max(1e-9, xmax - xmin)
    yspan = max(1e-9, ymax - ymin)
    pts = []
    for x, y in zip(xs, ys, strict=True):
        clamped = min(max(y, ymin), ymax)
        px = x0 + (x - xmin) / xspan * w
        py = y0 + h - (clamped - ymin) / yspan * h
        pts.append(f"{px:.1f},{py:.1f}")
    return " ".join(pts)


def _moving_avg(vals: list[float], window: int = 5) -> list[float]:
    out: list[float] = []
    for i in range(len(vals)):
        lo = max(0, i - window + 1)
        out.append(sum(vals[lo : i + 1]) / (i - lo + 1))
    return out


def render_svg(records: list[dict], title: str, subtitle: str = "") -> str:
    steps = [float(r["step"]) for r in records]
    rewards = [float(r["mean_reward"]) for r in records]
    losses = [float(r["loss"]) for r in records]
    toks = [float(r["mean_completion_tokens"]) for r in records]
    kls = [float(r.get("extra", {}).get("approx_kl", 0.0)) for r in records]
    peaks = [float(r.get("extra", {}).get("peak_mem_gb", 0.0)) for r in records]

    r_ma = _moving_avg(rewards, window=5)
    l_ma = _moving_avg(losses, window=5)
    t_ma = _moving_avg(toks, window=5)

    # Panel geometry (3 panels across 1080px)
    pw, ph = 290.0, 175.0
    y0 = 84.0
    p1x, p2x, p3x = 64.0, 412.0, 760.0

    # Reward range [0, 1]
    r_pts = _polyline(steps, rewards, p1x, y0, pw, ph, 0.0, 1.0)
    r_ma_pts = _polyline(steps, r_ma, p1x, y0, pw, ph, 0.0, 1.0)

    # Loss range (symmetric padding around observed min/max)
    l_lo_raw = min(losses) if losses else -0.1
    l_hi_raw = max(losses) if losses else 0.1
    l_pad = max(0.02, (l_hi_raw - l_lo_raw) * 0.15)
    l_min = l_lo_raw - l_pad
    l_max = l_hi_raw + l_pad
    l_pts = _polyline(steps, losses, p2x, y0, pw, ph, l_min, l_max)
    l_ma_pts = _polyline(steps, l_ma, p2x, y0, pw, ph, l_min, l_max)
    l_zero_y = y0 + ph - (0.0 - l_min) / max(1e-9, l_max - l_min) * ph
    show_l_zero = y0 <= l_zero_y <= y0 + ph

    # Completion tokens range
    t_max = max(max(toks) * 1.15, 32.0) if toks else 256.0
    t_pts = _polyline(steps, toks, p3x, y0, pw, ph, 0.0, t_max)
    t_ma_pts = _polyline(steps, t_ma, p3x, y0, pw, ph, 0.0, t_max)

    peak_max = max(peaks) if peaks else 0.0
    mean_kl = sum(kls) / max(1, len(kls))
    q = max(1, min(5, len(rewards) // 3))
    r_start = sum(rewards[:q]) / q
    r_end = sum(rewards[-q:]) / q
    s_lo, s_hi = int(min(steps)), int(max(steps))

    sans = "-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif"
    mono = "ui-monospace,SFMono-Regular,Menlo,monospace"
    stats_line = (
        f"steps={len(records)} | reward: {r_start:.3f} -&gt; {r_end:.3f} | "
        f"mean_kl={mean_kl:.4f} | peak_vram={peak_max:.1f} GB"
    )
    sub_text = subtitle or stats_line

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1088 316" width="1088" height="316">',
        '  <rect width="1088" height="316" rx="14" fill="#0d1117"/>',
        '  <rect x="1" y="1" width="1086" height="314" rx="13" fill="none" stroke="#21262d"/>',
        f'  <text x="30" y="34" fill="#f0f6fc" font-family="{sans}" '
        f'font-size="17" font-weight="600">{title}</text>',
        f'  <text x="30" y="54" fill="#8b949e" font-family="{mono}" '
        f'font-size="11.5">{sub_text}</text>',
        f'  <text x="1058" y="34" text-anchor="end" fill="#58a6ff" font-family="{mono}" '
        f'font-size="11.5">{stats_line}</text>',
        # Panel 1: Reward
        f'  <rect x="{p1x}" y="{y0}" width="{pw}" height="{ph}" rx="6" '
        'fill="#161b22" stroke="#30363d"/>',
        f'  <line x1="{p1x}" y1="{y0 + ph * 0.5:.1f}" x2="{p1x + pw}" '
        f'y2="{y0 + ph * 0.5:.1f}" stroke="#262c36" stroke-dasharray="4 4"/>',
        f'  <text x="{p1x}" y="{y0 - 8}" fill="#e6edf3" font-family="{mono}" '
        'font-size="11.5" font-weight="600">Mean Reward (5-step MA)</text>',
        f'  <text x="{p1x - 8}" y="{y0 + 5}" text-anchor="end" fill="#8b949e" '
        f'font-family="{mono}" font-size="10">1.0</text>',
        f'  <text x="{p1x - 8}" y="{y0 + ph * 0.5 + 4:.1f}" text-anchor="end" fill="#8b949e" '
        f'font-family="{mono}" font-size="10">0.5</text>',
        f'  <text x="{p1x - 8}" y="{y0 + ph + 3}" text-anchor="end" fill="#8b949e" '
        f'font-family="{mono}" font-size="10">0.0</text>',
        f'  <polyline fill="none" stroke="#58a6ff" stroke-opacity="0.38" '
        f'stroke-width="1.5" points="{r_pts}"/>',
        f'  <polyline fill="none" stroke="#3fb950" stroke-width="2.6" points="{r_ma_pts}"/>',
        # Panel 2: RLVR Policy Loss
        f'  <rect x="{p2x}" y="{y0}" width="{pw}" height="{ph}" rx="6" '
        'fill="#161b22" stroke="#30363d"/>',
    ]
    if show_l_zero:
        lines.append(
            f'  <line x1="{p2x}" y1="{l_zero_y:.1f}" x2="{p2x + pw}" '
            f'y2="{l_zero_y:.1f}" stroke="#30363d" stroke-dasharray="4 4"/>'
        )
    lines.extend(
        [
            f'  <text x="{p2x}" y="{y0 - 8}" fill="#e6edf3" font-family="{mono}" '
            'font-size="11.5" font-weight="600">DAPO Policy Loss (5-step MA)</text>',
            f'  <text x="{p2x - 8}" y="{y0 + 5}" text-anchor="end" fill="#8b949e" '
            f'font-family="{mono}" font-size="10">{l_max:+.2f}</text>',
            f'  <text x="{p2x - 8}" y="{y0 + ph + 3}" text-anchor="end" fill="#8b949e" '
            f'font-family="{mono}" font-size="10">{l_min:+.2f}</text>',
            f'  <polyline fill="none" stroke="#bc8cff" stroke-opacity="0.38" '
            f'stroke-width="1.5" points="{l_pts}"/>',
            f'  <polyline fill="none" stroke="#a371f7" stroke-width="2.6" points="{l_ma_pts}"/>',
            # Panel 3: Completion Tokens
            f'  <rect x="{p3x}" y="{y0}" width="{pw}" height="{ph}" rx="6" '
            'fill="#161b22" stroke="#30363d"/>',
            f'  <text x="{p3x}" y="{y0 - 8}" fill="#e6edf3" font-family="{mono}" '
            'font-size="11.5" font-weight="600">Mean Completion Tokens</text>',
            f'  <text x="{p3x - 8}" y="{y0 + 5}" text-anchor="end" fill="#8b949e" '
            f'font-family="{mono}" font-size="10">{int(t_max)}</text>',
            f'  <text x="{p3x - 8}" y="{y0 + ph + 3}" text-anchor="end" fill="#8b949e" '
            f'font-family="{mono}" font-size="10">0</text>',
            f'  <polyline fill="none" stroke="#f0883e" stroke-opacity="0.38" '
            f'stroke-width="1.5" points="{t_pts}"/>',
            f'  <polyline fill="none" stroke="#d29922" stroke-width="2.4" points="{t_ma_pts}"/>',
            # X-axis labels
            f'  <text x="{p1x + pw / 2:.1f}" y="{y0 + ph + 28}" text-anchor="middle" '
            f'fill="#8b949e" font-family="{mono}" font-size="11">Step ({s_lo}..{s_hi})</text>',
            f'  <text x="{p2x + pw / 2:.1f}" y="{y0 + ph + 28}" text-anchor="middle" '
            f'fill="#8b949e" font-family="{mono}" font-size="11">Step ({s_lo}..{s_hi})</text>',
            f'  <text x="{p3x + pw / 2:.1f}" y="{y0 + ph + 28}" text-anchor="middle" '
            f'fill="#8b949e" font-family="{mono}" font-size="11">Step ({s_lo}..{s_hi})</text>',
            "</svg>",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 3-panel SVG training curve from JSONL")
    parser.add_argument("jsonl", help="Path to metrics.jsonl")
    parser.add_argument("-o", "--output", required=True, help="Output SVG path")
    parser.add_argument("--title", default="MetalRL RLVR Training Curve")
    parser.add_argument("--subtitle", default="")
    args = parser.parse_args()

    lines = Path(args.jsonl).read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines if line.strip()]
    if not records:
        raise SystemExit("No records found in JSONL file.")
    svg = render_svg(records, title=args.title, subtitle=args.subtitle)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")
    print(f"Wrote {out_path} ({len(records)} steps)")


if __name__ == "__main__":
    main()
