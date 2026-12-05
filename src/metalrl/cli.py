"""Command-line interface for MetalRL."""

from __future__ import annotations

import argparse
import platform
import subprocess
import sys

import mlx.core as mx

from metalrl import __version__
from metalrl.config import TrainConfig
from metalrl.env.terminal_bench import detect_container_runtime


def _sysctl_int(key: str) -> int | None:
    try:
        out = subprocess.check_output(["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL)
        return int(out.strip())
    except (subprocess.SubprocessError, ValueError):
        return None


def _cmd_info() -> int:
    info = mx.device_info()
    wired_mb = _sysctl_int("iogpu.wired_limit_mb")
    mem_bytes = info.get("memory_size", 0)
    max_rec_bytes = info.get("max_recommended_working_set_size", 0)
    container_rt = detect_container_runtime("auto") or "local-only (no podman/docker daemon)"

    print(f"MetalRL v{__version__}")
    print(f"Python:           {platform.python_version()} ({platform.machine()})")
    print(f"MLX:              {mx.__version__}")
    print(f"Default Device:   {mx.default_device()}")
    print(f"Architecture:     {info.get('architecture', 'unknown')}")
    if mem_bytes:
        print(f"Unified Memory:   {mem_bytes / (1024**3):.1f} GiB")
    if max_rec_bytes:
        print(f"MLX Working Set:  {max_rec_bytes / (1024**3):.1f} GiB")
    if wired_mb is not None:
        print(f"Wired GPU Limit:  {wired_mb / 1024:.1f} GiB (iogpu.wired_limit_mb={wired_mb})")
    print(f"Distributed:      available={mx.distributed.is_available()}")
    print(f"Sandbox Runtime:  {container_rt}")
    return 0


def _cmd_validate_config(path: str) -> int:
    cfg = TrainConfig.from_file(path, validate=True)
    print(f"Valid MetalRL config: {path}")
    print(
        f"  loss={cfg.loss_type}({cfg.loss_reduction}) steps={cfg.num_steps} "
        f"prompts/step={cfg.prompts_per_step} max_train_seq_len={cfg.max_train_seq_len}"
    )
    print(
        f"  rollout: group={cfg.rollout.group_size} max_turns={cfg.rollout.max_turns} "
        f"max_new={cfg.rollout.max_new_tokens} max_total={cfg.rollout.max_total_tokens} "
        f"max_batch={cfg.rollout.max_batch_size} concurrent_envs={cfg.rollout.max_concurrent_envs}"
    )
    print(
        f"  env: type={cfg.env.env_type} runtime={cfg.env.runtime} "
        f"sandboxes={cfg.env.max_concurrent_sandboxes} tasks_dir={cfg.env.tasks_dir}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for the `metalrl` CLI."""
    parser = argparse.ArgumentParser(
        prog="metalrl",
        description="Native Apple Silicon RLVR framework",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("info", help="Display Apple Silicon, Metal, and MLX runtime info")
    val_p = subparsers.add_parser("validate-config", help="Validate a TOML/JSON/YAML TrainConfig")
    val_p.add_argument("path", help="Path to config file (.toml, .json, .yaml)")

    args = parser.parse_args(argv)
    if args.command == "info":
        return _cmd_info()
    if args.command == "validate-config":
        return _cmd_validate_config(args.path)
    return 1


if __name__ == "__main__":
    sys.exit(main())
