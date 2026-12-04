<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/metalrl-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/_static/metalrl-logo-light.svg">
    <img alt="MetalRL" src="docs/_static/metalrl-logo-light.svg" width="320">
  </picture>
</p>

<h3 align="center">Native Apple Silicon RLVR Training Framework built on MLX & Metal</h3>

<p align="center">
  <a href="https://github.com/metal-rl/MetalRL/stargazers"><img src="https://img.shields.io/github/stars/metal-rl/MetalRL?style=flat&color=1D1D1F&labelColor=52525B" alt="GitHub Stars"></a>
  <a href="https://github.com/metal-rl/MetalRL/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-1D1D1F?labelColor=52525B" alt="Apache-2.0 License"></a>
  <img src="https://img.shields.io/badge/Apple_Silicon-MLX_%2B_Metal-1D1D1F?logo=apple&logoColor=white&labelColor=52525B" alt="Apple Silicon MLX + Metal">
  <img src="https://img.shields.io/badge/Python-3.11--3.13-1D1D1F?labelColor=52525B" alt="Python 3.11-3.13">
</p>

<p align="center">
  <b>English</b> | <a href="README_zh.md">简体中文</a>
</p>

---

**MetalRL** is an open-source **RLVR (Reinforcement Learning with Verifiable Rewards)** training framework designed natively for **Apple Silicon Unified Memory Architecture (UMA)**.

While most RL frameworks are architected around datacenter GPU topologies with separate rollout/training clusters and heavyweight weight serialization, MetalRL is built **UMA-first** — enabling full-parameter post-training on a single desktop Mac and scaling cleanly to Thunderbolt RDMA (`JACCL`) multi-Mac stacks without rewriting training code.

## Key Features

- **Unified Memory First (Colocated & Zero-Copy)**: `RolloutEngine` and `Learner` share the exact same `mx.array` weight tensors in unified memory with zero serialization and zero copy, releasing KV/recurrent caches cleanly before entering the backward pass.
- **Full-Parameter Low-Precision Optimization**: Hybrid **8-bit blockwise Muon** (for 2D linear and batched 3D MoE expert matrices, >95% of parameters) + **AdamW** (embeddings, routers, norms, biases), paired with **unbiased BF16/FP16 Stochastic Rounding** to preserve small $10^{-6}$-scale RLVR updates without FP32 master weight copies.
- **Zero-VRAM Sparse / PLE Table Offload**: `MmapShardedEmbedding` streams frozen sharded embedding tables (such as large N-gram / Per-Layer Embedding tables) directly from safetensors via bit-exact BF16 `mmap`, consuming **0 GB** of GPU wired memory.
- **Memory-Efficient Policy Loss**: **Chunked Cross-Entropy Logprobs** avoid materializing `[B, L, V]` FP32 logits; first-class **GRPO**, **Dr.GRPO**, and **DAPO** (asymmetric clipping) with **Truncated Importance Sampling (TIS)** and `beta = 0` default (no Reference model copy).
- **Clean Four-Stage Decoupling**: Modular `RolloutEngine`, `VerifierPool`, `TrajectoryBuffer`, and `Learner` interfaces plus `mlx.distributed` (`JACCL`) primitives support seamless transition from single-node UMA to multi-Mac DP and disaggregated Rollout/Learner topologies.

```text
Prompts ──▶ RolloutEngine ──▶ VerifierPool (CPU) ──▶ TrajectoryBuffer ──▶ Learner
                 ▲                                                          │
                 └────────────── Shared mx.array / JACCL sync ──────────────┘
```

## Quickstart

Requires macOS on Apple Silicon, Python 3.11–3.13, and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/metal-rl/MetalRL.git
cd MetalRL

uv sync --extra dev
uv run metalrl info
uv run pytest
```

## Examples

### MoE Full-Parameter RLVR (e.g., Qwen4-35B-A3B)

```bash
uv sync --extra svg
uv run python scripts/train_qwen4_35b.py \
  --model /path/to/model \
  --steps 2 \
  --group-size 4 \
  --max-tokens 256 \
  --state-bits 8
```

### Multimodal VLM RLVR (e.g., Unlimited-SVG)

```bash
uv run python scripts/train_unlimited_svg.py --steps 2 --group-size 4
```

## Roadmap

- **Single-Node UMA**: Colocated zero-copy rollout/learner, 8-bit Hybrid Muon + AdamW with stochastic rounding, chunked logprobs, DAPO/Dr.GRPO + TIS, zero-VRAM `mmap` embedding offload, pluggable CPU verifiers.
- **Production & Metal Kernels**: Checkpointing & resume, gradient checkpointing, MXFP8 rollout precision, structured observability, custom Metal kernels (fused Chunked CE, recurrent/GDN backward, fused stochastic rounding), and expanded verifier suites (math, code, multi-turn environments).
- **Multi-Mac RDMA (`JACCL`)**: Data-parallel gradient aggregation and disaggregated Rollout/Learner roles over Thunderbolt RDMA.
- **Cluster Scale**: Asynchronous Rollout/Learner pools with off-policy correction (TIS / CISPO).

## Documentation

See [docs/architecture.md](docs/architecture.md) for the system design specification and precision/memory model.

## License

Apache-2.0 — see [LICENSE](LICENSE).
