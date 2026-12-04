<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/metalrl-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/_static/metalrl-logo-light.svg">
    <img alt="MetalRL" src="docs/_static/metalrl-logo-light.svg" width="320">
  </picture>
</p>

<h3 align="center">Native Apple Silicon Full-Parameter RLVR Training Framework — built on MLX & Metal 4</h3>

<p align="center">
  <a href="https://github.com/metal-rl/MetalRL/stargazers"><img src="https://img.shields.io/github/stars/metal-rl/MetalRL?style=flat&color=1D1D1F&labelColor=52525B" alt="GitHub Stars"></a>
  <a href="https://github.com/metal-rl/MetalRL/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-1D1D1F?labelColor=52525B" alt="Apache-2.0 License"></a>
  <img src="https://img.shields.io/badge/Apple_Silicon-MLX_%2B_Metal_4-1D1D1F?logo=apple&logoColor=white&labelColor=52525B" alt="Apple Silicon MLX + Metal 4">
  <img src="https://img.shields.io/badge/Python-3.11--3.13-1D1D1F?labelColor=52525B" alt="Python 3.11-3.13">
  <img src="https://img.shields.io/badge/Status-v0.1.0_Pre--Alpha-1D1D1F?labelColor=52525B" alt="v0.1.0 Pre-Alpha">
</p>

<p align="center">
  <b>English</b> | <a href="README_zh.md">简体中文</a>
</p>

> **Building in Public (v0.1.0 Pre-Alpha)**
> Core framework, 8-bit Hybrid Muon/AdamW optimizer, Zero-VRAM PLE mmap offload, and Qwen4-35B-A3B-E20B full-parameter RLVR wiring are live. M5 Ultra throughput benchmarks, reward curves, and custom Metal 4 kernels are being published iteratively in public.

---

## Why MetalRL?

**Qwen4-35B-A3B-E20B** is one of the strongest models ever released for local AI inference.
**But what if you want to *post-train* it on your desktop?**

Today's RL frameworks (`verl`, `OpenRLHF`, `TRL`, etc.) were architected for datacenter **CUDA / Ascend** clusters — assuming multi-GPU interconnects, Ray orchestration, and heavyweight weight serialization between separate rollout and training engines.

With the arrival of **Mac Studio (M5 Ultra)**, Metal 4 Neural Accelerators, and 256 GB+ Unified Memory Architecture (UMA), Apple Silicon finally has the hardware headroom for serious **desktop full-parameter RLVR (Reinforcement Learning with Verifiable Rewards)**. What has been missing is a **UMA-first** RL framework designed natively for Apple Silicon from day one.

---

## Core Design Principles

1. **Unified Memory First (Colocated & Zero-Copy)**
   On a single Mac, `RolloutEngine` and `Learner` share the exact same `mx.array` weight tensors in unified memory — zero serialization, zero copy, zero Ray overhead. KV/recurrent caches are released cleanly before entering the backward pass.

2. **Zero-VRAM N-gram PLE Offload (Built for Qwen4-35B-A3B-E20B)**
   Qwen4-35B-A3B-E20B pairs a 35B-A3B MoE backbone (GDN + QSA + 256 experts) with a ~20B (~41 GB BF16) sharded N-gram Per-Layer Embedding (PLE) table. MetalRL's `MmapShardedEmbedding` reads active token rows directly from safetensors via bit-exact BF16 `mmap` — consuming **0 GB of GPU wired memory** while keeping the entire 35B MoE backbone trainable.

3. **Full-Parameter Low-Precision Friendly (No FP32 Resident Tensors)**
   - **Hybrid 8-bit Muon + AdamW**: >95% of parameters (2D linear & batched 3D MoE expert matrices) use single-momentum **8-bit blockwise Muon** (~1 byte/param + FP16 block scales); embeddings, LM head, routers, and 1D norms/biases use AdamW.
   - **Unbiased Stochastic Rounding**: Preserves tiny $10^{-6}$-scale RLVR updates in FP16/BF16 master weights without maintaining an FP32 weight copy.
   - **Chunked Cross-Entropy Logprobs**: Projects hidden states in sequence chunks so `[B, L, V]` FP32 logits never materialize in memory.

4. **Off-Policy Resilient RLVR (`beta = 0` by Default)**
   First-class support for **GRPO**, **Dr.GRPO**, and **DAPO** (asymmetric clipping) with **Truncated Importance Sampling (TIS)** — eliminating the Reference Model copy (`beta = 0`) while staying stable under low-precision and async rollout drift.

5. **Logical Decoupling for Seamless Scaling**
   Four clean boundaries (`RolloutEngine`, `VerifierPool`, `TrajectoryBuffer`, `Learner`) plus an `mlx.distributed` (`JACCL`) abstraction let the same training code scale from one Mac Studio to Thunderbolt 5 RDMA multi-Mac stacks.

```text
Prompts ──▶ RolloutEngine ──▶ VerifierPool (CPU) ──▶ TrajectoryBuffer ──▶ Learner
                 ▲                                                          │
                 └────────────── Shared mx.array / JACCL sync ──────────────┘
```

---

## Why 35B-A3B-E20B Fits on a 256 GB Mac Studio

| Component | Traditional GPU RL (FP32 AdamW + Ref + GPU PLE) | MetalRL (UMA + 8-bit Muon + mmap PLE) |
| :--- | :---: | :---: |
| 35B Backbone Weights | ~70 GB (BF16) + ~140 GB (FP32 master) | **~70 GB** (BF16/FP16 + Stochastic Rounding) |
| ~20B N-gram PLE Table | ~41 GB GPU VRAM | **0 GB GPU VRAM** (`MmapShardedEmbedding`) |
| Reference Model (KL) | ~70 GB | **0 GB** (`beta = 0`, DAPO / Dr.GRPO) |
| Optimizer States | ~280 GB (FP32 AdamW $m, v$) | **~37 GB** (8-bit single-momentum Muon + <5% AdamW) |
| Rollout Weight Copy | Duplicated in vLLM/SGLang | **0 GB** (Colocated zero-copy UMA) |
| **Total Resident Footprint** | **> 600 GB** (Requires 8×H100) | **~107 GB** (Fits 256 GB Mac Studio with headroom for activations & KV) |

*(Note: Theoretical resident memory budget for Qwen4-35B-A3B-E20B. Live M5 Ultra peak-memory profiles and step timings are coming next as part of our Building-in-Public updates.)*

---

## Quickstart

Requires macOS on Apple Silicon, Python 3.11–3.13, and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/metal-rl/MetalRL.git
cd MetalRL

uv sync --extra dev
uv run metalrl info
uv run pytest
```

### Example: Qwen4-35B-A3B-E20B Full-Parameter RLVR

```bash
uv sync --extra svg
uv run python scripts/train_qwen4_35b.py \
  --model /path/to/Qwen4-35B-A3B \
  --steps 2 \
  --group-size 4 \
  --max-tokens 256 \
  --state-bits 8
```

### Example: Unlimited-SVG Multimodal RLVR

```bash
uv run python scripts/train_unlimited_svg.py --steps 2 --group-size 4
```

---

## Public Roadmap (Building in Public)

- [x] **v0.1 — Core UMA-First RLVR Framework (Now)**
  - Decoupled `RolloutEngine` / `VerifierPool` / `TrajectoryBuffer` / `Learner` architecture
  - `HybridMuonAdamW` with 8-bit blockwise momentum & unbiased BF16/FP16 Stochastic Rounding
  - `chunked_logprobs` & GRPO / Dr.GRPO / DAPO + TIS policy loss
  - `Qwen4-35B-A3B-E20B` full-parameter adapter with zero-VRAM `MmapShardedEmbedding`
  - `Unlimited-SVG` adapter & `SVGVerifier`
- [ ] **v0.2 — M5 Ultra Benchmarks, Production Training & Metal 4 Kernels (Next)**
  - Real Mac Studio M5 Ultra memory/throughput profiles & RLVR reward curves
  - Checkpointing & resume, gradient checkpointing, MXFP8 rollout wiring, W&B/JSONL logging
  - Custom Metal 4 kernels (`metalrl.kernels`): fused Chunked CE, GDN backward, fused Stochastic Rounding
  - Built-in Math / Code / Multi-turn Agentic verifiers
- [ ] **v0.3 — Multi-Mac Thunderbolt 5 Stack (`JACCL`)**
  - 2–8 Mac Studio Data Parallelism via `mlx.distributed` RDMA `all_sum`
  - Disaggregated Rollout / Learner ranks with MXFP8 weight broadcast
- [ ] **v0.4+ — Apple Silicon RL Cluster**
  - Asynchronous Rollout Pool + Learner Pool with TIS / CISPO off-policy correction

---

## Architecture

See [docs/architecture.md](docs/architecture.md) for the design specification and 3-phase scaling plan.

## License

Apache-2.0 — see [LICENSE](LICENSE).
