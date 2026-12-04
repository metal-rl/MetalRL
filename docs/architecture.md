# MetalRL Architecture

## 1. System Overview

MetalRL separates RLVR into four logical components that can run **colocated in one process** (single Mac, zero-copy UMA) or **disaggregated across nodes** (multi-Mac TB5 RDMA / cluster):

```text
Prompts ──▶ RolloutEngine ──▶ VerifierPool (CPU) ──▶ TrajectoryBuffer ──▶ Learner
                 ▲                                                          │
                 └─────────────── Shared mx.array / JACCL sync ─────────────┘
```

### Modules

| Module | Responsibility | Single-Node Mode | Multi-Node Mode (`JACCL`) |
| :--- | :--- | :--- | :--- |
| `rollout` | Batched generation & old logprob collection | Shares weights in UMA; releases KV cache before update | Dedicated rollout ranks or DP ranks |
| `verifier` | Deterministic reward evaluation (math, code, tests) | Local `ProcessPoolExecutor` saturating CPU cores | Distributed worker pool |
| `buffer` | Trajectory storage & group advantage normalization | In-memory list / ring buffer | ZeroMQ / gRPC / shared queue |
| `learner` | Micro-batched forward/backward, chunked logprobs, optimizer step | In-place update on shared weights | DP `all_sum` or FSDP/ZeRO-3 via `JACCL` |

## 2. Precision & Memory Model (No FP32 Resident Tensors)

To fit 14B Dense and 35B-A3B MoE full-parameter RLVR within 256 GB Unified Memory (~225 GB usable):

- **Master Weights**: `FP16` (10-bit mantissa preserves small $1\text{e-}6$ RLVR updates) with optional Stochastic Rounding.
- **Forward / Backward Compute & Activations**: `MXFP8` / `BF16` via Metal 4 Neural Accelerators.
- **Optimizer (Hybrid)**:
  - 2D hidden linear layers (Attention, GDN, MoE experts, >95% params): **Muon** (single momentum state, 8-bit quantized).
  - Embeddings, LM Head, MoE Router, 1D norms/biases/gates: **AdamW**.
  - Optional N-gram / Per-Layer Embedding (PLE) tables: **frozen** during RLVR.
- **KL Reference**: Default `beta = 0` (DAPO / Dr.GRPO paradigm), eliminating the $2P$ GB reference model copy.
- **Logprobs**: Chunked Cross-Entropy over sequence length to avoid materializing `[B, L, V]` FP32 logits.

## 3. Scaling Roadmap

- **Phase 1 (Single Mac Studio — M5 Ultra 256 GB)**: Colocated single process, zero-copy weights, FP16 Master + 8-bit Muon, Chunked Logprobs, GDN/MoE support.
- **Phase 2 (2–8 Mac Stack — Thunderbolt 5 RDMA + `JACCL`)**: Pure DP gradient `all_sum` or Rollout/Learner role separation (broadcasting MXFP8 weights over RDMA).
- **Phase 3 (Apple Silicon Cluster)**: Asynchronous Rollout Pool + Learner Pool with TIS / CISPO off-policy correction.
