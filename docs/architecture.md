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
| `rollout` | Batched group generation & old logprob collection | Shares weights in UMA; runs fast eval Metal kernels; drops caches before backward | Dedicated rollout ranks or DP ranks |
| `verifier` | Deterministic reward evaluation (`Countdown`, `Math`, `SVG`, custom) | Local concurrent `VerifierPool` on CPU cores | Distributed worker pool |
| `buffer` | Trajectory storage & group advantage normalization (GRPO / Dr.GRPO) | In-memory FIFO buffer | ZeroMQ / gRPC / shared queue |
| `learner` | Decoupled $O(\text{chunk} \times V)$ head backward, checkpointed backbone backward, optimizer step | In-place update on shared weights | DP `all_sum` or FSDP/ZeRO-3 via `JACCL` |

## 2. Precision, Kernels & Memory Model (No FP32 Resident Copies)

To fit **Inkling-2-Mini (26.4B Looped MoE)** within 48 GB (native NVFP4+MXFP8 backbone) or 128–256 GB (full-parameter 26B) and **Qwen4-35B-A3B** full-parameter RLVR within 256 GB Unified Memory (~240 GB MLX working set):

- **Master Weights**: Native `BF16` / `FP16` (or native mixed `NVFP4`/`MXFP8` experts + `BF16` backbone for Inkling-2-Mini), updated via fused Metal **IEEE-754 Stochastic Rounding** (`metalrl.kernels.metal_stochastic_round`) with inline PCG hash RNG to preserve $10^{-6}$-scale RLVR updates without FP32 master copies.
- **Optimizer (Hybrid Muon + AdamW)**:
  - 2D hidden linear layers & batched 3D MoE expert tensors (>95% of full-param models): **8-bit blockwise Muon** (single momentum state compressed via fused Metal int8 block quant/dequant kernels, ~1.02 bytes/param).
  - Embeddings, LM Head, MoE Routers, AttentionResidual/Loop queries, ShortConvs, 1D norms/biases: **AdamW** (8-bit first moment, FP32 second moment).
  - Frozen sparse tables (e.g., Qwen4 ~41 GB N-gram PLE shards): streamed via bit-exact BF16 `MmapShardedEmbedding` at **0 GB GPU VRAM**.
  - Streaming L2 `grad_clip_norm` computed per tensor with zero extra full-model gradient copies.
- **KL Reference**: Default `beta = 0` (DAPO / Dr.GRPO paradigm), eliminating the $2P$ GB reference model copy while still logging on-policy `approx_kl` and `clip_frac`.
- **True $O(\text{chunk} \times V)$ Decoupled Head Backward**: `chunked_rlvr_head_backward` runs LM-head projections (including Inkling-2 logit softcapping and unpadded vocab slicing) one sequence chunk at a time outside the backbone autograd graph, freeing each `[chunk, V]` logits tensor immediately before the next chunk starts, then backpropagates `grad_hidden` through the layer-wise `mx.checkpoint` backbone.
- **Checkpointing**: Safetensors persistence (`metalrl.checkpoint`) saves trainable weights and 8-bit quantized optimizer buffers + `step_count` for exact resume.

## 3. Flagship Model Support

1. **Inkling-2-Mini (`inkling2_loop`)**: 24 physical layers executing 48 looped visits (`layers 6..17 × 3` with `MessageController` & `MessageAttentionResidual`), 128 routed experts (native NVFP4 layers 0–19, MXFP8 layers 20–23), `final_logit_softcapping = 30.0`, `unpadded_vocab_size = 200058`. Switches inference-only `banded_additive_mask` and fused eval kernels onto differentiable MLX paths during backward while preserving full inference kernel speed during batched rollout.
2. **Qwen4-35B-A3B (`qwen4_moe`)**: Hybrid GDN linear attention + QSA sparse attention + 256-expert MoE + 4-stream Hyper-Connections + ~41 GB N-gram PLE (`MmapShardedEmbedding`). Switches GDN/QSA/RoPE inference kernels onto differentiable MLX paths during backward with per-layer `mx.checkpoint`.

## 4. Workload Taxonomy: General Long-Context vs Traditional RLVR vs Agentic RL

MetalRL separates optimizations across three distinct workload regimes so improvements target the true bottleneck of each:

| Track | Dominant Bottleneck | Key MetalRL Optimizations |
| :--- | :--- | :--- |
| **General / Long-Context Training** | Forward/backward compute & activation/mask memory (`4k–16k+`) | Decoupled $O(\text{chunk} \times V)$ head backward (`chunked_rlvr_head_backward`), fused Metal `banded_additive_mask` VJP (`O(L * rel_extent)`), sliding-window & causal query-chunked attention backward, per-layer `mx.checkpoint`, 8-bit Hybrid Muon + AdamW, `micro_batch_size` auto-tuned by context (`mb=2..4` for `<=2k`, `mb=1` for `>=4k`) |
| **Traditional Single-Turn RLVR** | Synchronous rollout decode bandwidth | Cross-prompt shared `B=1` prefill expanded into `B = P × G` merged `BatchKVCache`, 1-step `mx.async_eval` prefetch pipeline, dynamic batch shrinking (`cache.filter`) |
| **Agentic Multi-Turn RL (Terminal-Bench)** | Wave barriers / straggler stalls, sandbox I/O & cold starts, sparse assistant tokens, zero-variance groups | Event-driven continuous `AgentRolloutEngine` (overlapping GPU decode with CPU/Podman `reset`/`step`/`evaluate`/`close`), incremental multi-turn KV cache reuse + dynamic merging, `loss_mask` zero-chunk skipping, `ContainerPool` pre-warming, DAPO Dynamic Sampling (`dynamic_sampling` + bounded resampling) |

## 5. Scaling Roadmap

- **Phase 1 (Single Mac — 48 GB to 256 GB UMA)**: Colocated zero-copy batched rollout & checkpointed learner, custom Metal SR & int8 kernels, true $O(\text{chunk} \times V)$ head backward, checkpoint save/resume, Inkling-2-Mini & Qwen4-35B-A3B.
- **Phase 2 (2–8 Mac Stack — Thunderbolt 5 RDMA + `JACCL`)**: Pure DP gradient `all_mean` or Rollout/Learner role separation over RDMA.
- **Phase 3 (Apple Silicon Cluster)**: Asynchronous Rollout Pool + Learner Pool with TIS / CISPO off-policy correction.
