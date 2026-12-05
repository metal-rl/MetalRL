# MetalRL Benchmark Suite v1 (veRL-Compatible)

This document defines the standardized, reproducible benchmark suite for MetalRL on Apple Silicon Unified Memory Architecture (UMA).

All benchmark configurations follow **veRL-style YAML** (`data`, `actor_rollout_ref`, `algorithm`, `trainer`, `env`, plus optional `metalrl` Apple Silicon UMA extensions). MetalRL's `TrainConfig.from_file()` automatically detects and loads **veRL YAML**, **TRL `GRPOConfig`**, and native MetalRL configs.

All context-length tiers use explicit **numeric token budgets** (`ctx512`, `ctx2048`, `ctx4096`, `ctx8192`, `ctx16384`, and future `ctx32768` / `ctx65536`) rather than ad-hoc labels.

## 1. Benchmark Matrix

| Tier | Benchmark ID | Model | Family | Workload | Budget (`data` / `rollout`) | Purpose |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **L0** | `L0_minicpm5_15b_tb_builtin_ctx2048_t6` | `openbmb/MiniCPM5-15B-A2.5B` | `mlx_lm` | Built-in 4 Terminal-Bench tasks | `bs=2, n=4, ctx=2048, turns=6, steps=2` | Fast end-to-end smoke & numerical KL gate |
| **L1** | `L1_inkling2_countdown_ctx512` | `Inkling-2-Mini` (NVFP4) | `inkling2` | Countdown single-turn RLVR | `bs=2, n=4, resp=512, steps=5` | Daily baseline RLVR throughput & memory |
| **L1** | `L1_inkling2_synth_ctx2048` | `Inkling-2-Mini` (NVFP4) | `inkling2` | Fixed-length synthetic stress | `bs=1, n=4, ctx=2048, steps=4` | Context scaling curve (2k) |
| **L1** | `L1_inkling2_synth_ctx4096` | `Inkling-2-Mini` (NVFP4) | `inkling2` | Fixed-length synthetic stress | `bs=1, n=4, ctx=4096, steps=4` | Context scaling curve (4k) |
| **L1** | `L1_inkling2_synth_ctx8192` | `Inkling-2-Mini` (NVFP4) | `inkling2` | Fixed-length synthetic stress | `bs=1, n=4, ctx=8192, steps=4` | Context scaling curve (8k, sub-batched) |
| **L1** | `L1_inkling2_synth_ctx16384` | `Inkling-2-Mini` (NVFP4) | `inkling2` | Fixed-length synthetic stress | `bs=1, n=4, ctx=16384, steps=4` | Context scaling curve (16k, UMA redline) |
| **L1** | `L1_qwen4_35b_countdown_ctx512` | `Qwen4-35B-A3B` full-param | `qwen4` | Countdown (256 GB Mac) | `bs=1, n=4, resp=512, steps=5` | Flagship 35B full-param throughput baseline |
| **L1** | `L1_qwen4_35b_synth_ctx4096` | `Qwen4-35B-A3B` full-param | `qwen4` | Fixed-length synthetic (256 GB) | `bs=1, n=4, ctx=4096, steps=4` | Flagship 35B long-context baseline |
| **L2** | `L2_minicpm5_15b_tb_builtin_ctx8192_t8` | `openbmb/MiniCPM5-15B-A2.5B` | `mlx_lm` | Built-in 4 Terminal tasks (`podman`) | `bs=2, n=4, ctx=8192, turns=8, steps=5` | Concurrent sandbox + incremental KV reuse |
| **L2** | `L2_inkling2_tb_core_ctx16384_t12` | `Inkling-2-Mini` (NVFP4) | `inkling2` | Real Terminal-Bench core (`podman`) | `bs=2, n=4, ctx=16384, turns=12, steps=5` | Real multi-turn container bottleneck profile |
| **L3** | `L3_inkling2_countdown_ctx512_24step` | `Inkling-2-Mini` (NVFP4) | `inkling2` | `Jiayi-Pan/Countdown-Tasks-3to4` | `bs=2, n=4, resp=448, steps=24` | Convergence regression (`0.471 -> 0.709`, KL `~0.00045`) |

All benchmark definitions live under `configs/benchmarks/*.yaml` and validate directly with `uv run metalrl validate-config <path>`.

## 2. Standard Metrics (veRL-Aligned) & Warmup Rule

- **Warmup exclusion**: When `steps > 1`, Step 1 is retained in `steps[]` (and checked by the on-policy KL gate) but excluded from steady-state aggregate averages (`warmup_steps = 1`).
- **veRL-compatible metric keys** emitted in `verl_metrics` inside every report JSON:
  - `timing_s/gen`, `timing_s/verify`, `timing_s/update_actor`, `timing_s/step`
  - `perf/throughput` (effective trainable tokens / step second), `perf/rollout_throughput`, `perf/train_throughput`
  - `perf/max_memory_allocated_gb`
  - `critic/rewards/mean`, `actor/ppo_kl`, `actor/pg_clipfrac`, `actor/grad_norm`
  - `response_length/mean`, `response_length/trainable_mean`, `response_length/clip_ratio`
  - `multi_turn/mean_turns`, `multi_turn/p50_traj_s`, `multi_turn/max_traj_s`, `multi_turn/straggler_ratio`
- **Numerical regression gates**:
  - Step-1 on-policy consistency: `ratio_mean` within `[0.95, 1.05]` and `approx_kl < 0.02`.

## 3. Measured Reference Baselines (Apple M5 Ultra, 256 GB UMA, MLX 0.32.5)

Reference numbers for `Inkling-2-Mini-nvfp4` across the three optimization tracks (**General Long-Context**, **Traditional Single-Turn RLVR**, and **Agentic Multi-Turn RL**):

| Track | Benchmark ID | Baseline | Optimized (Wave 1–3) | Speedup / Savings | Peak UMA | Step-1 Ratio / KL |
| :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| **Traditional RLVR** | `L1_inkling2_countdown_ctx512` | 43.29s step (95.0 tok/s rollout) | **26.73s** step (**156.7 tok/s**) | **-38.2% step / +65.0% rollout** | 41.38 GB | `0.9988 / 0.00052` |
| **Long-Context** | `L1_inkling2_synth_ctx2048` | 39.20s step (18.08s update) | **33.90s** step (**14.00s** update) | **-13.5% step / -22.5% update** | 41.35 GB | `0.9990 / 0.00299` |
| **Long-Context** | `L1_inkling2_synth_ctx4096` | 79.25s step (55.52s update) | **46.61s** step (**25.67s** update) | **-41.2% step / -53.8% update (2.16×)** | **41.37 GB** (-2.8 GB) | `1.0004 / 0.00312` |
| **Long-Context** | `L1_inkling2_synth_ctx8192` | 252.60s step (214.75s update, 82.9 GB) | **100.59s** step (**63.32s** update) | **-60.2% step / -70.5% update (3.39×)** | **49.16 GB** (-33.8 GB) | `0.9998 / 0.00220` |
| **Long-Context** | `L1_inkling2_synth_ctx16384` | — | **237.63s** step (42.8s rollout / 194.8s update) | **16k unlocked (<8k unopt memory!)** | **67.71 GB** | `0.9991 / 0.00132` |
| **Agentic RL** | `L0_minicpm5_15b_tb_builtin_ctx2048_t6` *(Inkling-2)* | 96.08s step (65.6 tok/s rollout) | **22.63s** step (**167.9 tok/s**) | **-76.4% step (4.25×) / +155.9% rollout** | 31.55 GB | `1.0000 / 0.00000` |

## 4. Running & Comparing Benchmarks

```bash
# List all registered veRL-style YAML benchmark configs
uv run python scripts/benchmark.py --list

# Validate any veRL / TRL / MetalRL config file
uv run metalrl validate-config configs/benchmarks/L0_minicpm5_15b_tb_builtin_ctx2048_t6.yaml

# Run L0 MiniCPM5-15B Terminal-Bench smoke test
uv run python scripts/benchmark.py \
  --id L0_minicpm5_15b_tb_builtin_ctx2048_t6 \
  --model /path/to/MiniCPM5-15B-A2.5B \
  --runtime podman

# Run L1 context scaling sweep (e.g. ctx4096)
uv run python scripts/benchmark.py \
  --id L1_inkling2_synth_ctx4096 \
  --model /path/to/Inkling-2-Mini-nvfp4

# Run L2 real Terminal-Bench core benchmark
uv run python scripts/benchmark.py \
  --id L2_inkling2_tb_core_ctx16384_t12 \
  --model /path/to/Inkling-2-Mini-nvfp4 \
  --tasks-dir /path/to/terminal-bench/tasks

# Compare two benchmark result JSON files in Markdown
uv run python scripts/benchmark.py \
  --compare benchmarks/results/base.json benchmarks/results/after.json
```
