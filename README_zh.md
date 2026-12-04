<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/metalrl-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/_static/metalrl-logo-light.svg">
    <img alt="MetalRL" src="docs/_static/metalrl-logo-light.svg" width="320">
  </picture>
</p>

<h3 align="center">基于 MLX 与 Metal 构建的 Apple Silicon 原生 RLVR 训练框架</h3>

<p align="center">
  <a href="https://github.com/metal-rl/MetalRL/stargazers"><img src="https://img.shields.io/github/stars/metal-rl/MetalRL?style=flat&color=1D1D1F&labelColor=52525B" alt="GitHub Stars"></a>
  <a href="https://github.com/metal-rl/MetalRL/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-1D1D1F?labelColor=52525B" alt="Apache-2.0 License"></a>
  <img src="https://img.shields.io/badge/Apple_Silicon-MLX_%2B_Metal-1D1D1F?logo=apple&logoColor=white&labelColor=52525B" alt="Apple Silicon MLX + Metal">
  <img src="https://img.shields.io/badge/Python-3.11--3.13-1D1D1F?labelColor=52525B" alt="Python 3.11-3.13">
</p>

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

---

**MetalRL** 是一个专为 **Apple Silicon 统一内存架构（UMA）** 原生设计的开源 **RLVR（可验证奖励强化学习）** 训练框架。

与面向数据中心多卡集群、依赖 Rollout/训练引擎分离与繁重权重序列化的传统 RL 框架不同，MetalRL 采用 **UMA-First** 设计——支持在单台桌面 Mac 上完成全参数后训练，并可通过 Thunderbolt RDMA（`JACCL`）平滑扩展至多机堆叠，而无需重写训练代码。

## 核心特性

- **统一内存优先（同驻零拷贝）**：`RolloutEngine` 与 `Learner` 在统一内存中共享同一份 `mx.array` 权重张量，零序列化、零拷贝；进入反向传播前自动释放 KV/循环缓存。
- **低精度全参数优化**：混合 **8-bit 分块量化 Muon**（覆盖 95%+ 参数的 2D 线性层与 3D 批量 MoE 专家矩阵）+ **AdamW**（Embedding、Router、Norm、Bias），结合 **无偏 BF16/FP16 随机舍入（Stochastic Rounding）**，无需 FP32 主权重副本即可保留 $10^{-6}$ 量级的 RLVR 微小更新。
- **零显存稀疏/PLE 词表卸载**：`MmapShardedEmbedding` 通过位精确 BF16 `mmap` 直接按行读取分片 safetensors 权重（如超大 N-gram / Per-Layer Embedding 表），GPU 显存占用 **0 GB**。
- **低显存策略损失**：**分块交叉熵（Chunked Cross-Entropy Logprobs）** 避免物化 `[B, L, V]` FP32 logits；原生支持 **GRPO**、**Dr.GRPO**、**DAPO**（非对称裁剪）与 **截断重要性采样（TIS）**，默认 `beta = 0`（无需常驻 Reference 模型）。
- **四阶段逻辑解耦**：通过 `RolloutEngine`、`VerifierPool`、`TrajectoryBuffer`、`Learner` 四个清晰边界与 `mlx.distributed`（`JACCL`）原语，实现从单机 UMA 到多机数据并行与 Rollout/Learner 角色分离的平滑演进。

```text
Prompts ──▶ RolloutEngine ──▶ VerifierPool (CPU) ──▶ TrajectoryBuffer ──▶ Learner
                 ▲                                                          │
                 └────────────── Shared mx.array / JACCL sync ──────────────┘
```

## 快速开始

环境要求：Apple Silicon Mac（macOS）、Python 3.11–3.13、[uv](https://docs.astral.sh/uv/)。

```bash
git clone https://github.com/metal-rl/MetalRL.git
cd MetalRL

uv sync --extra dev
uv run metalrl info
uv run pytest
```

## 使用示例

### MoE 全参数 RLVR（如 Qwen4-35B-A3B）

```bash
uv sync --extra svg
uv run python scripts/train_qwen4_35b.py \
  --model /path/to/model \
  --steps 2 \
  --group-size 4 \
  --max-tokens 256 \
  --state-bits 8
```

### 多模态 VLM RLVR（如 Unlimited-SVG）

```bash
uv run python scripts/train_unlimited_svg.py --steps 2 --group-size 4
```

## 路线图

- **单机 UMA**：同驻零拷贝 Rollout/Learner、8-bit 混合 Muon + AdamW 与无偏随机舍入、分块 Logprobs、DAPO/Dr.GRPO + TIS、零显存 `mmap` 词表卸载、可插拔 CPU 验证器池。
- **生产化与自定义 Metal Kernel**：Checkpoint 保存与断点续训、梯度检查点、MXFP8 Rollout 精度、结构化指标观测、自定义 Metal Kernel（融合 Chunked CE、循环/GDN 反向传播、融合随机舍入）及更多开箱即用验证器（数学、代码、多轮环境）。
- **多机 RDMA 堆叠（`JACCL`）**：基于 Thunderbolt RDMA 的多机数据并行梯度聚合，以及 Rollout/Learner 角色分离。
- **集群级扩展**：带 Off-Policy 纠偏（TIS / CISPO）的异步 Rollout/Learner 池。

## 文档

架构设计与精度/显存模型详见 [docs/architecture.md](docs/architecture.md)。

## 开源协议

Apache-2.0 — 详见 [LICENSE](LICENSE)。
