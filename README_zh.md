<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/metalrl-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/_static/metalrl-logo-light.svg">
    <img alt="MetalRL" src="docs/_static/metalrl-logo-light.svg" width="320">
  </picture>
</p>

<h3 align="center">基于 MLX 与 Metal 4 构建的 Apple Silicon 原生全参数 RLVR 训练框架</h3>

<p align="center">
  <a href="https://github.com/metal-rl/MetalRL/stargazers"><img src="https://img.shields.io/github/stars/metal-rl/MetalRL?style=flat&color=1D1D1F&labelColor=52525B" alt="GitHub Stars"></a>
  <a href="https://github.com/metal-rl/MetalRL/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-1D1D1F?labelColor=52525B" alt="Apache-2.0 License"></a>
  <img src="https://img.shields.io/badge/Apple_Silicon-MLX_%2B_Metal_4-1D1D1F?logo=apple&logoColor=white&labelColor=52525B" alt="Apple Silicon MLX + Metal 4">
  <img src="https://img.shields.io/badge/Python-3.11--3.13-1D1D1F?labelColor=52525B" alt="Python 3.11-3.13">
  <img src="https://img.shields.io/badge/Status-v0.1.0_Pre--Alpha-1D1D1F?labelColor=52525B" alt="v0.1.0 Pre-Alpha">
</p>

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

> **Building in Public（v0.1.0 Pre-Alpha）**
> 核心训练框架、8-bit 混合 Muon/AdamW 优化器、零显存 PLE mmap 卸载以及 Qwen4-35B-A3B-E20B 全参数 RLVR 适配已上线。Mac Studio M5 Ultra 实测吞吐基准、训练 Reward 曲线与自定义 Metal 4 Kernel 将在公开社区持续迭代发布。

---

## 为什么做 MetalRL？

**Qwen4-35B-A3B-E20B** 是目前本地 AI 推理的最佳选择之一。
**但如果我们想在自己的桌面上，对它进行全参数强化学习（RLVR）呢？**

现有的主流 RL 框架（`verl`、`OpenRLHF`、`TRL` 等）几乎全部面向**数据中心与 CUDA / 昇腾生态**设计——默认多机多卡互联、Ray 编排调度，以及 Rollout 推理引擎与训练引擎之间繁重的权重序列化同步。

随着 **Mac Studio（M5 Ultra）**、Metal 4 神经网络加速器以及 256 GB+ 统一内存架构（UMA）的到来，Apple Silicon 生态首次具备了严肃的**桌面级全参数后训练**硬件基础。一直缺失的，是一个从第一行代码就为 **UMA 架构** 原生设计的 RLVR 训练框架。

---

## 核心设计理念

1. **统一内存优先（默认同驻、零拷贝）**
   在单台 Mac 上，`RolloutEngine` 与 `Learner` 在统一内存中直接共享同一份 `mx.array` 权重张量——零序列化、零拷贝、无 Ray 编排负担；在进入反向传播前自动释放 KV/循环缓存。

2. **零显存 N-gram PLE 卸载（专为 Qwen4-35B-A3B-E20B 打造）**
   Qwen4-35B-A3B-E20B 由 35B-A3B MoE 骨干（GDN + QSA + 256 专家）和约 20B（~41 GB BF16）的分片 N-gram 逐层嵌入表（PLE）组成。MetalRL 通过 `MmapShardedEmbedding` 直接以位精确 BF16 `mmap` 按行读取活跃 token 对应的 safetensors 权重——GPU 显存占用 **0 GB**，同时保持 35B MoE 骨干全参数可训练。

3. **极致低精度全参数友好（无 FP32 常驻张量）**
   - **混合 8-bit Muon + AdamW**：95% 以上参数（2D 线性层与 3D 批量 MoE 专家矩阵）采用单动量 **8-bit 分块量化 Muon**（约 1 byte/param + FP16 块缩放因子）；Embedding、LM Head、Router 与 1D Norm/Bias 使用 AdamW。
   - **无偏随机舍入（Unbiased Stochastic Rounding）**：在不维护 FP32 主权重副本的前提下，精准保留 FP16/BF16 主权重中 $10^{-6}$ 量级的 RLVR 微小梯度更新。
   - **分块交叉熵对数概率（Chunked Cross-Entropy Logprobs）**：沿序列长度分块投影计算，避免在显存中物化 `[B, L, V]` 级别的 FP32 logits。

4. **抗 Off-Policy 漂移的 RLVR（默认 `beta = 0`）**
   原生支持 **GRPO**、**Dr.GRPO** 与 **DAPO**（非对称裁剪），结合 **截断重要性采样（TIS）**——默认无需 Reference Model（`beta = 0`），同时稳定吸收低精度与异步 Rollout 带来的分布偏移。

5. **逻辑解耦，平滑扩展至多机集群**
   四大清晰边界（`RolloutEngine`、`VerifierPool`、`TrajectoryBuffer`、`Learner`）配合 `mlx.distributed`（`JACCL`）抽象，让同一套训练代码无需重写即可从单台 Mac Studio 扩展至 Thunderbolt 5 RDMA 多机堆叠。

```text
Prompts ──▶ RolloutEngine ──▶ VerifierPool (CPU) ──▶ TrajectoryBuffer ──▶ Learner
                 ▲                                                          │
                 └────────────── Shared mx.array / JACCL sync ──────────────┘
```

---

## 为什么 35B-A3B-E20B 能塞进 256 GB Mac Studio？

| 显存组成 | 传统 GPU 方案（FP32 AdamW + Ref + GPU PLE） | MetalRL（UMA + 8-bit Muon + mmap PLE） |
| :--- | :---: | :---: |
| 35B 骨干权重 | ~70 GB（BF16）+ ~140 GB（FP32 主权重） | **~70 GB**（BF16/FP16 + 随机舍入） |
| ~20B N-gram PLE 词表 | ~41 GB GPU 显存 | **0 GB GPU 显存**（`MmapShardedEmbedding`） |
| Reference Model（KL） | ~70 GB | **0 GB**（`beta = 0`，DAPO / Dr.GRPO） |
| 优化器状态 | ~280 GB（FP32 AdamW $m, v$） | **~37 GB**（8-bit 单动量 Muon + <5% AdamW） |
| Rollout 权重副本 | 在 vLLM/SGLang 中重复驻留 | **0 GB**（UMA 同驻零拷贝） |
| **常驻显存总计** | **> 600 GB**（需 8×H100 节点） | **~107 GB**（256 GB Mac Studio 留足激活值与 KV 空间） |

*(注：上表为 Qwen4-35B-A3B-E20B 的理论常驻显存账本。Mac Studio M5 Ultra 的实测峰值显存剖面与单步耗时将随 Build in Public 进展持续更新。)*

---

## 快速开始

环境要求：Apple Silicon Mac（macOS）、Python 3.11–3.13、[uv](https://docs.astral.sh/uv/)。

```bash
git clone https://github.com/metal-rl/MetalRL.git
cd MetalRL

uv sync --extra dev
uv run metalrl info
uv run pytest
```

### 示例：Qwen4-35B-A3B-E20B 全参数 RLVR

```bash
uv sync --extra svg
uv run python scripts/train_qwen4_35b.py \
  --model /path/to/Qwen4-35B-A3B \
  --steps 2 \
  --group-size 4 \
  --max-tokens 256 \
  --state-bits 8
```

### 示例：Unlimited-SVG 多模态 RLVR

```bash
uv run python scripts/train_unlimited_svg.py --steps 2 --group-size 4
```

---

## 公开路线图（Building in Public）

- [x] **v0.1 — 核心 UMA-First RLVR 框架（当前版本）**
  - 解耦的 `RolloutEngine` / `VerifierPool` / `TrajectoryBuffer` / `Learner` 架构
  - `HybridMuonAdamW`（8-bit 分块量化动量 + 无偏 BF16/FP16 随机舍入）
  - `chunked_logprobs` 与 GRPO / Dr.GRPO / DAPO + TIS 策略损失
  - `Qwen4-35B-A3B-E20B` 全参数适配（含零显存 `MmapShardedEmbedding`）
  - `Unlimited-SVG` 适配与 `SVGVerifier`
- [ ] **v0.2 — M5 Ultra 实测基准、生产化训练与 Metal 4 Kernel（下一阶段）**
  - Mac Studio M5 Ultra 真实显存/吞吐剖面与 RLVR Reward 上升曲线
  - Checkpoint 保存与断点续训、梯度检查点、MXFP8 Rollout 接线、W&B/JSONL 日志
  - 自定义 Metal 4 Kernel（`metalrl.kernels`）：融合 Chunked CE、GDN 反向传播、融合随机舍入
  - 内置 Math / Code / 多轮 Agentic Verifier
- [ ] **v0.3 — 多台 Mac Studio Thunderbolt 5 堆叠（`JACCL`）**
  - 基于 `mlx.distributed` RDMA `all_sum` 的 2–8 台 Mac Studio 数据并行（DP）
  - Rollout / Learner 角色分离与 MXFP8 权重广播
- [ ] **v0.4+ — Apple Silicon RL 集群**
  - 异步 Rollout Pool + Learner Pool（TIS / CISPO off-policy 纠偏）

---

## 架构文档

完整设计说明与三阶段扩展规划请参见 [docs/architecture.md](docs/architecture.md)。

## 开源协议

Apache-2.0 — 详见 [LICENSE](LICENSE)。
