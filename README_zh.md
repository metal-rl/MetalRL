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

与面向数据中心多卡集群、依赖 Rollout/训练引擎分离与繁重权重序列化的传统 RL 框架不同，MetalRL 采用 **UMA-First** 设计——支持在单台桌面 Mac 上完成全参数与混合精度后训练，并可通过 Thunderbolt RDMA（`JACCL`）平滑扩展至多机堆叠，而无需重写训练代码。

## 核心特性

- **统一内存优先（同驻零拷贝）**：`RolloutEngine` 与 `Learner` 在统一内存中共享同一份 `mx.array` 权重张量，零序列化、零拷贝；支持 Group Batched Rollout，并在进入反向传播前自动释放 KV/循环缓存与解码缓存。
- **自定义 Metal Kernel（`mx.fast.metal_kernel`）**：形状无关、单管线编译的融合 Metal 内核，提供 **无偏 IEEE-754 BF16/FP16 随机舍入（内联 PCG 哈希 RNG，零临时随机缓冲区）** 与 **单遍 8-bit 分块量化/反量化**，直接驱动 **混合 Muon + AdamW** 优化器。
- **真 $O(\text{chunk} \times V)$ 解耦 Head 反向 & 梯度检查点**：`chunked_rlvr_head_backward` 在骨干计算图外部逐块执行 LM Head 投影与反向累积（支持 logit softcapping 与 unpadded vocab 切片），配合逐层 `mx.checkpoint`，彻底消除长序列大词表的 `[L, V]` 显存峰值。
- **零显存稀疏/PLE 词表卸载**：`MmapShardedEmbedding` 通过位精确 BF16 `mmap` 直接按行读取分片 safetensors 权重（如 Qwen4 ~41 GB N-gram PLE 表），GPU 显存占用 **0 GB**。
- **生产级 RLVR 闭环**：原生支持 **GRPO**、**Dr.GRPO**、**DAPO**（非对称裁剪 + token-level 归约）与 **截断重要性采样（TIS）**；内置流式零额外显存 L2 `grad_clip_norm`、`safetensors` 断点续训（含 8-bit 优化器状态）、JSONL 结构化指标观测（`grad_norm` / `clip_frac` / `approx_kl` / 峰值显存）以及 **Countdown**、**Math**、**SVG** 开箱即用验证器。

```text
Prompts ──▶ RolloutEngine ──▶ VerifierPool (CPU) ──▶ TrajectoryBuffer ──▶ Learner
                 ▲                                                          │
                 └────────────── Shared mx.array / JACCL sync ──────────────┘
```

## 首发深度支持模型

MetalRL 初期聚焦于两款新一代稀疏 MoE 架构在 Apple Silicon 上的原生深度支持：

| 模型 | 架构特点 | 支持模式 |
| :--- | :--- | :--- |
| **Inkling-2-Mini** | 26.4B 循环 MoE（24 物理层 / 48 次循环遍历、128 专家、原生 NVFP4 + MXFP8） | 原生混合精度骨干 RLVR（峰值 ~41 GB，48 GB+ Mac 可跑）或 `--dequantize-experts` 全参 26B RLVR（128 GB+ Mac） |
| **Qwen4-35B-A3B** | 35B-A3B 混合 GDN + QSA + 256 专家 MoE + PLE | 全参 35B RLVR + 0 显存 `mmap` N-gram 卸载 + 8-bit Muon（256 GB Mac） |

### 我手上的 Mac 能跑什么？

| 统一内存 | 支持的训练任务 | 峰值显存 | 说明 |
| :--- | :--- | :--- | :--- |
| **48 GB – 64 GB** | **Inkling-2-Mini**（26.4B 循环 MoE）原生混合精度 RLVR | ~41.3 GB | Countdown 24 步 DAPO 实测显存全程锁死 |
| **128 GB – 192 GB** | **Inkling-2-Mini** 全参数 26B MoE RLVR | ~90–120 GB | 启动时追加 `--dequantize-experts` |
| **256 GB+** | **Qwen4-35B-A3B** 全参数 35B RLVR | <256 GB | 41 GB PLE 表走 0 显存 `mmap` 卸载 + 8-bit Muon |
| **多台 Mac（雷雳 5）** | 多机数据并行 / Rollout 与 Learner 分离 | 线性扩展 | 路线图中：基于 Thunderbolt RDMA（`JACCL`） |

## 快速开始

环境要求：Apple Silicon Mac（macOS）、Python 3.11–3.13、[uv](https://docs.astral.sh/uv/)。

```bash
git clone https://github.com/metal-rl/MetalRL.git
cd MetalRL

uv sync --extra dev
uv run metalrl info
uv run pytest
```

## 开源数据集实测曲线

以下为 **Inkling-2-Mini**（26.4B 循环 MoE，原生 NVFP4 + MXFP8）在开源数据集 [`Jiayi-Pan/Countdown-Tasks-3to4`](https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4) 上单台 Apple M5 Ultra Mac Studio 实跑 24 步 DAPO RLVR 的真实曲线（峰值显存全程锁死 **`41.3 GB`**、平均 KL **`0.00045`**、前 12 步平均 Reward **`0.471`** → 末 6 步 **`0.709`**，同时平均输出长度从 **`313 → 237`** tokens 收敛得更短更准）：

<p align="center">
  <img alt="Inkling-2-Mini Countdown RLVR 训练曲线" src="docs/_static/inkling2_countdown_curve.svg" width="100%">
</p>

## 使用示例

### Inkling-2-Mini RLVR（Countdown / Math）

```bash
uv sync --extra svg
uv run python scripts/train_inkling2_mini.py \
  --model /path/to/Inkling-2-Mini-nvfp4 \
  --task countdown \
  --dataset Jiayi-Pan/Countdown-Tasks-3to4 \
  --num-problems 128 \
  --steps 24 \
  --prompts-per-step 2 \
  --group-size 4 \
  --max-tokens 448 \
  --muon-lr 1.5e-5 \
  --adamw-lr 3e-6 \
  --checkpoint-dir runs/inkling2_countdown \
  --checkpoint-every 12 \
  --log-jsonl runs/inkling2_countdown/metrics.jsonl
```

在 128–256 GB Mac 上可追加 `--dequantize-experts` 开启全参数 26B MoE 训练；追加 `--resume` 可自动从最新 checkpoint 断点续训。

### Qwen4-35B-A3B 全参数 RLVR（Countdown / Math / SVG）

```bash
uv run python scripts/train_qwen4_35b.py \
  --model /path/to/Qwen4-35B-A3B \
  --task countdown \
  --steps 10 \
  --group-size 4 \
  --max-tokens 384 \
  --state-bits 8 \
  --checkpoint-dir runs/qwen4_countdown \
  --checkpoint-every 5 \
  --log-jsonl runs/qwen4_countdown/metrics.jsonl
```

### 绘制训练曲线（零额外依赖 SVG）

```bash
uv run python scripts/plot_metrics.py runs/inkling2_countdown/metrics.jsonl -o runs/inkling2_countdown/curve.svg
```

## 路线图

- **单机 UMA**：同驻零拷贝 Batched Rollout/Learner、自定义 Metal 内核（融合 BF16/FP16 随机舍入 & 8-bit 分块量化/反量化）、真 $O(\text{chunk} \times V)$ 解耦 Head 反向、逐层梯度检查点、Checkpoint 断点续训、零显存 `mmap` 词表卸载、Countdown/Math/SVG 验证器、深度支持 **Inkling-2-Mini** 与 **Qwen4-35B-A3B**。
- **更多内核与 Rollout 加速**：融合 Metal Chunked Cross-Entropy 内核、可微 GDN / Banded-Mask Metal 反向内核、MXFP8 Rollout 精度及沙箱代码执行验证器。
- **多机 RDMA 堆叠（`JACCL`）**：基于 Thunderbolt RDMA 的多机数据并行梯度聚合，以及 Rollout/Learner 角色分离。
- **集群级扩展**：带 Off-Policy 纠偏（TIS / CISPO）的异步 Rollout/Learner 池。

## 文档

架构设计与精度/显存模型详见 [docs/architecture.md](docs/architecture.md)。

## 开源协议

Apache-2.0 — 详见 [LICENSE](LICENSE)。
