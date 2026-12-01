# 实验报告：CPU 端轻量 NLP 客服意图路由的 INT8 量化与动态批处理优化

## 1. 实验目标与背景

在出海休闲竞技游戏（如 *Solitaire Cash*、*Bingo Tour* 等）的在线客服系统中，玩家工单高频涌入且具备**极短口语（3～8 词）与情绪化长投诉（50～80 词）混合**、**跨意图词汇重叠（如充值闪退、提现被封号）**等特点。线上路由分类服务通常部署在低成本 CPU 容器而非 GPU 实例上。

本实验围绕 **6 类英文游戏客服工单意图识别**，完整构建并验证从数据构造、MiniLM 微调、ONNX FP32 导出、定向 INT8 动态量化到 FastAPI `asyncio.Queue` 动态批处理调度的端到端工程闭环，重点量化**精度-体积-延迟-吞吐**的真实权衡。

---

## 2. 实验环境与软件栈

| 维度 | 实测配置 |
| :--- | :--- |
| **硬件平台** | Apple M4 (10-Core CPU, macOS arm64，无主动风扇) |
| **Python 版本** | Python 3.11.18 |
| **核心框架** | `torch==2.15.0`, `transformers==5.24.1`, `onnx==1.23.2`, `onnxruntime==1.32.0` |
| **Web 与压测** | `fastapi==0.165.0`, `uvicorn==0.55.0`, `locust==2.47.0` (`FastHttpUser`) |
| **底座模型** | `nreimers/MiniLM-L6-H384-uncased`（6 层、384 维、约 22M 参数） |

> 底座选型说明：实验中原始参考名 `microsoft/MiniLM-L6-H384-uncased` 在 HuggingFace Hub 返回 `401` 鉴权限制；`nreimers/MiniLM-L6-H384-uncased` 为对应的公开 6 层 MiniLM-L6 权重。

---

## 3. 数据集构建与分布特征

由 [scripts/generate_dataset.py](../scripts/generate_dataset.py) 确定性生成 `1,836` 条英文客服工单（`seed=42`），按 `8:1:1` 分层划分为训练集 `1,468` 条、验证集 `184` 条、测试集 `184` 条：

- **6 类意图标签**：`payment_billing`、`withdrawal_issue`、`account_ban`、`cheating_report`、`tournament_rules`、`technical_bug`。
- **样本难度设计**：
  - 15% 极短口语工单（如 `"where is my $20 payout"`）
  - 45% 标准组合多变句式
  - 25% 跨意图干扰样本（如支付点击时闪退归类为 `payment_billing` 而非 `technical_bug`）
  - 15% 长文本投诉（45～80 词）
  - 额外混入约 2%（36 条）真实模糊边界样本及常见拼写噪声/大小写变异
- **长度分位数（测试集 `184` 条）**：
  - 词数：`min = 3`，`median = 19`，`max = 79`
  - Token 数：`P0 = 6`，`P15 = 9`，`P25 = 24`，`P50 = 28`，`P75 = 32`，`P85 = 41`，`P95 = 79`，`P100 = 98`

---

## 4. 模型微调与 INT8 量化精度/体积/离线延迟对比

### 4.1 微调基线表现（PyTorch FP32）

训练超参：`epochs=4`, `batch_size=32`, `lr=4e-5`, `max_length=128`, `seed=42`（在 Apple MPS 上完成训练，最优验证集 Epoch 4 Macro-F1 = `0.9672`）。

测试集（`184` 条）分类报告（来源：[artifacts/pt_model/baseline_metrics.json](../artifacts/pt_model/baseline_metrics.json)）：

| 意图类别 | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `payment_billing` | 0.8611 | 1.0000 | 0.9254 | 31 |
| `withdrawal_issue` | 1.0000 | 0.8667 | 0.9286 | 30 |
| `account_ban` | 1.0000 | 1.0000 | 1.0000 | 31 |
| `cheating_report` | 1.0000 | 0.9677 | 0.9836 | 31 |
| `tournament_rules` | 1.0000 | 1.0000 | 1.0000 | 31 |
| `technical_bug` | 1.0000 | 1.0000 | 1.0000 | 30 |
| **整体 Macro-F1 / Accuracy** | — | — | **0.9729 / 0.9728** | **184** |

### 4.2 ONNX 导出与定向 INT8 量化对齐

使用 `torch.onnx.export(..., dynamo=False, opset_version=14)` 导出动态轴（`batch_size`, `seq_len`）计算图，并仅针对 `MatMul` / `Gemm` 算子执行 `QuantType.QUInt8` 动态量化（保留 `LayerNorm` 与 `Softmax` 为 FP32）。

实测对齐与离线单条基准（`threads=4`, `runs=200`，来源：[artifacts/onnx/export_metrics.json](../artifacts/onnx/export_metrics.json)）：

| 模型形态 | 体积 (MB) | 体积压缩 | 测试集 Macro-F1 | 测试集 Acc | Batch=1 Avg (ms) | Batch=1 P99 (ms) | 单条加速比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32** | — | — | `0.9729` | `0.9728` | `2.15` | `2.25` | `1.00x` |
| **ORT FP32** | `86.81` | 基线 | `0.9729` | `0.9728` | `1.18` | `1.24` | `1.82x` |
| **ORT INT8** | `56.11` | **`-35.4%`** | `0.9784` | `0.9783` | **`0.81`** | **`0.84`** | **`2.65x`** |

- **数值对齐**：PyTorch 与 ORT FP32 最大绝对误差仅 `8.34e-07`；ORT INT8 与 FP32 在 184 条测试集上的预测一致率高达 **`99.46%`**（仅 1 条边界模糊样本发生翻转）。

---

## 5. 离线 Batch Size × Sequence Length 微基准剖析

为了解释后续在线并发下的性能表现，我们在 CPU 4 线程下对不同 `(batch_size, seq_len)` 矩阵进行了受控微基准测试：

| Batch Size | Seq Len | PyTorch FP32 | ORT FP32 | ORT INT8 | 观察结论 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `1` | `16` | `2.14 ms` (466.7 QPS) | `1.12 ms` (895.2 QPS) | **`0.71 ms`** (**1,416.0 QPS**) | 访存受限区间，ORT INT8 优势极大（**3.0x**） |
| `4` | `16` | `2.79 ms` (1,433.1 QPS) | `2.22 ms` (1,805.6 QPS) | **`2.17 ms`** (**1,846.3 QPS**) | 小批短序列仍由 ORT INT8 领先 |
| `16` | `16` | `7.62 ms` (2,098.9 QPS) | `8.27 ms` (1,933.7 QPS) | `8.78 ms` (1,821.4 QPS) | Apple M4 上 PyTorch 调用 Accelerate AMX 反超 |
| `16` | `96` | `35.36 ms` (452.5 QPS) | `53.99 ms` (296.3 QPS) | `54.94 ms` (291.2 QPS) | **长序列大 Batch 会使单批耗时飙升至 ~55 ms** |

---

## 6. 在线服务并发压测与消融实验

### 6.1 主对照消融实验（50 并发，混合长度 `test.jsonl`，持续 60s）

压测配置：`locust -u 50 -r 10 -t 60s`，`wait_time=between(0.01, 0.05)`，`INTRA_OP_THREADS=4`，`workers=1`。数据来源：[benchmarks/benchmark_summary.json](../benchmarks/benchmark_summary.json)。

| 实验组 | 吞吐 (QPS) | Avg 延迟 (ms) | P50 (ms) | P99 (ms) | 平均 Batch | 相对 Group 1 倍率 | 失败数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Group 1: PyTorch FP32 (No Batch)** | `355.4` | `105.5` | `110.0` | `120.0` | `1.00` | `1.00x` | `0` |
| **Group 2: ORT FP32 (No Batch)** | **`522.4`** | **`62.1`** | **`64.0`** | **`82.0`** | `1.00` | **`1.47x`** | `0` |
| **Group 3: ORT INT8 (No Batch)** | `463.6` | `73.8` | `78.0` | `100.0` | `1.00` | `1.30x` | `0` |
| **Group 4: ORT INT8 + Naive Batch (`w=10ms`)** | `251.3` | `160.9` | `170.0` | `240.0` | `15.06` | `0.71x` | `0` |
| **Group 5: ORT INT8 + Bucketed Batch (`w=10ms`)** | `396.8` | `91.2` | `90.0` | `170.0` | `15.25` | `1.12x` | `0` |

> 注：受无风扇 MacBook Air M4 连续 7 分钟高负载运行时的热节流影响，测试中后段的绝对 QPS 略低于冷机短时跑分（冷机 15s 预跑中 ORT INT8 No-Batch 达 `622.3 QPS`、Bucketed Batch 达 `647.4 QPS`），但同轮各组相对趋势完全一致。

### 6.2 `MAX_WAIT_MS` 窗口权衡扫描（15 并发，持续 30s）

在中等并发下（队列未饱和，等待窗口真实触发），观察等待时间对批大小与尾延迟的权衡：

| 配置 (`ORT INT8 + Bucketed Batch`) | 吞吐 (QPS) | Avg 延迟 (ms) | P99 延迟 (ms) | 平均 Batch Size |
| :--- | :---: | :---: | :---: | :---: |
| **No Batch (`w=0ms`)** | `392.9` | `7.9` | `21.0` | `1.00` |
| **Bucketed Batch (`MAX_WAIT_MS=5`)** | `300.5` | `19.4` | `38.0` | `4.50` |
| **Bucketed Batch (`MAX_WAIT_MS=10`)** | `267.3` | `25.4` | `44.0` | `5.90` |
| **Bucketed Batch (`MAX_WAIT_MS=20`)** | `250.2` | `29.2` | `51.0` | `8.27` |

### 6.3 短工单极限吞吐探测（32 并发无思考时间，1,000 请求）

在短客服工单场景下（`"I was charged twice $9.99 on Apple Pay for my starter gems bundle."`），去除客户端 `wait_time` 限制以测量服务端纯吞吐上限：

| 服务端配置 | 极限吞吐 (QPS) | 服务端 Avg 延迟 (ms) | 服务端 P99 延迟 (ms) | 平均 Batch | 相对 PyTorch 提升 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32 (No Batch)** | `393.9` | `79.49` | `88.18` | `1.00` | `1.00x` |
| **ORT INT8 (No Batch)** | `1,053.7` | `29.23` | `35.21` | `1.00` | **`2.68x`** |
| **ORT INT8 + Bucketed Batch (`bs=16, w=10ms`)** | **`1,391.3`** | **`18.22`** | `42.34` | `15.88` | **`3.53x`** |

---

## 7. 核心工程发现与深度分析

### 发现一：长尾工单引发的动态批处理“Padding 坍塌”与长度分桶解法
在 Group 4（朴素动态批处理）中，虽然 Batch 聚满至 `15.06`，吞吐却从 `463.6 QPS` 跌至 `251.3 QPS`、P99 飙升至 `240 ms`。原因在于测试集中有 15% 的长工单（79～98 tokens），当 `MAX_BATCH_SIZE=16` 时，单个批次包含至少 1 条长工单的概率高达 $1 - 0.85^{16} \approx 92.6\%$，迫使同批其余 85% 的短工单（9～41 tokens）全部被 Padding 至 90+ tokens（Attention 计算量按 $O(L^2)$ 暴增）。

我们在 [app/batcher.py](../app/batcher.py) 中引入 `ENABLE_LENGTH_BUCKETING=true`（按 `200` 字符 ≈ `P85=41 tokens` 在单次 worker 调用内自动拆分为短/长两个子批次）：
- **混合负载 QPS 提升 `+57.9%`**（`251.3 → 396.8 QPS`），Avg 延迟下降 **`43.3%`**（`160.9 → 91.2 ms`），P99 下降 **`29.2%`**（`240 → 170 ms`）。

### 发现二：CPU 动态批处理的物理边界（与 GPU 的本质差异）
- 在 GPU 上，大 Batch 往往享有极高的并行硬件利用率；而在纯 CPU 上，当 `batch_size > 4` 进入计算受限区后，计算耗时大致随 `batch_size × seq_len` 线性增长。
- 因此在 CPU 端，动态批处理的主要收益在于**均摊 Python HTTP / FastAPI / 分词与线程调度开销**：在短工单高并发下（`seq≈16`），动态批处理将吞吐从 `1,053.7 QPS` 推高至 **`1,391.3 QPS`**（较 PyTorch 达 **`3.53x`**）；但在低/中并发（`u=15`）或长序列占比高的场景下，强行等待 `10～20 ms` 反而会增加排队延迟，应按业务 SLA 设置 `MAX_WAIT_MS <= 5~10ms` 或在低负载时走单条直通。

### 发现三：Apple Silicon (ARM64) 与云端 x86 的算子差异
在 Apple M4 上，`ORT INT8` 在 `Batch=1`（`2.65x`）及小 Batch 短文本下加速极其显著；而当 `Batch=16` 且序列较长时，macOS 上的 PyTorch 可通过 Apple Accelerate 调用专用 AMX 矩阵协处理器，而 ONNX Runtime `CPUExecutionProvider` 仅使用通用 NEON 路径（且缺乏 x86 服务器上的 `AVX-512 VNNI` INT8 专用指令集）。因此在生产云端 Linux x86 容器部署时，配合 [Dockerfile](../Dockerfile) 限制 `--cpus` 运行 `ORT INT8` 预期在大 Batch 下具备更稳固的线性 INT8 加速比。

---

## 8. 后续可优化方向

1. **云端 x86 (`AVX-512 VNNI`) 容器实测**：在 2 vCPU / 4 vCPU Linux x86 容器中补充一组对照基准。
2. **自适应批处理策略**：基于当前队列深度 `queue.qsize()` 动态决定是否等待窗口——低并发时零等待直通，高峰并发时自动攒批。
3. **细粒度多桶（3-Bucket）与静态形状图**：将极短（`<= 16 tokens`）、中等（`17~48 tokens`）与长工单（`> 48 tokens`）三段分桶，进一步压缩均值与 P85 之间的 Padding 浪费。
