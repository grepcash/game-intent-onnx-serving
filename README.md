# Game CS Intent Serving — CPU ONNX INT8 & Dynamic Batching

面向英文游戏客服工单场景的轻量级意图路由推理服务：基于 **MiniLM-L6 (22M)** 微调 6 分类基线，结合 **ONNX Runtime INT8 动态量化** 与 **FastAPI `asyncio.Queue` 长度分桶动态批处理**，在纯 CPU 环境下实现高性价比、低延迟、可一键复现的在线推理服务与基准评测体系。

> 详细实验过程、消融分析与架构剖析请见：[docs/EXPERIMENT_REPORT.md](docs/EXPERIMENT_REPORT.md)

---

## 核心实验结论摘要

在 **Apple M4 (macOS arm64, 4 threads)** 上的全链路实测结果：

| 指标维度 | PyTorch FP32 | ORT FP32 | ORT INT8 | 对比结论 |
| :--- | :---: | :---: | :---: | :--- |
| **测试集 Macro-F1** (184 条) | `0.9729` | `0.9729` | `0.9784` | INT8 预测一致率 `99.46%`，无精度退化 |
| **模型磁盘体积** | — | `86.81 MB` | `56.11 MB` | **压缩 `-35.4%`**（保留 LayerNorm/Softmax FP32） |
| **离线单条延迟** (`Batch=1`) | `2.15 ms` | `1.18 ms` | `0.81 ms` | **提速 `2.65x`**（P99 `2.25 ms → 0.84 ms`） |
| **短工单极限吞吐** (32 并发) | `393.9 QPS` | — | `1,391.3 QPS` (Batch=16) | **吞吐提升 `3.53x`**，平均延迟 `79.49 ms → 18.22 ms` |
| **混合长尾工单动态批** (50 并发) | `355.4 QPS` | `522.4 QPS` | `396.8 QPS` (Bucketed) / `251.3 QPS` (Naive) | 长度分桶消除长尾 Padding 退化，较朴素批处理 **QPS `+57.9%`** |

---

## 系统架构

```mermaid
flowchart LR
    C["HTTP Clients / Locust"] -->|"POST /v1/classify"| F["FastAPI Async Loop"]
    F -->|"put_nowait + Future"| Q["asyncio.Queue (Backpressure: 512)"]
    Q -->|"Batch Window (max_wait_ms / max_batch_size)"| B["DynamicBatcher + Length Bucketing"]
    B -->|"Single Worker Thread (max_workers=1)"| E["InferenceEngine (PyTorch / ORT FP32 / ORT INT8)"]
    E -->|"intra_op_num_threads=4"| CPU["CPU Thread Pool"]
```

### 关键工程设计

1. **事件循环与 CPU 推理隔离**：通过 `ThreadPoolExecutor(max_workers=1)` 将 CPU 密集型推理与 FastAPI 异步循环隔离，把线程并行算力完全交给 ONNX Runtime 内部 `intra_op_num_threads`，避免并发线程池争抢导致上下文切换抖动。
2. **定向 INT8 动态量化**：仅对 `MatMul` / `Gemm` 权重做 `QUInt8` 量化，保留 `LayerNorm` 与 `Softmax` 为 FP32，兼顾体积压缩与数值稳定性。
3. **长度分桶微批（Length Bucketing）**：针对游戏工单“极短口语（3 词）与情绪长小作文（79 词）并存”的特点，在工作线程内按字符阈值（默认 `200` chars ≈ `41` tokens）拆分短/长子批次，防止 15% 的长尾工单将整批短工单强行 Padding 到 90+ tokens。
4. **启动预热与背压保护**：`lifespan` 阶段执行单条及批处理 Warmup 消除冷启动 P99 毛刺；队列满载时立刻返回 `HTTP 503` 保护服务稳定性。

---

## 项目结构

```text
game-cs-intent-serving/
├── app/
│   ├── __init__.py
│   ├── config.py                # 环境变量配置（后端、线程数、批处理与分桶参数）
│   ├── engine.py                # 统一推理引擎（PyTorch / ORT FP32 / ORT INT8 + Warmup）
│   ├── batcher.py               # asyncio.Queue 动态批调度器 + 长度分桶 + 指标统计
│   └── main.py                  # FastAPI 服务入口（/health, /metrics, /v1/classify）
├── scripts/
│   ├── generate_dataset.py      # 可复现多长度、跨意图干扰英文客服工单生成器
│   ├── train_baseline.py        # 纯 PyTorch MiniLM-L6 微调与 F1 评估脚本
│   ├── export_and_quantize.py   # ONNX 导出、INT8 量化、数值对齐与测试集 F1/延迟对比
│   └── run_benchmarks.py        # 自动化全组 Locust 压测、Wait 窗口扫描与峰值探测
├── benchmarks/
│   ├── locustfile.py            # FastHttpUser 压测脚本（自动读取 test.jsonl 混合分布）
│   ├── benchmark_summary.json   # 实测压测汇总 JSON
│   └── result_*_stats.csv       # Locust 原始 CSV 压测记录
├── data/
│   ├── raw_tickets.jsonl        # 1,836 条英文游戏客服工单全集
│   ├── train.jsonl              # 训练集（1,468 条）
│   ├── val.jsonl                # 验证集（184 条）
│   └── test.jsonl               # 测试集（184 条）
├── artifacts/
│   ├── pt_model/baseline_metrics.json
│   └── onnx/export_metrics.json
├── tests/
│   └── test_service.py          # Pytest 单元测试与端到端接口测试
├── docs/
│   └── EXPERIMENT_REPORT.md     # 完整实验报告与工程分析
├── Dockerfile
├── requirements.txt
└── LICENSE
```

---

## 快速复现指南

### 1. 安装依赖

推荐使用 Python 3.11+：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 生成数据与微调基线模型

> 注：实验中使用公开可免鉴权拉取的 `nreimers/MiniLM-L6-H384-uncased`（6 层 384 维，22M 参数）作为底座。

```bash
python scripts/generate_dataset.py --output data/raw_tickets.jsonl --samples-per-class 300 --seed 42
python scripts/train_baseline.py --data-path data/raw_tickets.jsonl --epochs 4 --lr 4e-5 --batch-size 32
```

### 3. ONNX 导出、INT8 量化与测试集精度对齐

```bash
python scripts/export_and_quantize.py \
  --model-dir artifacts/pt_model \
  --test-data data/test.jsonl \
  --threads 4
```

### 4. 启动服务并验证接口

```bash
MODEL_DIR=artifacts/pt_model \
MODEL_BACKEND=ort_int8 \
ENABLE_BATCHING=true \
ENABLE_LENGTH_BUCKETING=true \
MAX_BATCH_SIZE=16 \
MAX_WAIT_MS=10 \
INTRA_OP_THREADS=4 \
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

调用示例：

```bash
curl -X POST http://127.0.0.1:8000/v1/classify \
  -H "Content-Type: application/json" \
  -d '{"text": "The app crashed right when I bought the $19.99 bundle and my Visa got charged twice."}'
```

### 5. 运行自动化全量压测与单元测试

```bash
# 运行单元与端到端测试
pytest -v

# 一键跑完 5 组对照 + Wait 窗口扫描 + 短文本峰值探测
python scripts/run_benchmarks.py --users 50 --spawn-rate 10 --duration 60s
```

### 6. Docker 容器化运行（模拟受限 CPU 配额）

```bash
docker build -t game-cs-intent-serving .
docker run --rm -p 8000:8000 --cpus="2.0" --memory="2g" \
  -e INTRA_OP_THREADS=2 \
  game-cs-intent-serving
```

---

## License

[MIT](LICENSE)
