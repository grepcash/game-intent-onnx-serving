from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

INTENT_LABELS: Dict[int, str] = {
    0: "payment_billing",
    1: "withdrawal_issue",
    2: "account_ban",
    3: "cheating_report",
    4: "tournament_rules",
    5: "technical_bug",
}
LABEL2ID: Dict[str, int] = {v: k for k, v in INTENT_LABELS.items()}


def export_to_onnx(model, tokenizer, onnx_fp32_path: Path, max_length: int = 128) -> None:
    model.eval()
    dummy_inputs = tokenizer(
        "My diamond purchase failed after payment was deducted.",
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=max_length,
    )

    onnx_fp32_path.parent.mkdir(parents=True, exist_ok=True)

    # Export only input_ids & attention_mask via TorchScript ONNX exporter (dynamo=False)
    torch.onnx.export(
        model,
        (dummy_inputs["input_ids"], dummy_inputs["attention_mask"]),
        str(onnx_fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "logits": {0: "batch_size"},
        },
        opset_version=14,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"[Export] FP32 ONNX saved to: {onnx_fp32_path}")


def quantize_to_int8(onnx_fp32_path: Path, onnx_int8_path: Path) -> None:
    # Quantize only MatMul / Gemm weights to QUInt8; keep LayerNorm & Softmax in FP32
    quantize_dynamic(
        model_input=str(onnx_fp32_path),
        model_output=str(onnx_int8_path),
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QUInt8,
    )
    print(f"[Quantize] INT8 ONNX saved to: {onnx_int8_path}")


def build_ort_session(onnx_path: Path, num_threads: int) -> ort.InferenceSession:
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.intra_op_num_threads = num_threads
    sess_opts.inter_op_num_threads = 1
    sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(
        str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )


def evaluate_test_set(
    model,
    tokenizer,
    sess_fp32: ort.InferenceSession,
    sess_int8: ort.InferenceSession,
    test_path: Path,
    max_length: int = 128,
    batch_size: int = 32,
) -> Dict:
    records: List[Dict] = []
    with test_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    texts = [r["text"] for r in records]
    y_true = np.array(
        [r["label_id"] if "label_id" in r else LABEL2ID[r["label"]] for r in records],
        dtype=np.int64,
    )

    preds_pt, preds_fp32, preds_int8 = [], [], []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        enc_pt = tokenizer(
            chunk, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        )
        enc_np = {
            "input_ids": enc_pt["input_ids"].numpy().astype(np.int64),
            "attention_mask": enc_pt["attention_mask"].numpy().astype(np.int64),
        }

        with torch.inference_mode():
            pt_logits = model(
                input_ids=enc_pt["input_ids"], attention_mask=enc_pt["attention_mask"]
            ).logits.numpy()
        fp32_logits = sess_fp32.run(["logits"], enc_np)[0]
        int8_logits = sess_int8.run(["logits"], enc_np)[0]

        preds_pt.append(np.argmax(pt_logits, axis=-1))
        preds_fp32.append(np.argmax(fp32_logits, axis=-1))
        preds_int8.append(np.argmax(int8_logits, axis=-1))

    y_pt = np.concatenate(preds_pt)
    y_fp32 = np.concatenate(preds_fp32)
    y_int8 = np.concatenate(preds_int8)

    results = {
        "test_samples": len(texts),
        "pytorch_fp32": {
            "macro_f1": round(float(f1_score(y_true, y_pt, average="macro")), 4),
            "accuracy": round(float(accuracy_score(y_true, y_pt)), 4),
        },
        "ort_fp32": {
            "macro_f1": round(float(f1_score(y_true, y_fp32, average="macro")), 4),
            "accuracy": round(float(accuracy_score(y_true, y_fp32)), 4),
        },
        "ort_int8": {
            "macro_f1": round(float(f1_score(y_true, y_int8, average="macro")), 4),
            "accuracy": round(float(accuracy_score(y_true, y_int8)), 4),
        },
        "int8_vs_fp32_agreement_pct": round(float(np.mean(y_fp32 == y_int8) * 100), 2),
        "macro_f1_drop_vs_pt": round(
            float(
                f1_score(y_true, y_pt, average="macro")
                - f1_score(y_true, y_int8, average="macro")
            ),
            4,
        ),
    }

    print("\n=== Test Set Accuracy & Macro-F1 Comparison ===")
    print(f"Samples        : {results['test_samples']}")
    print(
        f"PyTorch FP32   | Macro-F1: {results['pytorch_fp32']['macro_f1']:.4f} "
        f"| Acc: {results['pytorch_fp32']['accuracy']:.4f}"
    )
    print(
        f"ORT FP32       | Macro-F1: {results['ort_fp32']['macro_f1']:.4f} "
        f"| Acc: {results['ort_fp32']['accuracy']:.4f}"
    )
    print(
        f"ORT INT8       | Macro-F1: {results['ort_int8']['macro_f1']:.4f} "
        f"| Acc: {results['ort_int8']['accuracy']:.4f} "
        f"| F1 drop: {results['macro_f1_drop_vs_pt']:+.4f} "
        f"| Agreement: {results['int8_vs_fp32_agreement_pct']:.2f}%"
    )
    return results


def _measure_latency(fn, runs: int, warmup: int = 20) -> Tuple[float, float, float]:
    for _ in range(warmup):
        fn()
    latencies = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        latencies.append((time.perf_counter() - t0) * 1000)
    return (
        round(float(np.mean(latencies)), 2),
        round(float(np.percentile(latencies, 50)), 2),
        round(float(np.percentile(latencies, 99)), 2),
    )


def verify_and_benchmark(
    model,
    tokenizer,
    onnx_fp32_path: Path,
    onnx_int8_path: Path,
    test_data_path: Path | None = None,
    num_threads: int = 4,
    runs: int = 200,
) -> Dict:
    sample_texts = [
        "I paid $19.99 for the starter bundle but never received my gems.",
        "My tournament withdrawal has been pending for over 72 hours.",
        "Player ID 998120 was using speed hacks in cash solitaire match.",
        "The app keeps crashing on iOS 18 right after entering the lobby.",
    ]

    enc_pt = tokenizer(sample_texts, return_tensors="pt", padding=True, truncation=True, max_length=128)
    enc_np = {
        "input_ids": enc_pt["input_ids"].numpy().astype(np.int64),
        "attention_mask": enc_pt["attention_mask"].numpy().astype(np.int64),
    }

    torch.set_num_threads(num_threads)
    model.eval()
    with torch.inference_mode():
        pt_logits = model(
            input_ids=enc_pt["input_ids"], attention_mask=enc_pt["attention_mask"]
        ).logits.numpy()

    sess_fp32 = build_ort_session(onnx_fp32_path, num_threads)
    sess_int8 = build_ort_session(onnx_int8_path, num_threads)

    ort_fp32_logits = sess_fp32.run(["logits"], enc_np)[0]
    ort_int8_logits = sess_int8.run(["logits"], enc_np)[0]

    max_diff_fp32 = float(np.max(np.abs(pt_logits - ort_fp32_logits)))
    max_diff_int8 = float(np.max(np.abs(pt_logits - ort_int8_logits)))
    int8_top1_match = float(
        np.mean(np.argmax(pt_logits, axis=-1) == np.argmax(ort_int8_logits, axis=-1)) * 100
    )

    print("\n=== Numerical Alignment ===")
    print(f"PyTorch vs ORT FP32 max abs diff : {max_diff_fp32:.6e}")
    print(f"PyTorch vs ORT INT8 max abs diff : {max_diff_int8:.6e}")
    print(f"INT8 Top-1 prediction agreement  : {int8_top1_match:.1f}%")

    test_eval = None
    if test_data_path and test_data_path.exists():
        test_eval = evaluate_test_set(model, tokenizer, sess_fp32, sess_int8, test_data_path)

    # Batch=1 offline latency (mixed realistic length)
    single_pt = tokenizer(sample_texts[0], return_tensors="pt", truncation=True, max_length=128)
    single_np = {
        "input_ids": single_pt["input_ids"].numpy().astype(np.int64),
        "attention_mask": single_pt["attention_mask"].numpy().astype(np.int64),
    }

    with torch.inference_mode():
        pt_b1 = _measure_latency(
            lambda: model(input_ids=single_pt["input_ids"], attention_mask=single_pt["attention_mask"]),
            runs=runs,
        )
    fp32_b1 = _measure_latency(lambda: sess_fp32.run(["logits"], single_np), runs=runs)
    int8_b1 = _measure_latency(lambda: sess_int8.run(["logits"], single_np), runs=runs)

    # Batch=16 offline throughput & latency
    batch16_texts = (sample_texts * 4)[:16]
    b16_pt = tokenizer(batch16_texts, return_tensors="pt", padding=True, truncation=True, max_length=128)
    b16_np = {
        "input_ids": b16_pt["input_ids"].numpy().astype(np.int64),
        "attention_mask": b16_pt["attention_mask"].numpy().astype(np.int64),
    }
    with torch.inference_mode():
        pt_b16 = _measure_latency(
            lambda: model(input_ids=b16_pt["input_ids"], attention_mask=b16_pt["attention_mask"]),
            runs=max(50, runs // 2),
            warmup=10,
        )
    fp32_b16 = _measure_latency(
        lambda: sess_fp32.run(["logits"], b16_np), runs=max(50, runs // 2), warmup=10
    )
    int8_b16 = _measure_latency(
        lambda: sess_int8.run(["logits"], b16_np), runs=max(50, runs // 2), warmup=10
    )

    fp32_mb = round(os.path.getsize(onnx_fp32_path) / (1024 * 1024), 2)
    int8_mb = round(os.path.getsize(onnx_int8_path) / (1024 * 1024), 2)
    size_reduction_pct = round((1.0 - int8_mb / fp32_mb) * 100, 1)

    print(f"\n=== Offline Single-Request Benchmark (CPU, Batch=1, threads={num_threads}) ===")
    print(f"PyTorch FP32 | avg: {pt_b1[0]:6.2f} ms | P50: {pt_b1[1]:6.2f} ms | P99: {pt_b1[2]:6.2f} ms")
    print(
        f"ORT FP32     | avg: {fp32_b1[0]:6.2f} ms | P50: {fp32_b1[1]:6.2f} ms | P99: {fp32_b1[2]:6.2f} ms "
        f"| size: {fp32_mb:.2f} MB"
    )
    print(
        f"ORT INT8     | avg: {int8_b1[0]:6.2f} ms | P50: {int8_b1[1]:6.2f} ms | P99: {int8_b1[2]:6.2f} ms "
        f"| size: {int8_mb:.2f} MB (-{size_reduction_pct}%) | speedup vs PT: {pt_b1[0] / int8_b1[0]:.2f}x"
    )

    print(f"\n=== Offline Batch=16 Benchmark (CPU, threads={num_threads}) ===")
    print(
        f"PyTorch FP32 | avg: {pt_b16[0]:6.2f} ms | P99: {pt_b16[2]:6.2f} ms "
        f"| throughput: {16000.0 / pt_b16[0]:.1f} req/s"
    )
    print(
        f"ORT FP32     | avg: {fp32_b16[0]:6.2f} ms | P99: {fp32_b16[2]:6.2f} ms "
        f"| throughput: {16000.0 / fp32_b16[0]:.1f} req/s"
    )
    print(
        f"ORT INT8     | avg: {int8_b16[0]:6.2f} ms | P99: {int8_b16[2]:6.2f} ms "
        f"| throughput: {16000.0 / int8_b16[0]:.1f} req/s | speedup vs PT: {pt_b16[0] / int8_b16[0]:.2f}x"
    )

    return {
        "threads": num_threads,
        "alignment": {
            "pt_vs_ort_fp32_max_abs_diff": max_diff_fp32,
            "pt_vs_ort_int8_max_abs_diff": max_diff_int8,
            "sample_top1_match_pct": int8_top1_match,
        },
        "model_size_mb": {
            "ort_fp32": fp32_mb,
            "ort_int8": int8_mb,
            "reduction_pct": size_reduction_pct,
        },
        "test_set_eval": test_eval,
        "offline_batch1_ms": {
            "pytorch_fp32": {"avg": pt_b1[0], "p50": pt_b1[1], "p99": pt_b1[2]},
            "ort_fp32": {"avg": fp32_b1[0], "p50": fp32_b1[1], "p99": fp32_b1[2]},
            "ort_int8": {"avg": int8_b1[0], "p50": int8_b1[1], "p99": int8_b1[2]},
            "speedup_int8_vs_pt": round(pt_b1[0] / int8_b1[0], 2),
        },
        "offline_batch16_ms": {
            "pytorch_fp32": {
                "avg": pt_b16[0],
                "p50": pt_b16[1],
                "p99": pt_b16[2],
                "qps": round(16000.0 / pt_b16[0], 1),
            },
            "ort_fp32": {
                "avg": fp32_b16[0],
                "p50": fp32_b16[1],
                "p99": fp32_b16[2],
                "qps": round(16000.0 / fp32_b16[0], 1),
            },
            "ort_int8": {
                "avg": int8_b16[0],
                "p50": int8_b16[1],
                "p99": int8_b16[2],
                "qps": round(16000.0 / int8_b16[0], 1),
            },
            "speedup_int8_vs_pt": round(pt_b16[0] / int8_b16[0], 2),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-dir",
        type=str,
        default="artifacts/pt_model",
        help="Local fine-tuned model directory or HuggingFace model ID",
    )
    parser.add_argument("--output-dir", type=str, default="artifacts/onnx")
    parser.add_argument("--test-data", type=str, default="data/test.jsonl")
    parser.add_argument("--num-labels", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--runs", type=int, default=200)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_dir, num_labels=args.num_labels
    )

    out_dir = Path(args.output_dir)
    fp32_path = out_dir / "model_fp32.onnx"
    int8_path = out_dir / "model_int8.onnx"

    export_to_onnx(model, tokenizer, fp32_path)
    quantize_to_int8(fp32_path, int8_path)

    test_path = Path(args.test_data) if args.test_data else None
    with torch.inference_mode():
        metrics = verify_and_benchmark(
            model,
            tokenizer,
            fp32_path,
            int8_path,
            test_data_path=test_path,
            num_threads=args.threads,
            runs=args.runs,
        )

    metrics_path = out_dir / "export_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\n[Done] Export & offline benchmark metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
