from __future__ import annotations

from typing import Dict, List

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.config import INTENT_LABELS, Settings


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


class InferenceEngine:
    """Unified CPU inference engine supporting PyTorch FP32, ORT FP32, and ORT INT8."""

    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.backend = cfg.backend
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_dir, use_fast=True)
        self.pt_model = None
        self.ort_session = None
        self.id2label: Dict[int, str] = dict(INTENT_LABELS)

        if self.backend == "pytorch":
            torch.set_num_threads(cfg.intra_op_threads)
            self.pt_model = AutoModelForSequenceClassification.from_pretrained(
                cfg.model_dir, num_labels=len(INTENT_LABELS)
            )
            self.pt_model.eval()
            if getattr(self.pt_model.config, "id2label", None) and not str(
                self.pt_model.config.id2label.get(0, "")
            ).startswith("LABEL_"):
                self.id2label = {int(k): v for k, v in self.pt_model.config.id2label.items()}
        elif self.backend in ("ort_fp32", "ort_int8"):
            onnx_path = cfg.onnx_fp32_path if self.backend == "ort_fp32" else cfg.onnx_int8_path
            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_opts.intra_op_num_threads = cfg.intra_op_threads
            sess_opts.inter_op_num_threads = 1
            sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            self.ort_session = ort.InferenceSession(
                onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"]
            )
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")

    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """
        Run batched classification with per-batch dynamic padding.

        Note on further optimization: if long-tail 128-token tickets frequently mix with
        short 8-token tickets inside one batch, padding waste increases FLOPs. A production
        upgrade is length-based micro-bucketing or fast-path bypass for ultra-long inputs.
        """
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.cfg.max_length,
            return_tensors="pt" if self.backend == "pytorch" else "np",
        )

        if self.backend == "pytorch":
            with torch.inference_mode():
                logits = self.pt_model(
                    input_ids=encoded["input_ids"],
                    attention_mask=encoded["attention_mask"],
                ).logits.numpy()
        else:
            ort_inputs = {
                "input_ids": encoded["input_ids"].astype(np.int64),
                "attention_mask": encoded["attention_mask"].astype(np.int64),
            }
            logits = self.ort_session.run(["logits"], ort_inputs)[0]

        probs = _softmax(logits)
        pred_ids = np.argmax(probs, axis=-1)
        batch_size = len(texts)

        return [
            {
                "intent": self.id2label.get(int(pred_ids[i]), f"intent_{int(pred_ids[i])}"),
                "confidence": round(float(probs[i, pred_ids[i]]), 4),
                "batch_size": batch_size,
            }
            for i in range(batch_size)
        ]

    def warmup(self) -> None:
        """Eliminate cold-start allocator/JIT P99 spikes before serving traffic."""
        dummy_single = ["Warmup ticket: payment failed during cash match."]
        dummy_batch = dummy_single * 4
        for _ in range(3):
            self.predict_batch(dummy_single)
        for _ in range(5):
            self.predict_batch(dummy_batch)
