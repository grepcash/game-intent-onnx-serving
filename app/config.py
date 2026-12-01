from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    # Supported inference backends: pytorch | ort_fp32 | ort_int8
    backend: str = os.getenv("MODEL_BACKEND", "ort_int8")
    model_dir: str = os.getenv("MODEL_DIR", "artifacts/pt_model")
    onnx_fp32_path: str = os.getenv("ONNX_FP32_PATH", "artifacts/onnx/model_fp32.onnx")
    onnx_int8_path: str = os.getenv("ONNX_INT8_PATH", "artifacts/onnx/model_int8.onnx")

    # Tokenization & ORT CPU thread pool parameters
    max_length: int = int(os.getenv("MAX_LENGTH", "128"))
    intra_op_threads: int = int(os.getenv("INTRA_OP_THREADS", "4"))

    # Dynamic batching parameters
    enable_batching: bool = os.getenv("ENABLE_BATCHING", "true").lower() == "true"
    enable_length_bucketing: bool = (
        os.getenv("ENABLE_LENGTH_BUCKETING", "true").lower() == "true"
    )
    length_bucket_threshold_chars: int = int(os.getenv("LENGTH_BUCKET_THRESHOLD_CHARS", "200"))
    max_batch_size: int = int(os.getenv("MAX_BATCH_SIZE", "16"))
    max_wait_ms: int = int(os.getenv("MAX_WAIT_MS", "10"))
    max_queue_size: int = int(os.getenv("MAX_QUEUE_SIZE", "512"))


INTENT_LABELS = {
    0: "payment_billing",
    1: "withdrawal_issue",
    2: "account_ban",
    3: "cheating_report",
    4: "tournament_rules",
    5: "technical_bug",
}

settings = Settings()
