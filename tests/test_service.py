from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Dict, List

import pytest
from fastapi.testclient import TestClient

from app.batcher import DynamicBatcher, QueueFullError
from app.config import INTENT_LABELS, Settings
from app.engine import InferenceEngine
from app.main import app


class FakeEngine:
    """Deterministic lightweight mock engine for testing DynamicBatcher behavior."""

    def __init__(self) -> None:
        self.recorded_batches: List[List[str]] = []

    def predict_batch(self, texts: List[str]) -> List[Dict]:
        self.recorded_batches.append(list(texts))
        bs = len(texts)
        return [
            {"intent": "payment_billing", "confidence": 0.99, "batch_size": bs}
            for _ in texts
        ]


def test_dynamic_batcher_length_bucketing() -> None:
    async def _run() -> None:
        fake = FakeEngine()
        batcher = DynamicBatcher(
            engine=fake,  # type: ignore[arg-type]
            max_batch_size=8,
            max_wait_ms=20,
            max_queue_size=32,
            enable_batching=True,
            enable_length_bucketing=True,
            length_bucket_threshold_chars=50,
        )
        batcher.start()
        try:
            short_txt = "charged twice $9.99"
            long_txt = "x " * 40  # 80 chars > 50 threshold
            results = await asyncio.gather(
                batcher.submit(short_txt),
                batcher.submit(long_txt),
                batcher.submit(short_txt),
            )
            assert len(results) == 3
            assert sorted(len(b) for b in fake.recorded_batches) == [1, 2]
            assert batcher.stats()["total_requests"] == 3
        finally:
            await batcher.stop()

    asyncio.run(_run())


def test_dynamic_batcher_queue_full_backpressure() -> None:
    async def _run() -> None:
        fake = FakeEngine()
        batcher = DynamicBatcher(
            engine=fake,  # type: ignore[arg-type]
            max_batch_size=4,
            max_wait_ms=10,
            max_queue_size=1,
            enable_batching=True,
        )
        # Do not start worker so queue stays full intentionally
        task = asyncio.create_task(batcher.submit("first ticket"))
        await asyncio.sleep(0)
        with pytest.raises(QueueFullError):
            await batcher.submit("second ticket overflow")
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    asyncio.run(_run())


@pytest.mark.skipif(
    not Path("artifacts/onnx/model_int8.onnx").exists(),
    reason="ONNX INT8 model artifact not built yet",
)
def test_fastapi_endpoints_ort_int8() -> None:
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        resp = client.post(
            "/v1/classify",
            json={"text": "My PayPal withdrawal of $50 has been pending for 5 days."},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["intent"] == "withdrawal_issue"
        assert body["confidence"] > 0.5
        assert body["intent"] in INTENT_LABELS.values()

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert metrics.json()["total_requests"] >= 1


@pytest.mark.skipif(
    not (
        Path("artifacts/pt_model/config.json").exists()
        and Path("artifacts/onnx/model_fp32.onnx").exists()
        and Path("artifacts/onnx/model_int8.onnx").exists()
    ),
    reason="Model artifacts not built yet",
)
def test_all_backends_agree_on_clear_tickets() -> None:
    samples = [
        "Double charged $19.99 on Apple Pay, please refund!",
        "Opponent ShadowKing99 finished the bingo board in 6 seconds using a bot.",
        "Game keeps crashing on iOS 18 right after today's update.",
    ]
    preds_by_backend = {}
    for backend in ("pytorch", "ort_fp32", "ort_int8"):
        eng = InferenceEngine(Settings(backend=backend))
        preds_by_backend[backend] = [r["intent"] for r in eng.predict_batch(samples)]

    assert preds_by_backend["pytorch"] == preds_by_backend["ort_fp32"]
    assert preds_by_backend["ort_fp32"] == preds_by_backend["ort_int8"]
    assert preds_by_backend["ort_int8"] == [
        "payment_billing",
        "cheating_report",
        "technical_bug",
    ]
