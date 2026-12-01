from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.batcher import DynamicBatcher, QueueFullError
from app.config import settings
from app.engine import InferenceEngine


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000, description="Player support ticket text")


class ClassifyResponse(BaseModel):
    intent: str
    confidence: float
    batch_size: int
    latency_ms: float
    backend: str


engine: InferenceEngine | None = None
batcher: DynamicBatcher | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine, batcher
    engine = InferenceEngine(settings)
    engine.warmup()

    batcher = DynamicBatcher(
        engine=engine,
        max_batch_size=settings.max_batch_size,
        max_wait_ms=settings.max_wait_ms,
        max_queue_size=settings.max_queue_size,
        enable_batching=settings.enable_batching,
        enable_length_bucketing=settings.enable_length_bucketing,
        length_bucket_threshold_chars=settings.length_bucket_threshold_chars,
    )
    batcher.start()
    yield
    await batcher.stop()


app = FastAPI(title="Game CS Intent Routing Service", lifespan=lifespan)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "backend": settings.backend,
        "enable_batching": settings.enable_batching,
        "enable_length_bucketing": settings.enable_length_bucketing,
        "max_batch_size": settings.max_batch_size,
        "max_wait_ms": settings.max_wait_ms,
        "intra_op_threads": settings.intra_op_threads,
        "queue_depth": batcher.queue.qsize() if batcher else 0,
    }


@app.get("/metrics")
async def metrics():
    assert batcher is not None
    return {
        "backend": settings.backend,
        "enable_batching": settings.enable_batching,
        "enable_length_bucketing": settings.enable_length_bucketing,
        "max_batch_size": settings.max_batch_size,
        "max_wait_ms": settings.max_wait_ms,
        "intra_op_threads": settings.intra_op_threads,
        **batcher.stats(),
    }


@app.post("/v1/classify", response_model=ClassifyResponse)
async def classify(req: ClassifyRequest):
    assert batcher is not None
    t0 = time.perf_counter()
    try:
        result = await batcher.submit(req.text)
    except QueueFullError:
        raise HTTPException(status_code=503, detail="Service overloaded, please retry.")

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    return ClassifyResponse(
        intent=result["intent"],
        confidence=result["confidence"],
        batch_size=result["batch_size"],
        latency_ms=latency_ms,
        backend=settings.backend,
    )
