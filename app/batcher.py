from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List

from app.engine import InferenceEngine


class QueueFullError(Exception):
    """Raised when the dynamic batching queue hits max_queue_size backpressure limit."""


@dataclass
class BatchItem:
    text: str
    future: asyncio.Future


class DynamicBatcher:
    """
    Asyncio-Queue dynamic batcher isolating CPU-bound inference in a single worker thread.

    Keeping max_workers=1 avoids thread oversubscription and context-switch thrashing
    against ONNX Runtime's internal intra_op_num_threads pool.
    """

    def __init__(
        self,
        engine: InferenceEngine,
        max_batch_size: int = 16,
        max_wait_ms: int = 10,
        max_queue_size: int = 512,
        enable_batching: bool = True,
        enable_length_bucketing: bool = True,
        length_bucket_threshold_chars: int = 200,
    ):
        self.engine = engine
        self.max_batch_size = max_batch_size
        self.max_wait_sec = max_wait_ms / 1000.0
        self.enable_batching = enable_batching
        self.enable_length_bucketing = enable_length_bucketing
        self.length_bucket_threshold_chars = length_bucket_threshold_chars

        self.queue: asyncio.Queue[BatchItem] = asyncio.Queue(maxsize=max_queue_size)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ort-worker")
        self._worker_task: asyncio.Task | None = None

        # Runtime observability counters
        self.total_requests: int = 0
        self.total_batches: int = 0
        self.batch_size_sum: int = 0
        self.max_observed_batch_size: int = 0
        self.rejected_requests: int = 0

    def start(self) -> None:
        if self.enable_batching and self._worker_task is None:
            self._worker_task = asyncio.create_task(self._batch_loop())

    async def stop(self) -> None:
        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None
        self.executor.shutdown(wait=False)

    def _record_batch(self, batch_len: int) -> None:
        self.total_batches += 1
        self.batch_size_sum += batch_len
        if batch_len > self.max_observed_batch_size:
            self.max_observed_batch_size = batch_len

    async def submit(self, text: str) -> Dict:
        loop = asyncio.get_running_loop()

        if not self.enable_batching:
            self.total_requests += 1
            results = await loop.run_in_executor(self.executor, self.engine.predict_batch, [text])
            self._record_batch(1)
            return results[0]

        future: asyncio.Future = loop.create_future()
        try:
            self.queue.put_nowait(BatchItem(text=text, future=future))
            self.total_requests += 1
        except asyncio.QueueFull as exc:
            self.rejected_requests += 1
            raise QueueFullError("Inference queue is saturated.") from exc

        return await future

    def _run_bucketed_batch(self, texts: List[str]) -> List[Dict]:
        """Split a mixed-length batch into short/medium vs long sub-batches to avoid padding waste."""
        if not self.enable_length_bucketing or len(texts) <= 1:
            return self.engine.predict_batch(texts)

        short_idx = [i for i, t in enumerate(texts) if len(t) <= self.length_bucket_threshold_chars]
        long_idx = [i for i, t in enumerate(texts) if len(t) > self.length_bucket_threshold_chars]

        # Already homogeneous: run directly as one batch
        if not short_idx or not long_idx:
            return self.engine.predict_batch(texts)

        merged: List[Dict | None] = [None] * len(texts)
        for indices in (short_idx, long_idx):
            sub_texts = [texts[i] for i in indices]
            sub_results = self.engine.predict_batch(sub_texts)
            for orig_i, res in zip(indices, sub_results):
                # Preserve logical outer batch_size or sub-batch size? Report sub-batch size used by engine
                merged[orig_i] = res
        return [r for r in merged if r is not None]

    async def _batch_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            first_item = await self.queue.get()
            batch: List[BatchItem] = [first_item]
            deadline = loop.time() + self.max_wait_sec

            while len(batch) < self.max_batch_size:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                try:
                    next_item = await asyncio.wait_for(self.queue.get(), timeout=remaining)
                    batch.append(next_item)
                except asyncio.TimeoutError:
                    break

            texts = [item.text for item in batch]
            self._record_batch(len(texts))
            try:
                results = await loop.run_in_executor(
                    self.executor, self._run_bucketed_batch, texts
                )
                for item, res in zip(batch, results):
                    if not item.future.done():
                        item.future.set_result(res)
            except Exception as exc:
                for item in batch:
                    if not item.future.done():
                        item.future.set_exception(exc)

    def stats(self) -> Dict:
        avg_bs = (
            round(self.batch_size_sum / self.total_batches, 2)
            if self.total_batches > 0
            else 0.0
        )
        return {
            "total_requests": self.total_requests,
            "total_batches": self.total_batches,
            "avg_batch_size": avg_bs,
            "max_observed_batch_size": self.max_observed_batch_size,
            "rejected_requests": self.rejected_requests,
            "queue_depth": self.queue.qsize(),
        }
