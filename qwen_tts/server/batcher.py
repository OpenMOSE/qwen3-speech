import asyncio
import time
from dataclasses import dataclass, field
from queue import Empty, Queue
from typing import Optional

from ..core.models import PrefixKVCache


@dataclass
class TTSRequest:
    text: str
    voice_id: str
    prefix_cache: PrefixKVCache
    language: Optional[str]
    future: asyncio.Future
    loop: asyncio.AbstractEventLoop
    enqueue_time: float = field(default_factory=time.monotonic)


@dataclass
class TTSBatch:
    requests: list[TTSRequest]


class DynamicBatcher:
    """Collects requests into batches with size and time limits."""

    def __init__(self, max_batch_size: int = 8, max_wait_ms: int = 50):
        self._max_batch_size = max_batch_size
        self._max_wait_s = max_wait_ms / 1000.0
        self._queue: Queue[TTSRequest] = Queue()
        self._shutdown = False

    def enqueue(self, request: TTSRequest) -> None:
        self._queue.put(request)

    def collect_batch(self) -> Optional[TTSBatch]:
        """Block until at least one request arrives, then drain up to max_batch_size within deadline."""
        # Wait for first request
        while not self._shutdown:
            try:
                first = self._queue.get(timeout=1.0)
                break
            except Empty:
                continue
        else:
            return None

        requests = [first]
        deadline = time.monotonic() + self._max_wait_s

        while len(requests) < self._max_batch_size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                req = self._queue.get(timeout=remaining)
                requests.append(req)
            except Empty:
                break

        return TTSBatch(requests=requests)

    def shutdown(self) -> None:
        self._shutdown = True

    @property
    def pending_count(self) -> int:
        return self._queue.qsize()
