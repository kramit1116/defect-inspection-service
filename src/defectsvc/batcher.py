"""Dynamic batching: gather requests for a few ms, run one model call, answer each caller.

One `Batcher` per loaded model. The queue is bounded: when it is full `submit` raises `QueueFull` at
once, which the API turns into 503 with Retry-After, so memory stays bounded and callers slow down.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable, Sequence
from typing import Generic, TypeVar

In = TypeVar("In")
Out = TypeVar("Out")


class QueueFull(Exception):
    pass


class Stopped(Exception):
    """The batcher no longer accepts work (it is draining or stopped)."""


class Batcher(Generic[In, Out]):
    def __init__(
        self,
        run: Callable[[Sequence[In]], Sequence[Out]],
        *,
        max_batch: int = 8,
        max_wait_ms: float = 5.0,
        max_queue: int = 64,
        on_batch: Callable[[int, int], None] | None = None,
    ) -> None:
        """`run` is blocking (it is called in a thread) and returns one result per input, in order.
        `on_batch(size, queue_depth_after)` is called after each batch for metrics."""
        self._run = run
        self._max_batch = max_batch
        self._max_wait = max_wait_ms / 1000
        self._q: asyncio.Queue[tuple[In, asyncio.Future[Out]]] = asyncio.Queue(max_queue)
        self._on_batch = on_batch
        self._task: asyncio.Task[None] | None = None
        self._closing = False
        self._running: list[asyncio.Future[Out]] = []  # futures of the batch being computed
        self._idle = asyncio.Event()
        self._idle.set()

    @property
    def depth(self) -> int:
        return self._q.qsize()

    async def start(self) -> None:
        self._task = asyncio.create_task(self._worker())

    async def stop(self, drain_timeout: float = 30.0) -> None:
        """Stop taking new items, let queued and running work finish (up to `drain_timeout`
        seconds), then stop the worker. Whatever is still unanswered then is failed, so nobody
        waits forever."""
        self._closing = True
        if self._task and not self._idle.is_set():
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._idle.wait(), drain_timeout)
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        for fut in self._running:
            if not fut.done():
                fut.set_exception(Stopped("batcher stopped"))
        while not self._q.empty():
            _, fut = self._q.get_nowait()
            if not fut.done():
                fut.set_exception(Stopped("batcher stopped"))

    async def submit(self, item: In) -> Out:
        if self._closing:
            raise Stopped("batcher stopped")
        fut: asyncio.Future[Out] = asyncio.get_running_loop().create_future()
        try:
            self._q.put_nowait((item, fut))
        except asyncio.QueueFull as e:
            raise QueueFull from e
        return await fut

    async def _worker(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            batch = [await self._q.get()]
            self._idle.clear()
            deadline = loop.time() + self._max_wait
            while len(batch) < self._max_batch:
                left = deadline - loop.time()
                if left <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(self._q.get(), left))
                except TimeoutError:
                    break
            live = [
                (x, f) for x, f in batch if not f.cancelled()
            ]  # a caller that gave up costs nothing
            if not live:
                self._mark_idle()
                continue
            self._running = [f for _, f in live]
            try:
                results = await asyncio.to_thread(self._run, [x for x, _ in live])
                if len(results) != len(live):
                    raise RuntimeError(
                        f"model returned {len(results)} results for {len(live)} inputs"
                    )
            except Exception as e:  # noqa: BLE001  one failed batch fails its own callers only
                for _, f in live:
                    if not f.done():
                        f.set_exception(e)
            else:
                for (_, f), r in zip(live, results, strict=True):
                    if not f.done():
                        f.set_result(r)
            self._running = []
            if self._on_batch:
                self._on_batch(len(live), self._q.qsize())
            self._mark_idle()

    def _mark_idle(self) -> None:
        if self._q.empty():
            self._idle.set()
