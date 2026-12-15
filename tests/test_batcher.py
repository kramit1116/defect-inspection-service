import asyncio
import threading
import time

import pytest

from defectsvc.batcher import Batcher, QueueFull, Stopped


def double(xs):
    return [x * 2 for x in xs]


def test_every_result_goes_back_to_its_own_caller_under_concurrency():
    sizes = []

    async def main():
        b = Batcher(double, max_batch=8, max_wait_ms=5, on_batch=lambda n, d: sizes.append(n))
        await b.start()
        out = await asyncio.gather(*(b.submit(i) for i in range(60)))
        await b.stop()
        return out

    assert asyncio.run(main()) == [i * 2 for i in range(60)]
    assert (
        max(sizes) <= 8 and max(sizes) > 1
    )  # requests really were batched, never beyond max_batch
    assert sum(sizes) == 60


def test_a_lone_request_waits_at_most_max_wait():
    async def main():
        b = Batcher(double, max_batch=8, max_wait_ms=20)
        await b.start()
        t = time.perf_counter()
        r = await b.submit(4)
        dt = time.perf_counter() - t
        await b.stop()
        return r, dt

    r, dt = asyncio.run(main())
    assert r == 8 and 0.015 < dt < 0.5


def test_full_queue_raises_queue_full_immediately():
    gate = threading.Event()

    def slow(xs):
        gate.wait(5)
        return list(xs)

    async def main():
        b = Batcher(slow, max_batch=1, max_wait_ms=1, max_queue=2)
        await b.start()
        tasks = []
        for i in range(3):  # one running, two queued
            tasks.append(asyncio.create_task(b.submit(i)))
            await asyncio.sleep(0.02)
        with pytest.raises(QueueFull):
            await b.submit(99)
        gate.set()
        done = await asyncio.gather(*tasks)
        await b.stop()
        return done

    assert asyncio.run(main()) == [0, 1, 2]


def test_a_failing_batch_fails_only_its_own_callers():
    def flaky(xs):
        if any(x < 0 for x in xs):
            raise RuntimeError("boom")
        return list(xs)

    async def main():
        b = Batcher(flaky, max_batch=1, max_wait_ms=1)
        await b.start()
        bad = asyncio.create_task(b.submit(-1))
        with pytest.raises(RuntimeError, match="boom"):
            await bad
        ok = await b.submit(5)  # the worker survived
        await b.stop()
        return ok

    assert asyncio.run(main()) == 5


def test_wrong_result_count_is_an_error_not_a_misdelivery():
    async def main():
        b = Batcher(lambda xs: [1], max_batch=4, max_wait_ms=20)
        await b.start()
        res = await asyncio.gather(b.submit(1), b.submit(2), return_exceptions=True)
        await b.stop()
        return res

    assert all(isinstance(r, RuntimeError) for r in asyncio.run(main()))


def test_stop_lets_the_running_batch_finish() -> None:
    async def go() -> None:
        def slow(xs: list[int]) -> list[int]:
            time.sleep(0.3)
            return [x * 2 for x in xs]

        b = Batcher(slow, max_batch=4, max_wait_ms=1)
        await b.start()
        task = asyncio.create_task(b.submit(21))
        await asyncio.sleep(0.1)  # the batch is running now
        await b.stop()
        assert await asyncio.wait_for(task, 2) == 42
        with pytest.raises(Stopped):
            await b.submit(1)

    asyncio.run(go())


def test_stop_fails_work_that_outlives_the_drain_timeout() -> None:
    async def go() -> None:
        def stuck(xs: list[int]) -> list[int]:
            time.sleep(0.6)
            return list(xs)

        b = Batcher(stuck, max_batch=1, max_wait_ms=1)
        await b.start()
        task = asyncio.create_task(b.submit(1))
        await asyncio.sleep(0.1)
        await b.stop(drain_timeout=0.1)
        with pytest.raises(Stopped):
            await asyncio.wait_for(task, 1)

    asyncio.run(go())
