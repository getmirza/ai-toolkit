"""Background loops stop at shutdown, finish started jobs, and log the ones cut."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import fakeredis
import pytest

from apps.transcribe import job_queue, queue_worker, reconciler
from apps.transcribe.job_queue import TranscribeJob
from apps.transcribe.queue_worker import TranscribeQueueWorker
from utils import lifecycle
from utils.free_fallback import queue, worker
from utils.free_fallback.policy import Capability
from utils.lifecycle import request_shutdown

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _reset(caplog: pytest.LogCaptureFixture):
    for name in ("apps.transcribe.queue_worker", "utils.free_fallback.worker"):
        logging.getLogger(name).disabled = False
    caplog.set_level(logging.INFO)
    yield
    lifecycle.reset_shutdown()


def _redis() -> fakeredis.FakeAsyncRedis:
    return fakeredis.FakeAsyncRedis(decode_responses=True)


class TestReconciler:
    async def test_runs_until_shutdown(self) -> None:
        waits = iter([False, False, True])
        calls: list[float] = []

        async def fake_wait(seconds: float) -> bool:
            calls.append(seconds)
            return next(waits)

        reconcile = AsyncMock(side_effect=[RuntimeError("soniox down"), {"pending": 1}])
        with (
            patch.object(reconciler.Settings, "transcribe_reconcile_enabled", True),
            patch.object(
                reconciler.Settings, "transcribe_reconcile_interval_seconds", 60
            ),
            patch.object(reconciler, "wait_for_shutdown", fake_wait),
            patch.object(reconciler, "reconcile_once", reconcile),
        ):
            await reconciler.run_transcribe_reconciler()

        assert calls == [60, 60, 60]
        assert reconcile.await_count == 2  # a failed pass does not stop the loop


class TestTranscribeQueueWorker:
    async def test_stops_polling_and_drains_started_jobs(self) -> None:
        finished: list[str] = []

        async def runner(uid: str) -> None:
            await asyncio.sleep(0.05)
            finished.append(uid)

        pool = TranscribeQueueWorker(
            runner=runner, slots=2, per_scope=2, poll_interval=0, error_backoff=0
        )
        polls = 0

        async def poll_once(_redis: object) -> bool:
            nonlocal polls
            polls += 1
            if polls == 1:
                pool._spawn(pool._execute(TranscribeJob(task_uid="t1", scope="user:a")))
                return True
            if polls == 2:
                raise ConnectionError
            request_shutdown()
            return False

        with patch.object(pool, "poll_once", poll_once):
            await asyncio.wait_for(pool.run(_redis()), 5)

        assert polls == 3
        assert finished == ["t1"]

    async def test_cancelled_job_is_logged_as_interrupted(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        started = asyncio.Event()

        async def runner(_uid: str) -> None:
            started.set()
            await asyncio.sleep(30)

        pool = TranscribeQueueWorker(runner=runner, slots=1, per_scope=1)
        job = asyncio.create_task(
            pool._execute(TranscribeJob(task_uid="t9", scope="user:a"))
        )
        await started.wait()
        job.cancel()
        with pytest.raises(asyncio.CancelledError):
            await job
        assert "transcribe_queue.job_interrupted task=t9 scope=user:a" in caplog.text


class TestFreeFallbackWorker:
    async def test_stops_polling_and_drains_started_jobs(self) -> None:
        pool = worker.FreeFallbackWorker(slots=1, poll_interval=0, error_backoff=0)
        done: list[str] = []

        async def job() -> None:
            await asyncio.sleep(0.05)
            done.append("j1")

        async def poll_once(_redis: object) -> bool:
            if not done and not pool._running:
                pool._spawn(job())
                return True
            request_shutdown()
            return False

        with patch.object(pool, "poll_once", poll_once):
            await asyncio.wait_for(pool.run(_redis()), 5)
        assert done == ["j1"]

    async def test_cancelled_job_is_logged_as_interrupted(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        started = asyncio.Event()

        async def handler(_uid: str) -> None:
            started.set()
            await asyncio.sleep(30)

        pool = worker.FreeFallbackWorker(slots=1)
        job = queue.FreeFallbackJob(
            capability=Capability.ocr, task_uid="f1", scope="workspace:w1"
        )
        with patch.object(worker, "resolve_handler", return_value=handler):
            task = asyncio.create_task(pool._dispatch(job))
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert "free_fallback.job_interrupted capability=ocr task=f1" in caplog.text


T0 = datetime(2026, 10, 22, 9, 0, tzinfo=UTC)


async def _until(predicate: Callable[[], bool], within: float = 5) -> None:
    deadline = asyncio.get_running_loop().time() + within
    while not predicate():
        assert asyncio.get_running_loop().time() < deadline, "timed out"
        await asyncio.sleep(0.01)


def _free_job(uid: str, scope: str) -> queue.FreeFallbackJob:
    return queue.FreeFallbackJob(capability=Capability.ocr, task_uid=uid, scope=scope)


async def _free_queue(redis: fakeredis.FakeAsyncRedis) -> list[str]:
    raws = await redis.lrange(queue.QUEUE_KEY, 0, -1)
    return [queue.parse_job(raw).task_uid for raw in raws]


class TestNoNewJobAfterShutdown:
    """
    Review finding: with every slot busy the loop waited in the semaphore; a
    job ending during the stop wait let it claim the next queued job, which
    shutdown then cut and acked, so it was lost instead of staying queued.
    """

    async def test_free_fallback_leaves_the_next_job_queued(self) -> None:
        redis = _redis()
        await queue.admit(redis, _free_job("A", "workspace:a"))
        await queue.admit(redis, _free_job("B", "workspace:b"))
        started: list[str] = []
        finish = asyncio.Event()

        async def handler(uid: str) -> None:
            started.append(uid)
            await finish.wait()

        pool = worker.FreeFallbackWorker(slots=1, poll_interval=0.01)
        with patch.object(worker, "resolve_handler", return_value=handler):
            run = asyncio.create_task(pool.run(redis))
            await _until(lambda: started == ["A"])
            request_shutdown()
            finish.set()  # A ends while shutdown waits for the workers
            await asyncio.wait_for(run, 5)

        assert started == ["A"]
        assert await _free_queue(redis) == ["B"]
        assert await redis.llen(queue.INFLIGHT_KEY) == 0

    async def test_transcribe_queue_leaves_the_next_job_queued(self) -> None:
        redis = _redis()
        for uid, scope, seconds in (("A", "user:a", 0), ("B", "user:b", 1)):
            job = TranscribeJob(
                task_uid=uid, scope=scope, enqueued_at=T0 + timedelta(seconds=seconds)
            )
            await job_queue.enqueue(redis, job)
        started: list[str] = []
        finish = asyncio.Event()

        async def runner(uid: str) -> None:
            started.append(uid)
            await finish.wait()

        pool = TranscribeQueueWorker(
            runner=runner, slots=1, per_scope=1, poll_interval=0.01
        )
        run = asyncio.create_task(pool.run(redis))
        await _until(lambda: started == ["A"])
        request_shutdown()
        finish.set()
        await asyncio.wait_for(run, 5)

        assert started == ["A"]
        assert await job_queue.position(redis, "B") == 1
        assert await redis.hlen(job_queue.INFLIGHT_KEY) == 0

    async def test_shutdown_with_every_slot_busy_still_reaches_drain(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Blocked in the slot wait, the loop was cancelled there and never
        # drained: the running job kept going after the datasources closed.
        redis = _redis()
        await queue.admit(redis, _free_job("A", "workspace:a"))
        started: list[str] = []

        async def handler(uid: str) -> None:
            started.append(uid)
            await asyncio.sleep(30)

        pool = worker.FreeFallbackWorker(slots=1, poll_interval=0.01)
        with patch.object(worker, "resolve_handler", return_value=handler):
            run = asyncio.create_task(pool.run(redis))
            await _until(lambda: started == ["A"])
            request_shutdown()
            await asyncio.sleep(0.5)  # the loop leaves the slot wait for drain()
            run.cancel()  # what stop_background_work does after the stop wait
            try:
                with pytest.raises(asyncio.CancelledError):
                    await run
                assert not pool._running  # the job was cut with the loop
            finally:
                for task in list(pool._running):
                    task.cancel()

        assert "free_fallback.job_interrupted capability=ocr task=A" in caplog.text
        # A cut job is not done: it stays in flight and the next process runs it.
        assert await redis.llen(queue.INFLIGHT_KEY) == 1
        assert await queue.recover_inflight(redis) == 1
        assert await _free_queue(redis) == ["A"]
        assert await redis.get(queue.SLOT_KEY_PREFIX + "workspace:a") is not None


class TestStopSignalDrain:
    """From SIGTERM on, queued jobs stay in Redis while requests drain."""

    async def test_free_fallback_claims_nothing(self) -> None:
        redis = _redis()
        await queue.admit(redis, _free_job("A", "workspace:a"))
        pool = worker.FreeFallbackWorker(slots=1)
        lifecycle.request_drain()

        assert await pool.poll_once(redis) is False
        assert await _free_queue(redis) == ["A"]
        assert not pool._slots.locked()

    async def test_transcribe_claims_only_jobs_a_draining_request_waits_for(
        self,
    ) -> None:
        redis = _redis()
        started: list[str] = []

        async def runner(uid: str) -> None:
            started.append(uid)

        pool = TranscribeQueueWorker(runner=runner, slots=2, per_scope=2)
        # Ranked first, but no request of this process waits for it.
        await job_queue.enqueue(
            redis,
            TranscribeJob(task_uid="bg", scope="user:a", enqueued_at=T0),
        )
        blocking = TranscribeJob(
            task_uid="sync",
            scope="user:b",
            blocking=True,
            enqueued_at=T0 + timedelta(hours=1),
        )
        with patch.object(queue_worker, "get_redis", return_value=redis):
            await pool.submit(blocking)
        request = asyncio.create_task(pool.wait_submitted("sync"))
        lifecycle.request_drain()

        assert await pool.poll_once(redis) is True
        assert await pool.poll_once(redis) is False
        await pool.drain()
        await asyncio.wait_for(request, 2)  # the draining request got its submit

        assert started == ["sync"]
        assert await job_queue.position(redis, "bg") == 1
        assert not pool._slots.locked()

    async def test_transcribe_without_waiting_requests_claims_nothing(self) -> None:
        redis = _redis()
        await job_queue.enqueue(redis, TranscribeJob(task_uid="bg", scope="user:a"))
        pool = TranscribeQueueWorker(runner=AsyncMock(), slots=1, per_scope=1)
        lifecycle.request_drain()

        assert await pool.poll_once(redis) is False
        assert await job_queue.position(redis, "bg") == 1
        assert not pool._slots.locked()
