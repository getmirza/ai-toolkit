"""Background loops stop at shutdown, finish started jobs, and log the ones cut."""

from __future__ import annotations

import asyncio
import logging
from unittest.mock import AsyncMock, patch

import fakeredis
import pytest

from apps.transcribe import reconciler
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
