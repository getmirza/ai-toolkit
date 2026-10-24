"""Unit tests for the transcription queue worker and task routing."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import fakeredis
import pytest
from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.transcribe import job_queue, queue_worker
from apps.transcribe.job_queue import TranscribeJob
from apps.transcribe.models import TranscribeTask
from apps.transcribe.queue_worker import TranscribeQueueWorker
from server.config import Settings


def _redis() -> fakeredis.FakeAsyncRedis:
    return fakeredis.FakeAsyncRedis(decode_responses=True)


def _job(uid: str, scope: str = "user:a", *, blocking: bool = False) -> TranscribeJob:
    return TranscribeJob(task_uid=uid, scope=scope, blocking=blocking, trace_id=None)


class _Gate:
    """Runner that records concurrency and finishes only when released."""

    def __init__(self) -> None:
        self.started: list[str] = []
        self.active = 0
        self.max_active = 0
        self.release = asyncio.Event()

    async def __call__(self, uid: str) -> None:
        self.started.append(uid)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        await self.release.wait()
        self.active -= 1


async def _settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


@pytest.mark.unit
class TestWorkerLimits:
    async def test_global_slots_cap_concurrent_jobs(self) -> None:
        redis, gate = _redis(), _Gate()
        worker = TranscribeQueueWorker(runner=gate, slots=2, per_scope=5)
        for index in range(4):
            await job_queue.enqueue(redis, _job(f"t{index}", scope=f"user:{index}"))

        assert [await worker.poll_once(redis) for _ in range(2)] == [True, True]
        third = asyncio.ensure_future(worker.poll_once(redis))
        await _settle()

        assert not third.done()  # waits for a free slot
        assert gate.max_active == 2
        assert await job_queue.depth(redis) == 2
        third.cancel()

    async def test_per_scope_cap_lets_other_users_run(self) -> None:
        redis, gate = _redis(), _Gate()
        worker = TranscribeQueueWorker(runner=gate, slots=4, per_scope=1)
        await job_queue.enqueue(redis, _job("a1", scope="user:a"))
        await job_queue.enqueue(redis, _job("a2", scope="user:a"))
        await job_queue.enqueue(redis, _job("b1", scope="user:b"))

        for _ in range(3):
            await worker.poll_once(redis)
        await _settle()

        assert sorted(gate.started) == ["a1", "b1"]
        assert await job_queue.position(redis, "a2") == 1

    async def test_finished_job_frees_slot_and_is_acked(self) -> None:
        redis, gate = _redis(), _Gate()
        worker = TranscribeQueueWorker(runner=gate, slots=1, per_scope=1)
        await job_queue.enqueue(redis, _job("a1"))
        await job_queue.enqueue(redis, _job("a2"))
        await worker.poll_once(redis)
        second = asyncio.ensure_future(worker.poll_once(redis))
        await _settle()
        assert not second.done()
        assert gate.started == ["a1"]

        gate.release.set()
        assert await asyncio.wait_for(second, 1) is True
        await asyncio.gather(*worker._running)

        assert gate.started == ["a1", "a2"]
        assert await redis.hget(job_queue.JOBS_KEY, "a1") is None
        assert worker.avg_run_seconds is not None

    async def test_runner_failure_does_not_leak_slot(self) -> None:
        redis = _redis()
        runner = AsyncMock(side_effect=RuntimeError("boom"))
        worker = TranscribeQueueWorker(runner=runner, slots=1, per_scope=1)
        await job_queue.enqueue(redis, _job("a1"))
        await job_queue.enqueue(redis, _job("a2"))

        await worker.poll_once(redis)
        await asyncio.gather(*worker._running)

        assert await worker.poll_once(redis) is True

    async def test_restart_resumes_unfinished_jobs(self) -> None:
        redis, gate = _redis(), _Gate()
        await job_queue.enqueue(redis, _job("a1"))
        await job_queue.claim(redis, lambda _job: True)  # process died mid-run
        worker = TranscribeQueueWorker(runner=gate, slots=1, per_scope=1)

        await job_queue.recover_inflight(redis)
        await worker.poll_once(redis)
        await _settle()

        assert gate.started == ["a1"]

    def test_wait_estimate_uses_recent_run_time(self) -> None:
        worker = TranscribeQueueWorker(runner=AsyncMock(), slots=2, per_scope=1)
        assert worker.estimate_wait_seconds(5) is None
        worker.avg_run_seconds = 10.0
        assert worker.estimate_wait_seconds(1) == 0
        assert worker.estimate_wait_seconds(5) == 20


@pytest.mark.unit
class TestSubmit:
    async def test_falls_back_to_bounded_local_run_without_redis(self) -> None:
        runner = AsyncMock()
        worker = TranscribeQueueWorker(runner=runner, slots=1, per_scope=1)

        with patch("apps.transcribe.queue_worker.get_redis", return_value=None):
            position = await worker.submit(_job("a1"))
            await asyncio.gather(*worker._running)

        assert position is None
        runner.assert_awaited_once_with("a1")

    async def test_falls_back_when_enqueue_fails(self) -> None:
        runner = AsyncMock()
        worker = TranscribeQueueWorker(runner=runner, slots=1, per_scope=1)
        redis = MagicMock()

        with (
            patch("apps.transcribe.queue_worker.get_redis", return_value=redis),
            patch.object(job_queue, "enqueue", AsyncMock(side_effect=OSError)),
        ):
            position = await worker.submit(_job("a1"))
            await asyncio.gather(*worker._running)

        assert position is None
        runner.assert_awaited_once_with("a1")

    async def test_blocking_caller_waits_until_submitted(self) -> None:
        redis, gate = _redis(), _Gate()
        worker = TranscribeQueueWorker(runner=gate, slots=1, per_scope=1)

        with patch("apps.transcribe.queue_worker.get_redis", return_value=redis):
            await worker.submit(_job("a1", blocking=True))
        waiter = asyncio.ensure_future(worker.wait_submitted("a1"))
        await _settle()
        assert not waiter.done()

        await worker.poll_once(redis)
        gate.release.set()
        await asyncio.gather(*worker._running)
        await asyncio.wait_for(waiter, 1)

    async def test_wait_submitted_for_unknown_task_returns(self) -> None:
        worker = TranscribeQueueWorker(runner=AsyncMock(), slots=1, per_scope=1)
        await asyncio.wait_for(worker.wait_submitted("missing"), 1)


@pytest.mark.unit
class TestTaskRouting:
    async def test_queue_off_starts_immediately(self) -> None:
        task = MagicMock()
        task.start_now = AsyncMock()

        with patch.object(Settings, "transcribe_queue_enabled", False):
            await TranscribeTask.start_processing(task)

        task.start_now.assert_awaited_once()

    async def test_sync_requests_bypass_the_queue(self) -> None:
        task = MagicMock()
        task.start_now = AsyncMock()

        with patch.object(Settings, "transcribe_queue_enabled", True):
            await TranscribeTask.start_processing(task, sync=True)

        task.start_now.assert_awaited_once_with(sync=True)

    async def test_queue_on_persists_state_before_enqueue(self) -> None:
        calls: list[str] = []
        task = MagicMock()
        task.uid = "t1"
        task.user_id = "u1"
        task.workspace_id = None
        task.audio_duration = 30.0
        task.update_and_emit = AsyncMock(side_effect=lambda **_: calls.append("emit"))
        worker = MagicMock()
        worker.submit = AsyncMock(side_effect=lambda _job: calls.append("submit"))
        worker.wait_submitted = AsyncMock()

        with (
            patch.object(Settings, "transcribe_queue_enabled", True),
            patch.object(queue_worker, "get_worker", return_value=worker),
        ):
            await TranscribeTask.start_processing(task, blocking=True)

        assert calls == ["emit", "submit"]
        assert task.task_status == TaskStatusEnum.init
        assert task.processing_phase == "queued"
        assert task.update_and_emit.await_args.kwargs["processing_phase"] == "queued"
        job = worker.submit.await_args.args[0]
        assert (job.task_uid, job.scope, job.blocking, job.duration_s) == (
            "t1",
            "user:u1",
            True,
            30.0,
        )
        worker.wait_submitted.assert_awaited_once_with("t1")

    async def test_background_request_does_not_wait(self) -> None:
        task = MagicMock()
        task.uid = "t1"
        task.user_id = "u1"
        task.workspace_id = None
        task.audio_duration = 0.0
        task.update_and_emit = AsyncMock()
        worker = MagicMock()
        worker.submit = AsyncMock()
        worker.wait_submitted = AsyncMock()

        with (
            patch.object(Settings, "transcribe_queue_enabled", True),
            patch.object(queue_worker, "get_worker", return_value=worker),
        ):
            await TranscribeTask.start_processing(task)

        worker.wait_submitted.assert_not_awaited()


@pytest.mark.unit
class TestRunTask:
    async def test_skips_finished_or_missing_tasks(self) -> None:
        finished = MagicMock()
        finished.task_status = TaskStatusEnum.completed
        finished.start_now = AsyncMock()

        with patch.object(
            TranscribeTask, "find_one", AsyncMock(side_effect=[finished, None])
        ):
            await queue_worker._run_task("done")
            await queue_worker._run_task("missing")

        finished.start_now.assert_not_awaited()

    async def test_starts_a_queued_task(self) -> None:
        queued = MagicMock()
        queued.task_status = TaskStatusEnum.init
        queued.start_now = AsyncMock()

        with patch.object(TranscribeTask, "find_one", AsyncMock(return_value=queued)):
            await queue_worker._run_task("t1")

        queued.start_now.assert_awaited_once()
