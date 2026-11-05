"""Unit tests for the batch lane of the transcription queue."""

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import patch

import fakeredis
import pytest

from apps.transcribe import eta, job_queue, lane, queue_worker
from apps.transcribe.job_queue import TranscribeJob
from apps.transcribe.queue_worker import TranscribeQueueWorker
from server.config import Settings

NOW = datetime(2026, 11, 3, 12, 0, tzinfo=UTC)
DAY = 24 * 3600


def _redis() -> fakeredis.FakeAsyncRedis:
    return fakeredis.FakeAsyncRedis(decode_responses=True)


def _job(
    uid: str, lane_name: str = "fast", *, scope: str = "user:a", age_s: float = 0
) -> TranscribeJob:
    return TranscribeJob(
        task_uid=uid,
        scope=scope,
        lane=lane_name,
        enqueued_at=datetime.now(UTC) - timedelta(seconds=age_s),
        trace_id=None,
    )


async def _drain(redis: fakeredis.FakeAsyncRedis) -> list[str]:
    order = []
    while job := await job_queue.claim(redis, lambda _job: True):
        order.append(job.task_uid)
    return order


class _Gate:
    def __init__(self) -> None:
        self.started: list[str] = []
        self.release = asyncio.Event()

    async def __call__(self, uid: str) -> None:
        self.started.append(uid)
        await self.release.wait()


async def _settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


@pytest.mark.unit
class TestLaneOrdering:
    async def test_fast_jobs_run_before_older_batch_jobs(self) -> None:
        redis = _redis()
        await job_queue.enqueue(redis, _job("batch-old", "batch", age_s=3600))
        await job_queue.enqueue(redis, _job("fast-new"))

        assert await _drain(redis) == ["fast-new", "batch-old"]

    async def test_batch_waits_while_a_fast_job_is_queued_but_not_eligible(
        self,
    ) -> None:
        """A fast job blocked by its scope limit still keeps the batch lane back."""
        redis = _redis()
        await job_queue.enqueue(redis, _job("fast-a", scope="user:a"))
        await job_queue.enqueue(redis, _job("batch-b", "batch", scope="user:b"))

        assert await job_queue.claim(redis, lambda j: j.scope != "user:a") is None
        assert await job_queue.depths(redis) == {"fast": 1, "batch": 1}

    async def test_batch_runs_once_the_fast_lane_is_empty(self) -> None:
        redis = _redis()
        await job_queue.enqueue(redis, _job("batch", "batch"))

        job = await job_queue.claim(redis, lambda _job: True)

        assert job is not None
        assert (job.task_uid, job.lane) == ("batch", "batch")

    async def test_allow_batch_false_keeps_batch_queued(self) -> None:
        redis = _redis()
        await job_queue.enqueue(redis, _job("batch", "batch"))

        assert await job_queue.claim(redis, lambda _j: True, allow_batch=False) is None
        assert await job_queue.depth(redis, "batch") == 1

    async def test_position_and_depth_are_per_lane(self) -> None:
        redis = _redis()
        assert await job_queue.enqueue(redis, _job("f1")) == 1
        assert await job_queue.enqueue(redis, _job("b1", "batch")) == 1
        assert await job_queue.enqueue(redis, _job("b2", "batch")) == 2

        assert await job_queue.position(redis, "b2") == 2
        assert await job_queue.depth(redis) == 1  # the fast lane, as before
        assert await job_queue.depth(redis, "batch") == 2

    async def test_depth_gauge_follows_the_lanes(self) -> None:
        redis = _redis()
        await job_queue.enqueue(redis, _job("f1"))
        await job_queue.enqueue(redis, _job("b1", "batch"))
        await job_queue.enqueue(redis, _job("b2", "batch"))

        assert job_queue.QUEUE_DEPTH.value(lane="fast") == 1
        assert job_queue.QUEUE_DEPTH.value(lane="batch") == 2


@pytest.mark.unit
class TestStarvationGuard:
    async def test_overdue_batch_job_competes_as_fast(self) -> None:
        redis = _redis()
        await job_queue.enqueue(redis, _job("fast-now"))
        await job_queue.enqueue(redis, _job("batch-overdue", "batch", age_s=DAY + 60))
        await job_queue.enqueue(redis, _job("batch-fresh", "batch", age_s=600))

        order = await _drain(redis)

        # Promoted with its old score, so it goes before the newer fast job;
        # the fresh batch job still waits for the fast lane to empty.
        assert order == ["batch-overdue", "fast-now", "batch-fresh"]

    async def test_promoted_job_is_fast_and_survives_a_restart(self) -> None:
        redis = _redis()
        await job_queue.enqueue(redis, _job("old", "batch", age_s=DAY + 60))
        claimed = await job_queue.claim(redis, lambda _job: True)
        assert claimed is not None
        assert claimed.lane == "fast"

        await job_queue.recover_inflight(redis)

        assert await job_queue.depth(redis, "fast") == 1
        assert await job_queue.depth(redis, "batch") == 0

    async def test_max_wait_is_configurable(self) -> None:
        redis = _redis()
        await job_queue.enqueue(redis, _job("fast-now"))
        await job_queue.enqueue(redis, _job("batch", "batch", age_s=7200))
        with patch.object(Settings, "transcribe_batch_max_wait_seconds", 3600):
            assert await job_queue.promote_overdue(redis) == 1


@pytest.mark.unit
class TestRecovery:
    async def test_inflight_batch_job_returns_to_the_batch_lane(self) -> None:
        redis = _redis()
        await job_queue.enqueue(redis, _job("batch", "batch"))
        claimed = await job_queue.claim(redis, lambda _job: True)
        assert claimed is not None

        assert await job_queue.recover_inflight(redis) == 1

        assert await job_queue.depth(redis, "batch") == 1
        assert await job_queue.depth(redis, "fast") == 0

    async def test_ack_forgets_a_batch_job(self) -> None:
        redis = _redis()
        await job_queue.enqueue(redis, _job("batch", "batch"))
        await job_queue.claim(redis, lambda _job: True)
        await job_queue.ack(redis, "batch")

        assert await job_queue.recover_inflight(redis) == 0
        assert await redis.hlen(job_queue.JOBS_KEY) == 0

    def test_old_job_without_lane_is_fast(self) -> None:
        raw = '{"task_uid": "x", "scope": "user:a"}'

        job = job_queue.parse_job(raw)

        assert job is not None
        assert job.lane == "fast"


@pytest.mark.unit
class TestWorkerBatchSlots:
    async def test_batch_is_capped_so_a_fast_job_finds_a_slot(self) -> None:
        redis, gate = _redis(), _Gate()
        worker = TranscribeQueueWorker(runner=gate, slots=3, per_scope=5, batch_slots=1)
        for index in range(3):
            await job_queue.enqueue(
                redis, _job(f"b{index}", "batch", scope=f"user:{index}")
            )

        assert await worker.poll_once(redis) is True
        assert await worker.poll_once(redis) is False  # batch cap reached
        await job_queue.enqueue(redis, _job("fast", scope="user:z"))
        assert await worker.poll_once(redis) is True
        await _settle()

        assert gate.started == ["b0", "fast"]

    async def test_finished_batch_job_frees_the_batch_slot(self) -> None:
        redis, gate = _redis(), _Gate()
        worker = TranscribeQueueWorker(runner=gate, slots=3, per_scope=5, batch_slots=1)
        await job_queue.enqueue(redis, _job("b0", "batch", scope="user:0"))
        await job_queue.enqueue(redis, _job("b1", "batch", scope="user:1"))
        await worker.poll_once(redis)
        gate.release.set()
        await _settle()

        assert await worker.poll_once(redis) is True

    async def test_job_started_log_has_lane_wait_and_depths(self) -> None:
        redis, gate = _redis(), _Gate()
        worker = TranscribeQueueWorker(runner=gate, slots=2, per_scope=5)
        await job_queue.enqueue(redis, _job("b0", "batch", age_s=30))
        await job_queue.enqueue(redis, _job("b1", "batch", scope="user:b"))

        with patch.object(queue_worker.logger, "info") as info:
            await worker.poll_once(redis)

        template, *args = next(
            call.args for call in info.call_args_list if "job_started" in call.args[0]
        )
        line = template % tuple(args)
        assert "task=b0" in line
        assert "lane=batch" in line
        assert "queued_batch=1" in line
        assert "queued_fast=0" in line
        assert "waited_s=30" in line or "waited_s=31" in line


@pytest.mark.unit
class TestTaskIntegration:
    def test_make_job_carries_the_lane_and_batch_is_never_blocking(self) -> None:
        task = SimpleNamespace(
            uid="t1", user_id="u", workspace_id=None, audio_duration=0, lane="batch"
        )

        job = queue_worker.make_job(task, blocking=True)

        assert job.lane == "batch"
        assert job.blocking is False

    def test_task_without_lane_is_fast(self) -> None:
        task = SimpleNamespace(
            uid="t1", user_id="u", workspace_id=None, audio_duration=0
        )

        job = queue_worker.make_job(task, blocking=True)

        assert (job.lane, job.blocking) == ("fast", True)

    async def test_batch_task_gets_no_time_promise(self) -> None:
        task = SimpleNamespace(
            lane="batch",
            audio_duration=600.0,
            file_url="https://x/a.mp3",
            estimated_seconds=5,
        )

        await eta.attach(task)

        assert task.estimated_seconds is None
        assert task.estimated_completion_at is None
        assert task.estimate_basis == "batch_lane"

    def test_batch_note_is_honest_about_start_time(self) -> None:
        with (
            patch.object(Settings, "transcribe_queue_enabled", True),
            patch.object(Settings, "transcribe_batch_max_wait_seconds", DAY),
        ):
            note = lane.start_note("batch")

        assert note is not None
        assert "no fixed start time" in note
        assert "24 hours" in note
        assert lane.start_note("fast") is None

    def test_batch_note_when_queue_is_off(self) -> None:
        with patch.object(Settings, "transcribe_queue_enabled", False):
            note = lane.start_note("batch")

        assert note is not None
        assert "not active" in note

    def test_parse_accepts_case_and_rejects_unknown(self) -> None:
        assert lane.parse(" Batch ") == "batch"
        assert lane.parse(None) == "fast"
        assert lane.parse("slow") is None
