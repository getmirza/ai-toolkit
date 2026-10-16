"""Unit tests for the transcription priority queue."""

from datetime import UTC, datetime, timedelta

import fakeredis
import pytest

from apps.transcribe import job_queue
from apps.transcribe.job_queue import TranscribeJob

NOW = datetime(2026, 10, 16, 12, 0, tzinfo=UTC)


def _redis() -> fakeredis.FakeAsyncRedis:
    return fakeredis.FakeAsyncRedis(decode_responses=True)


def _job(
    uid: str,
    *,
    scope: str = "user:a",
    blocking: bool = False,
    duration_s: float = 60,
    age_s: float = 0,
) -> TranscribeJob:
    return TranscribeJob(
        task_uid=uid,
        scope=scope,
        blocking=blocking,
        duration_s=duration_s,
        enqueued_at=NOW - timedelta(seconds=age_s),
        trace_id=None,
    )


async def _drain(redis: fakeredis.FakeAsyncRedis) -> list[str]:
    order = []
    while job := await job_queue.claim(redis, lambda _job: True):
        order.append(job.task_uid)
    return order


@pytest.mark.unit
class TestPriorityScore:
    def test_blocking_beats_background_at_same_time(self) -> None:
        assert job_queue.priority_score(
            _job("a", blocking=True)
        ) < job_queue.priority_score(_job("b"))

    def test_short_audio_beats_long_audio(self) -> None:
        assert job_queue.priority_score(
            _job("a", duration_s=30)
        ) < job_queue.priority_score(_job("b", duration_s=3000))

    def test_waiting_long_enough_outranks_newer_short_job(self) -> None:
        """Aging: long audio is delayed, never starved."""
        old_long = _job("old", duration_s=3600, age_s=600)
        new_short = _job("new", duration_s=10)
        assert job_queue.priority_score(old_long) < job_queue.priority_score(new_short)

    def test_unknown_duration_is_treated_as_default(self) -> None:
        assert job_queue.priority_score(
            _job("a", duration_s=0)
        ) == job_queue.priority_score(
            _job("b", duration_s=job_queue.UNKNOWN_DURATION_S)
        )

    def test_duration_penalty_is_capped(self) -> None:
        assert job_queue.priority_score(
            _job("a", duration_s=36_000)
        ) == job_queue.priority_score(_job("b", duration_s=3600))


@pytest.mark.unit
class TestQueueOperations:
    async def test_claims_in_priority_order(self) -> None:
        redis = _redis()
        await job_queue.enqueue(redis, _job("long", duration_s=3000))
        await job_queue.enqueue(redis, _job("short", duration_s=20))
        await job_queue.enqueue(redis, _job("interactive", blocking=True))

        assert await _drain(redis) == ["interactive", "short", "long"]

    async def test_enqueue_twice_keeps_one_entry(self) -> None:
        redis = _redis()
        await job_queue.enqueue(redis, _job("a"))
        await job_queue.enqueue(redis, _job("a"))

        assert await job_queue.depth(redis) == 1

    async def test_enqueue_returns_position(self) -> None:
        redis = _redis()
        assert await job_queue.enqueue(redis, _job("a", age_s=10)) == 1
        assert await job_queue.enqueue(redis, _job("b")) == 2
        assert await job_queue.position(redis, "b") == 2

    async def test_claim_skips_ineligible_scope(self) -> None:
        redis = _redis()
        await job_queue.enqueue(redis, _job("a1", scope="user:a", age_s=20))
        await job_queue.enqueue(redis, _job("b1", scope="user:b"))

        job = await job_queue.claim(redis, lambda j: j.scope != "user:a")

        assert job is not None
        assert job.task_uid == "b1"
        assert await job_queue.position(redis, "a1") == 1

    async def test_claim_returns_none_when_nothing_is_eligible(self) -> None:
        redis = _redis()
        await job_queue.enqueue(redis, _job("a"))

        assert await job_queue.claim(redis, lambda _job: False) is None
        assert await job_queue.depth(redis) == 1

    async def test_claim_is_exclusive(self) -> None:
        redis = _redis()
        await job_queue.enqueue(redis, _job("a"))

        assert await job_queue.claim(redis, lambda _job: True) is not None
        assert await job_queue.claim(redis, lambda _job: True) is None

    async def test_unclaimed_inflight_job_is_recovered_with_its_rank(self) -> None:
        redis = _redis()
        await job_queue.enqueue(redis, _job("first", age_s=60))
        await job_queue.enqueue(redis, _job("second"))
        claimed = await job_queue.claim(redis, lambda _job: True)
        assert claimed is not None
        assert claimed.task_uid == "first"

        assert await job_queue.recover_inflight(redis) == 1

        assert await _drain(redis) == ["first", "second"]

    async def test_ack_forgets_the_job(self) -> None:
        redis = _redis()
        await job_queue.enqueue(redis, _job("a"))
        await job_queue.claim(redis, lambda _job: True)

        await job_queue.ack(redis, "a")

        assert await job_queue.recover_inflight(redis) == 0
        assert await redis.hlen(job_queue.JOBS_KEY) == 0

    async def test_malformed_job_is_dropped(self) -> None:
        redis = _redis()
        await redis.zadd(job_queue.QUEUE_KEY, {"bad": 1})
        await redis.hset(job_queue.JOBS_KEY, "bad", "{not json")
        await job_queue.enqueue(redis, _job("good"))

        assert await _drain(redis) == ["good"]
        assert await job_queue.depth(redis) == 0

    async def test_depth_without_redis_is_zero(self) -> None:
        assert await job_queue.depth(None) == 0
