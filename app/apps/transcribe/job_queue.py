"""
Redis priority queue for transcription task submission.

Source: 2026-10-16 audit. Tasks started through ``BackgroundTasks``, with no
shared limit, order or restart recovery. Mongo keeps the task; a job only
carries what scheduling needs. Members are task uids, so enqueueing twice is
harmless. ``claim`` moves a job to the in-flight hash and ``ack`` removes it,
so a crash between the two leaves the job recoverable.

Order is the lowest score first: ``enqueued_at`` plus a penalty for background
requests and for long audio. Waiting lowers a job's rank against newer ones
(aging), so long audio is delayed but never starved.
"""

import logging
from collections.abc import Callable
from datetime import UTC, datetime

from pydantic import BaseModel, Field
from redis.asyncio import Redis

from utils.tracing import get_trace_id

logger = logging.getLogger(__name__)

QUEUE_KEY = "queue:tasks:transcribe"
JOBS_KEY = "queue:tasks:transcribe:jobs"
INFLIGHT_KEY = "queue:tasks:transcribe:inflight"

BACKGROUND_PENALTY_MS = 30_000
DURATION_PENALTY_MS_PER_S = 50
MAX_PENALIZED_DURATION_S = 3600
UNKNOWN_DURATION_S = 60.0
CLAIM_WINDOW = 50

# KEYS: queue, inflight. ARGV: uid. Atomically take a job and remember its score.
_CLAIM_LUA = """
local score = redis.call('ZSCORE', KEYS[1], ARGV[1])
if not score then return false end
redis.call('ZREM', KEYS[1], ARGV[1])
redis.call('HSET', KEYS[2], ARGV[1], score)
return score
"""


class TranscribeJob(BaseModel):
    """One task waiting for a submission slot."""

    task_uid: str
    scope: str
    blocking: bool = False
    duration_s: float = 0.0
    enqueued_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    trace_id: str | None = Field(default_factory=get_trace_id)


def priority_score(job: TranscribeJob) -> float:
    """Return the queue score of ``job``; lower runs first."""
    duration = job.duration_s if job.duration_s > 0 else UNKNOWN_DURATION_S
    penalty = min(duration, MAX_PENALIZED_DURATION_S) * DURATION_PENALTY_MS_PER_S
    if not job.blocking:
        penalty += BACKGROUND_PENALTY_MS
    return job.enqueued_at.timestamp() * 1000 + penalty


def parse_job(raw: str | None) -> TranscribeJob | None:
    """Decode a stored job; None (and a log line) for missing or malformed data."""
    if raw is None:
        return None
    try:
        return TranscribeJob.model_validate_json(raw)
    except ValueError:
        logger.exception("transcribe_queue.malformed_job raw=%r", raw[:200])
        return None


async def enqueue(redis: Redis, job: TranscribeJob) -> int:
    """Add the job and return its 1-based position in the queue."""
    await redis.hset(JOBS_KEY, job.task_uid, job.model_dump_json())
    await redis.zadd(QUEUE_KEY, {job.task_uid: priority_score(job)}, nx=True)
    rank = await redis.zrank(QUEUE_KEY, job.task_uid)
    return (rank if rank is not None else 0) + 1


async def claim(
    redis: Redis, eligible: Callable[[TranscribeJob], bool]
) -> TranscribeJob | None:
    """Take the best-ranked job that ``eligible`` accepts; None when none can run."""
    for uid in await redis.zrange(QUEUE_KEY, 0, CLAIM_WINDOW - 1):
        job = parse_job(await redis.hget(JOBS_KEY, uid))
        if job is None:
            await redis.zrem(QUEUE_KEY, uid)
            await redis.hdel(JOBS_KEY, uid)
            continue
        if not eligible(job):
            continue
        if await redis.eval(_CLAIM_LUA, 2, QUEUE_KEY, INFLIGHT_KEY, uid):
            return job
    return None


async def ack(redis: Redis, task_uid: str) -> None:
    """Forget a finished job."""
    await redis.hdel(INFLIGHT_KEY, task_uid)
    await redis.hdel(JOBS_KEY, task_uid)


async def recover_inflight(redis: Redis) -> int:
    """
    Return in-flight jobs to the queue with their original score.

    Assumes a single ai-toolkit instance: every in-flight job belonged to the
    process that just started over (same assumption as free_fallback).
    """
    inflight = await redis.hgetall(INFLIGHT_KEY)
    for uid, score in inflight.items():
        await redis.zadd(QUEUE_KEY, {uid: float(score)})
        await redis.hdel(INFLIGHT_KEY, uid)
    if inflight:
        logger.warning("transcribe_queue.recovered_inflight count=%s", len(inflight))
    return len(inflight)


async def position(redis: Redis, task_uid: str) -> int | None:
    """Return the 1-based queue position of a waiting task, else None."""
    rank = await redis.zrank(QUEUE_KEY, task_uid)
    return None if rank is None else rank + 1


async def depth(redis: Redis | None) -> int:
    """Return the number of waiting jobs (0 without Redis)."""
    return 0 if redis is None else int(await redis.zcard(QUEUE_KEY))
