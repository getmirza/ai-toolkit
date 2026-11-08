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

Two lanes (see ``lane.py``): ``fast`` is the sorted set above; ``batch`` is a
second sorted set that ``claim`` reads only when the fast lane holds no job at
all. A batch job older than ``transcribe_batch_max_wait_seconds`` is moved to
the fast set with its old score (so it goes first) and competes as fast.
"""

import logging
from collections.abc import Callable
from datetime import UTC, datetime

from pydantic import BaseModel, Field
from redis.asyncio import Redis

from server.config import Settings
from utils.prom import REGISTRY, Gauge
from utils.tracing import get_trace_id

from .lane import BATCH, FAST, LANES

logger = logging.getLogger(__name__)

QUEUE_KEY = "queue:tasks:transcribe"  # the fast lane
BATCH_KEY = "queue:tasks:transcribe:batch"
JOBS_KEY = "queue:tasks:transcribe:jobs"
INFLIGHT_KEY = "queue:tasks:transcribe:inflight"

BACKGROUND_PENALTY_MS = 30_000
DURATION_PENALTY_MS_PER_S = 50
MAX_PENALIZED_DURATION_S = 3600
UNKNOWN_DURATION_S = 60.0
CLAIM_WINDOW = 50

QUEUE_DEPTH = REGISTRY.register(
    Gauge(
        "mirza_toolkit_transcribe_queue_depth",
        "Transcription jobs waiting in each lane.",
        {"lane": LANES},
    )
)

# Largest score penalty a job can carry (background + longest audio), in ms.
_MAX_PENALTY_MS = BACKGROUND_PENALTY_MS + (
    MAX_PENALIZED_DURATION_S * DURATION_PENALTY_MS_PER_S
)

# KEYS: queue, inflight. ARGV: uid. Atomically take a job and remember its score.
_CLAIM_LUA = """
local score = redis.call('ZSCORE', KEYS[1], ARGV[1])
if not score then return false end
redis.call('ZREM', KEYS[1], ARGV[1])
redis.call('HSET', KEYS[2], ARGV[1], score)
return score
"""

# KEYS: batch, fast. ARGV: uid. Atomically move a job between lanes, same score.
_PROMOTE_LUA = """
local score = redis.call('ZSCORE', KEYS[1], ARGV[1])
if not score then return false end
redis.call('ZREM', KEYS[1], ARGV[1])
redis.call('ZADD', KEYS[2], score, ARGV[1])
return score
"""


def _lane_key(lane: str) -> str:
    return BATCH_KEY if lane == BATCH else QUEUE_KEY


class TranscribeJob(BaseModel):
    """One task waiting for a submission slot."""

    task_uid: str
    scope: str
    blocking: bool = False
    lane: str = FAST
    duration_s: float = 0.0
    # Submissions of this scope allowed at once (per-user limit); None: worker default.
    limit: int | None = None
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
    """Add the job to its lane and return its 1-based position in that lane."""
    key = _lane_key(job.lane)
    await redis.hset(JOBS_KEY, job.task_uid, job.model_dump_json())
    await redis.zadd(key, {job.task_uid: priority_score(job)}, nx=True)
    rank = await redis.zrank(key, job.task_uid)
    await publish_depths(redis)
    return (rank if rank is not None else 0) + 1


async def _claim_from(
    redis: Redis, key: str, eligible: Callable[[TranscribeJob], bool]
) -> TranscribeJob | None:
    for uid in await redis.zrange(key, 0, CLAIM_WINDOW - 1):
        job = parse_job(await redis.hget(JOBS_KEY, uid))
        if job is None:
            await redis.zrem(key, uid)
            await redis.hdel(JOBS_KEY, uid)
            continue
        if not eligible(job):
            continue
        if await redis.eval(_CLAIM_LUA, 2, key, INFLIGHT_KEY, uid):
            # The lane it was claimed from, not the one the client asked for.
            return job.model_copy(update={"lane": BATCH if key == BATCH_KEY else FAST})
    return None


async def promote_overdue(redis: Redis, *, now: datetime | None = None) -> int:
    """Move batch jobs that waited past the maximum into the fast lane."""
    now = now or datetime.now(UTC)
    max_wait = Settings.transcribe_batch_max_wait_seconds
    cutoff_ms = (now.timestamp() - max_wait) * 1000 + _MAX_PENALTY_MS
    promoted = 0
    for uid in await redis.zrangebyscore(BATCH_KEY, "-inf", cutoff_ms, 0, CLAIM_WINDOW):
        job = parse_job(await redis.hget(JOBS_KEY, uid))
        if job is None or (now - job.enqueued_at).total_seconds() < max_wait:
            continue
        if await redis.eval(_PROMOTE_LUA, 2, BATCH_KEY, QUEUE_KEY, uid):
            await redis.hset(
                JOBS_KEY, uid, job.model_copy(update={"lane": FAST}).model_dump_json()
            )
            promoted += 1
            logger.warning(
                "transcribe_queue.batch_promoted task=%s waited_s=%.0f max_wait_s=%s",
                uid,
                (now - job.enqueued_at).total_seconds(),
                max_wait,
            )
    return promoted


async def claim(
    redis: Redis,
    eligible: Callable[[TranscribeJob], bool],
    *,
    allow_batch: bool = True,
) -> TranscribeJob | None:
    """
    Take the best-ranked job that ``eligible`` accepts; None when none can run.

    The batch lane is read only when the fast lane is empty and ``allow_batch``
    is set (the worker clears it when its batch slots are in use).
    """
    await promote_overdue(redis)
    job = await _claim_from(redis, QUEUE_KEY, eligible)
    if job is None and allow_batch and not await redis.zcard(QUEUE_KEY):
        job = await _claim_from(redis, BATCH_KEY, eligible)
    return job


async def ack(redis: Redis, task_uid: str) -> None:
    """Forget a finished job."""
    await redis.hdel(INFLIGHT_KEY, task_uid)
    await redis.hdel(JOBS_KEY, task_uid)


async def recover_inflight(redis: Redis) -> int:
    """
    Return in-flight jobs to their lane with their original score.

    Assumes a single ai-toolkit instance: every in-flight job belonged to the
    process that just started over (same assumption as free_fallback).
    """
    inflight = await redis.hgetall(INFLIGHT_KEY)
    for uid, score in inflight.items():
        job = parse_job(await redis.hget(JOBS_KEY, uid))
        key = _lane_key(job.lane) if job else QUEUE_KEY
        await redis.zadd(key, {uid: float(score)})
        await redis.hdel(INFLIGHT_KEY, uid)
    if inflight:
        logger.warning("transcribe_queue.recovered_inflight count=%s", len(inflight))
    return len(inflight)


async def position(redis: Redis, task_uid: str) -> int | None:
    """Return the 1-based position of a waiting task in its lane, else None."""
    for key in (QUEUE_KEY, BATCH_KEY):
        rank = await redis.zrank(key, task_uid)
        if rank is not None:
            return rank + 1
    return None


async def depth(redis: Redis | None, lane: str = FAST) -> int:
    """Return the number of waiting jobs in ``lane`` (0 without Redis)."""
    return 0 if redis is None else int(await redis.zcard(_lane_key(lane)))


async def depths(redis: Redis) -> dict[str, int]:
    """Return the number of waiting jobs per lane."""
    return {lane: await depth(redis, lane) for lane in LANES}


async def publish_depths(redis: Redis) -> dict[str, int]:
    """Set the per-lane depth gauge; never raises (metrics must not stop work)."""
    try:
        current = await depths(redis)
    except Exception:
        logger.warning("transcribe_queue.depth_failed", exc_info=True)
        return {}
    for lane, count in current.items():
        QUEUE_DEPTH.set(count, lane=lane)
    return current
