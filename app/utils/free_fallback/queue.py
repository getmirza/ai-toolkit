"""
Redis list for grace-tier jobs, with an in-flight list for crash recovery.

Mongo keeps the task itself; a job only carries the capability and task
uid. ``reserve`` moves a job atomically into the in-flight list and ``ack``
removes it, so a crash between the two leaves the job recoverable.
Non-blocking LMOVE is used because the shared client has a 1 s socket
timeout, which a blocking BLMOVE would exceed.

Fair use: each scope (workspace, else user) holds at most one slot key.
The slot owner is in the shared queue or running; later jobs of the scope
wait in a per-scope list and move to the shared queue tail, oldest first,
when the owner is acked. Lua scripts keep admit and release atomic, so a
job can never be left waiting without an owner ahead of it.
"""

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field
from redis.asyncio import Redis

from utils.tracing import get_trace_id

from .policy import Capability

logger = logging.getLogger(__name__)

QUEUE_KEY = "queue:tasks:free_fallback"
INFLIGHT_KEY = "queue:tasks:free_fallback:inflight"
SLOT_KEY_PREFIX = "queue:tasks:free_fallback:slot:"
WAITING_KEY_PREFIX = "queue:tasks:free_fallback:waiting:"
# A slot outlives any normal queue wait. It expires only if its job is lost
# (for example a Redis key was deleted by hand), so the scope cannot stall.
SLOT_TTL_SECONDS = 24 * 60 * 60

# KEYS: slot, queue, waiting. ARGV: job, ttl. If a stale waiting list exists
# without a slot owner, its oldest job goes first and the new job waits.
_ADMIT_LUA = """
if redis.call('SET', KEYS[1], ARGV[1], 'NX', 'EX', ARGV[2]) then
  local head = redis.call('RPOP', KEYS[3])
  local state = 'queued'
  if head then
    redis.call('LPUSH', KEYS[3], ARGV[1])
    redis.call('SET', KEYS[1], head, 'EX', ARGV[2])
    redis.call('LPUSH', KEYS[2], head)
    state = 'waiting'
  else
    redis.call('LPUSH', KEYS[2], ARGV[1])
  end
  return {state, redis.call('LLEN', KEYS[2]), redis.call('LLEN', KEYS[3])}
end
redis.call('LPUSH', KEYS[3], ARGV[1])
return {'waiting', redis.call('LLEN', KEYS[2]), redis.call('LLEN', KEYS[3])}
"""

# KEYS: inflight, slot, waiting, queue. ARGV: job, ttl. Only the slot owner
# releases the slot; the next waiting job becomes owner at the queue tail.
_RELEASE_LUA = """
redis.call('LREM', KEYS[1], 1, ARGV[1])
if redis.call('GET', KEYS[2]) ~= ARGV[1] then
  return false
end
local next_job = redis.call('RPOP', KEYS[3])
if next_job then
  redis.call('SET', KEYS[2], next_job, 'EX', ARGV[2])
  redis.call('LPUSH', KEYS[4], next_job)
  return next_job
end
redis.call('DEL', KEYS[2])
return false
"""


class FreeFallbackJob(BaseModel):
    """One queued grace-tier task."""

    capability: Capability
    task_uid: str
    scope: str | None = None  # None: legacy or in-process job, no slot
    enqueued_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    # Trace of the request that created the job; None for jobs queued before it existed.
    trace_id: str | None = Field(default_factory=get_trace_id)


@dataclass(frozen=True)
class Admission:
    """Where an admitted job went, with backlog sizes for telemetry."""

    state: Literal["queued", "waiting"]
    queue_depth: int
    scope_waiting: int


async def admit(redis: Redis, job: FreeFallbackJob) -> Admission:
    """Queue the job if its scope slot is free, else add it to the scope line."""
    if job.scope is None:
        msg = "admit requires a scoped job"
        raise ValueError(msg)
    state, queue_depth, scope_waiting = await redis.eval(
        _ADMIT_LUA,
        3,
        SLOT_KEY_PREFIX + job.scope,
        QUEUE_KEY,
        WAITING_KEY_PREFIX + job.scope,
        job.model_dump_json(),
        SLOT_TTL_SECONDS,
    )
    if isinstance(state, bytes):
        state = state.decode()
    return Admission(state, int(queue_depth), int(scope_waiting))


async def reserve(redis: Redis) -> str | None:
    """Move the oldest job to the in-flight list; None when the queue is empty."""
    raw = await redis.lmove(QUEUE_KEY, INFLIGHT_KEY, "RIGHT", "LEFT")
    return raw.decode() if isinstance(raw, bytes) else raw


async def ack(redis: Redis, raw: str, scope: str | None = None) -> str | None:
    """
    Remove a finished job from the in-flight list and release its scope slot.

    Returns:
        The waiting job promoted to the shared queue, or None.
    """
    if scope is None:
        await redis.lrem(INFLIGHT_KEY, 1, raw)
        return None
    promoted = await redis.eval(
        _RELEASE_LUA,
        4,
        INFLIGHT_KEY,
        SLOT_KEY_PREFIX + scope,
        WAITING_KEY_PREFIX + scope,
        QUEUE_KEY,
        raw,
        SLOT_TTL_SECONDS,
    )
    if isinstance(promoted, bytes):
        promoted = promoted.decode()
    return promoted or None


async def depth(redis: Redis | None) -> int:
    """Return the number of jobs waiting in the free queue (0 without Redis)."""
    if redis is None:
        return 0
    return int(await redis.llen(QUEUE_KEY))


async def recover_inflight(redis: Redis) -> int:
    """
    Return in-flight jobs to the head of the queue after a restart.

    Assumes a single ai-toolkit instance, like resume_stuck_ocr_tasks:
    every in-flight job belonged to the process that just died.
    """
    recovered = 0
    while await redis.lmove(INFLIGHT_KEY, QUEUE_KEY, "RIGHT", "RIGHT"):
        recovered += 1
    if recovered:
        logger.warning("free_fallback.recovered_inflight count=%s", recovered)
    return recovered


def parse_job(raw: str) -> FreeFallbackJob | None:
    """Decode a queued job; None (and a log line) for malformed entries."""
    try:
        return FreeFallbackJob.model_validate_json(raw)
    except ValueError:
        logger.exception("free_fallback.malformed_job raw=%r", raw[:200])
        return None
