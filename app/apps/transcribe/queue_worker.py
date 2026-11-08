"""
Worker that submits queued transcription tasks with global and per-scope limits.

Source: 2026-10-16 audit (no shared limit, order or restart recovery). It runs
inside the ai-toolkit process like the free-fallback worker. ``slots`` caps
concurrent submissions on this server; ``per_scope`` stops one workspace (else
user) from taking every slot. A slot is held only while the task is submitted;
Soniox transcribes asynchronously and the webhook finishes the task.

Batch-lane jobs (``lane.py``) are claimed only when the fast lane is empty, and
at most ``batch_slots`` of them run at once, so a fast job that arrives always
finds a free slot.
"""

import asyncio
import logging
import time
from collections import Counter
from collections.abc import Awaitable, Callable

from redis.asyncio import Redis

from server.config import Settings
from utils.free_fallback.policy import admission_scope
from utils.lifecycle import (
    acquire_slot,
    draining,
    shutdown_requested,
    wait_for_shutdown,
)
from utils.redis_client import get_redis
from utils.tracing import trace_scope

from . import job_queue
from .job_queue import TranscribeJob
from .lane import BATCH, FAST

logger = logging.getLogger(__name__)

Runner = Callable[[str], Awaitable[None]]
BLOCKING_WAIT_SECONDS = 120.0
EWMA_WEIGHT = 0.3


class TranscribeQueueWorker:
    """Consume the transcription queue with bounded concurrency."""

    def __init__(
        self,
        *,
        runner: Runner,
        slots: int,
        per_scope: int,
        batch_slots: int = 1,
        poll_interval: float = 0.5,
        error_backoff: float = 5.0,
    ) -> None:
        """Create a worker; ``runner`` submits one task by uid."""
        self._runner = runner
        self._slots_total = max(1, slots)
        self._slots = asyncio.Semaphore(self._slots_total)
        self._per_scope = max(1, per_scope)
        self._batch_slots = max(1, min(batch_slots, self._slots_total))
        self._poll_interval = poll_interval
        self._error_backoff = error_backoff
        self._active: Counter[str] = Counter()
        self._active_batch = 0
        self._running: set[asyncio.Task[None]] = set()
        self._submitted: dict[str, asyncio.Event] = {}
        self.avg_run_seconds: float | None = None

    def _spawn(self, coro: Awaitable[None]) -> None:
        task = asyncio.ensure_future(coro)
        self._running.add(task)
        task.add_done_callback(self._running.discard)

    def _eligible(self, job: TranscribeJob) -> bool:
        return self._active[job.scope] < (job.limit or self._per_scope)

    def estimate_wait_seconds(self, position: int) -> float | None:
        """Estimate the wait for a job at ``position`` from recent run times."""
        if self.avg_run_seconds is None:
            return None
        rounds = (max(position, 1) - 1) // self._slots_total
        return rounds * self.avg_run_seconds

    async def _execute(self, job: TranscribeJob) -> None:
        started = time.monotonic()
        try:
            with trace_scope(job.trace_id):
                await self._runner(job.task_uid)
        except asyncio.CancelledError:
            logger.warning(
                "transcribe_queue.job_interrupted task=%s scope=%s lane=%s "
                "run_s=%.1f reason=cancelled",
                job.task_uid,
                job.scope,
                job.lane,
                time.monotonic() - started,
            )
            raise
        except Exception:
            logger.exception("transcribe_queue.job_failed task=%s", job.task_uid)
        elapsed = time.monotonic() - started
        previous = self.avg_run_seconds
        self.avg_run_seconds = (
            elapsed
            if previous is None
            else previous * (1 - EWMA_WEIGHT) + elapsed * EWMA_WEIGHT
        )
        logger.info(
            "transcribe_queue.job_finished task=%s scope=%s lane=%s waited_s=%.1f "
            "run_s=%.1f",
            job.task_uid,
            job.scope,
            job.lane,
            (time.time() - job.enqueued_at.timestamp()) - elapsed,
            elapsed,
        )

    async def _run_claimed(self, redis: Redis, job: TranscribeJob) -> None:
        try:
            await self._execute(job)
        finally:
            self._active[job.scope] -= 1
            if job.lane == BATCH:
                self._active_batch -= 1
            self._slots.release()
            if event := self._submitted.pop(job.task_uid, None):
                event.set()
            try:
                await job_queue.ack(redis, job.task_uid)
            except Exception:
                logger.exception("transcribe_queue.ack_failed task=%s", job.task_uid)

    def _eligible_while_draining(self, job: TranscribeJob) -> bool:
        # Only a job a request of this process is blocked on (wait_submitted):
        # that request is still being drained and needs its submission.
        return job.task_uid in self._submitted and self._eligible(job)

    async def poll_once(self, redis: Redis) -> bool:
        """Start at most one queued job; False when nothing can run now."""
        # Re-checked after the wait for a slot: a job claimed during shutdown
        # would be cut and acked instead of staying queued.
        if not await acquire_slot(self._slots, stop=shutdown_requested):
            return False
        eligible = self._eligible
        if draining():
            # Stop signal received: other jobs stay queued for the next process.
            if not self._submitted:
                self._slots.release()
                return False
            eligible = self._eligible_while_draining
        try:
            job = await job_queue.claim(
                redis, eligible, allow_batch=self._active_batch < self._batch_slots
            )
        except Exception:
            self._slots.release()
            raise
        if job is None:
            self._slots.release()
            return False
        self._active[job.scope] += 1
        if job.lane == BATCH:
            self._active_batch += 1
        await self._log_started(redis, job)
        self._spawn(self._run_claimed(redis, job))
        return True

    async def _log_started(self, redis: Redis, job: TranscribeJob) -> None:
        """Log the claim with the lane and the wait, plus what is still queued."""
        waiting = await job_queue.publish_depths(redis)
        logger.info(
            "transcribe_queue.job_started task=%s scope=%s lane=%s waited_s=%.1f "
            "queued_fast=%s queued_batch=%s",
            job.task_uid,
            job.scope,
            job.lane,
            time.time() - job.enqueued_at.timestamp(),
            waiting.get(FAST, "?"),
            waiting.get(BATCH, "?"),
        )

    async def run(self, redis: Redis) -> None:
        """Recover in-flight jobs, consume the queue until shutdown, then drain."""
        await job_queue.recover_inflight(redis)
        while not shutdown_requested():
            try:
                started = await self.poll_once(redis)
            except Exception:
                logger.exception("transcribe_queue.poll_failed")
                await wait_for_shutdown(self._error_backoff)
                continue
            if not started:
                await wait_for_shutdown(self._poll_interval)
        await self.drain()

    async def drain(self) -> None:
        """Wait for the jobs already started (the lifespan bounds the wait)."""
        if self._running:
            await asyncio.gather(*list(self._running), return_exceptions=True)

    async def run_local(self, job: TranscribeJob) -> None:
        """Run a job in-process under the same slot limit (Redis unusable)."""
        async with self._slots:
            await self._execute(job)
        if event := self._submitted.pop(job.task_uid, None):
            event.set()

    async def wait_submitted(self, task_uid: str) -> None:
        """Wait until a blocking job was submitted, up to ``BLOCKING_WAIT_SECONDS``."""
        event = self._submitted.get(task_uid)
        if event is None:
            return
        try:
            await asyncio.wait_for(event.wait(), BLOCKING_WAIT_SECONDS)
        except TimeoutError:
            logger.warning("transcribe_queue.blocking_wait_timeout task=%s", task_uid)

    async def submit(self, job: TranscribeJob) -> int | None:
        """
        Queue ``job``; return its position, or None when it ran in-process.

        Falls back to a bounded in-process run if Redis is missing or fails.
        """
        if job.blocking:
            self._submitted[job.task_uid] = asyncio.Event()
        redis = get_redis()
        if redis is not None:
            try:
                return await job_queue.enqueue(redis, job)
            except Exception:
                logger.exception(
                    "transcribe_queue.enqueue_failed task=%s", job.task_uid
                )
        self._spawn(self.run_local(job))
        return None


async def _run_task(task_uid: str) -> None:
    """Load and start a queued task unless it already reached a final state."""
    from fastapi_mongo_base.tasks import TaskStatusEnum

    from utils.tracing import adopt_trace_id

    from .models import TranscribeTask

    task = await TranscribeTask.find_one({"uid": task_uid, "is_deleted": False})
    if task is None or task.task_status in TaskStatusEnum.finishes():
        return
    adopt_trace_id((task.meta_data or {}).get("trace_id"))
    await task.start_now()


_worker: TranscribeQueueWorker | None = None


def get_worker() -> TranscribeQueueWorker:
    """Return the process-wide worker, creating it on first use."""
    global _worker
    if _worker is None:
        _worker = TranscribeQueueWorker(
            runner=_run_task,
            slots=Settings.transcribe_queue_slots,
            per_scope=Settings.transcribe_queue_per_scope,
            batch_slots=Settings.transcribe_batch_slots,
        )
    return _worker


def make_job(
    task: object, *, blocking: bool, limit: int | None = None
) -> TranscribeJob:
    """Build the queue entry for a task; a batch task is never blocking."""
    lane = getattr(task, "lane", FAST)
    lane = lane if lane == BATCH else FAST
    return TranscribeJob(
        lane=lane,
        task_uid=task.uid,
        scope=admission_scope(
            workspace_id=getattr(task, "workspace_id", None), user_id=task.user_id
        ),
        blocking=blocking and lane == FAST,
        duration_s=float(getattr(task, "audio_duration", 0) or 0),
        limit=limit,
    )


async def run_transcribe_queue_worker() -> None:
    """App lifespan worker: consume the Redis queue when enabled."""
    if not Settings.transcribe_queue_enabled:
        return
    redis = get_redis()
    if redis is None:
        logger.info("transcribe_queue.worker_disabled reason=no_redis")
        return
    await get_worker().run(redis)
