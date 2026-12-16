"""
Bounded worker pool that runs queued grace-tier jobs on free engines.

Runs inside the ai-toolkit process (tasks already run in-process; there
is no Celery). One semaphore caps concurrent jobs on this server at
``policy.max_workers()`` (at most 5) across the Redis consumer and the
no-Redis path. Acking a job releases its scope slot (see queue.py).
"""

import asyncio
import importlib
import logging
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

from redis.asyncio import Redis

from server.config import Settings
from utils.lifecycle import (
    acquire_slot,
    draining,
    shutdown_requested,
    wait_for_shutdown,
)
from utils.redis_client import get_redis
from utils.tracing import trace_scope

from . import queue
from .policy import Capability, max_workers, queued_stt_slots

logger = logging.getLogger(__name__)

FreeTaskHandler = Callable[[str], Awaitable[None]]

# Lazy "module:function" paths keep utils/ free of import cycles with apps/.
HANDLER_PATHS: dict[Capability, str] = {
    Capability.tts: "apps.texttospeech.free_engine:run_free_task",
    Capability.stt: "apps.transcribe.free_engine:run_free_task",
    Capability.ocr: "apps.ocr.free_engine:run_free_task",
}


def resolve_handler(capability: Capability) -> FreeTaskHandler:
    """Import the free-task handler registered for ``capability``."""
    module_name, _, attr = HANDLER_PATHS[capability].partition(":")
    return getattr(importlib.import_module(module_name), attr)


class FreeFallbackWorker:
    """Consume the free queue with a fixed number of concurrent slots."""

    def __init__(
        self,
        *,
        slots: int,
        stt_slots: int | None = None,
        poll_interval: float = 1.0,
        error_backoff: float = 5.0,
    ) -> None:
        """
        Create a worker with ``slots`` concurrent jobs.

        ``stt_slots`` further caps speech jobs, so part of the local speech
        engine stays free for fast work; None means no extra cap.
        """
        self._slots = asyncio.Semaphore(slots)
        self._stt_slots = asyncio.Semaphore(stt_slots) if stt_slots else None
        self._poll_interval = poll_interval
        self._error_backoff = error_backoff
        self._running: set[asyncio.Task[None]] = set()

    def _spawn(self, coro: Awaitable[None]) -> None:
        task = asyncio.ensure_future(coro)
        self._running.add(task)
        task.add_done_callback(self._running.discard)

    async def _dispatch(self, job: queue.FreeFallbackJob) -> None:
        """Run one job; handlers own task state, so only log outcomes here."""
        waited = (datetime.now(UTC) - job.enqueued_at).total_seconds()
        started = time.monotonic()
        logger.info(
            "free_fallback.job_started capability=%s task=%s scope=%s waited_s=%.1f",
            job.capability,
            job.task_uid,
            job.scope,
            waited,
        )
        try:
            await self._run_handler(job)
        except asyncio.CancelledError:
            logger.warning(
                "free_fallback.job_interrupted capability=%s task=%s scope=%s "
                "run_s=%.1f reason=cancelled",
                job.capability,
                job.task_uid,
                job.scope,
                time.monotonic() - started,
            )
            raise
        except Exception:
            logger.exception(
                "free_fallback.job_failed capability=%s task=%s scope=%s",
                job.capability,
                job.task_uid,
                job.scope,
            )
            return
        logger.info(
            "free_fallback.job_finished capability=%s task=%s scope=%s run_s=%.1f",
            job.capability,
            job.task_uid,
            job.scope,
            time.monotonic() - started,
        )

    async def _run_handler(self, job: queue.FreeFallbackJob) -> None:
        """Run the job's handler; speech jobs also wait for a speech slot."""
        handler = resolve_handler(job.capability)
        if job.capability == Capability.stt and self._stt_slots is not None:
            async with self._stt_slots:
                await handler(job.task_uid)
            return
        await handler(job.task_uid)

    def submit_local(self, job: queue.FreeFallbackJob) -> None:
        """Run a job in-process when Redis is unavailable (same slot limit)."""

        async def _run() -> None:
            async with self._slots:
                await self._dispatch(job)

        self._spawn(_run())

    async def _run_reserved(self, redis: Redis, raw: str) -> None:
        job = queue.parse_job(raw)
        cut = False
        try:
            if job is not None:
                with trace_scope(job.trace_id):
                    await self._dispatch(job)
        except asyncio.CancelledError:
            # A job cut by shutdown is not done. Unacked, it stays in flight
            # and recover_inflight gives it to the next process.
            cut = True
            raise
        finally:
            self._slots.release()
            if not cut:
                await self._ack(redis, raw, job.scope if job else None)

    async def _ack(self, redis: Redis, raw: str, scope: str | None) -> None:
        """Ack a job; a failure leaves it in-flight for recover_inflight."""
        try:
            promoted = await queue.ack(redis, raw, scope)
        except Exception:
            logger.exception("free_fallback.ack_failed scope=%s", scope)
            return
        if promoted is not None:
            logger.info("free_fallback.promoted scope=%s", scope)

    async def poll_once(self, redis: Redis) -> bool:
        """Start at most one queued job; False when the queue is empty or stopping."""
        # From the stop signal on, nothing waits on these jobs: leave them
        # queued for the next process instead of starting work shutdown cuts.
        if not await acquire_slot(self._slots, stop=draining):
            return False
        try:
            raw = await queue.reserve(redis)
        except Exception:
            self._slots.release()
            raise
        if raw is None:
            self._slots.release()
            return False
        self._spawn(self._run_reserved(redis, raw))
        return True

    async def run(self, redis: Redis) -> None:
        """Recover in-flight jobs, consume the queue until shutdown, then drain."""
        await queue.recover_inflight(redis)
        while not shutdown_requested():
            try:
                started = await self.poll_once(redis)
            except Exception:
                logger.exception("free_fallback.poll_failed")
                await wait_for_shutdown(self._error_backoff)
                continue
            if not started:
                await wait_for_shutdown(self._poll_interval)
        await self.drain()

    async def drain(self) -> None:
        """Wait for the jobs already started (the lifespan bounds the wait)."""
        if self._running:
            await asyncio.gather(*list(self._running), return_exceptions=True)


_worker: FreeFallbackWorker | None = None


def get_worker() -> FreeFallbackWorker:
    """Return the process-wide worker, creating it on first use."""
    global _worker
    if _worker is None:
        _worker = FreeFallbackWorker(slots=max_workers(), stt_slots=queued_stt_slots())
        logger.info(
            "free_fallback.worker_slots total=%s stt=%s capacity=%s reserved=%s",
            max_workers(),
            queued_stt_slots(),
            Settings.local_stt_capacity,
            Settings.local_stt_reserved_fast,
        )
    return _worker


async def run_free_fallback_worker() -> None:
    """App lifespan worker: consume the Redis free queue when enabled."""
    if not Settings.free_fallback_enabled:
        return
    redis = get_redis()
    if redis is None:
        logger.info("free_fallback.worker_disabled reason=no_redis")
        return
    await get_worker().run(redis)
