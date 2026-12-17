"""
Application lifespan phase and cooperative shutdown of background loops.

``track_lifespan`` wraps the app's lifespan so the process knows whether it
is starting, running or stopping (the Sentry filter only treats a lifespan
``CancelledError`` as shutdown noise while stopping; at startup it is a real
failure). On shutdown it asks the background loops to stop, waits a bounded
time for them, and logs what was still running before the lifespan of
fastapi-mongo-base cancels the worker task and closes the datasources.

Shutdown has two steps. On SIGTERM/SIGINT the server calls ``request_drain``:
while uvicorn drains the open requests, the queue workers claim no new jobs
(except a transcription a draining request is blocked on), so queued jobs stay
in Redis for the next process. The lifespan shutdown then calls
``request_shutdown``: loops return and only wait for the jobs they started.
"""

from __future__ import annotations

import asyncio
import enum
import logging
import os
import time
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from starlette.applications import Starlette

logger = logging.getLogger(__name__)

# Room for a realtime audio upload and charge that run after "finished".
DEFAULT_BACKGROUND_STOP_SECONDS = 12.0
# After the stop wait, how long cancelled jobs get to log and ack while the
# datasources are still open.
CANCEL_GRACE_SECONDS = 2.0
_POLL_SECONDS = 0.25
_SENTINEL = "_mirza_lifespan_tracked"


class LifespanPhase(enum.StrEnum):
    """Where the ASGI lifespan of this process is."""

    IDLE = "idle"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"


_phase = LifespanPhase.IDLE
# Plain flags, not asyncio primitives: request_drain runs in a signal handler.
_drain_requested = False
_shutdown_requested = False


def lifespan_phase() -> LifespanPhase:
    """Return the current lifespan phase of this process."""
    return _phase


def _set_phase(phase: LifespanPhase) -> None:
    global _phase
    _phase = phase


def draining() -> bool:
    """Return True from the stop signal on: take no new queued work."""
    return _drain_requested or _shutdown_requested


def request_drain() -> None:
    """Note the stop signal (safe to call from a signal handler)."""
    global _drain_requested
    _drain_requested = True


def shutdown_requested() -> bool:
    """Return True once the lifespan is shutting down."""
    return _shutdown_requested


def request_shutdown() -> None:
    """Ask background loops to finish their current item and return."""
    global _shutdown_requested
    _shutdown_requested = True


def reset_shutdown() -> None:
    """Clear the drain and shutdown requests (a new lifespan is starting)."""
    global _drain_requested, _shutdown_requested
    _drain_requested = False
    _shutdown_requested = False


async def wait_for_shutdown(seconds: float) -> bool:
    """
    Sleep up to ``seconds``, waking early on shutdown.

    Drop-in for ``asyncio.sleep`` in background loops: returns True when
    shutdown was requested, False when the full time elapsed. Always yields
    to the event loop at least once.
    """
    deadline = time.monotonic() + max(0.0, seconds)
    while True:
        await asyncio.sleep(min(max(0.0, deadline - time.monotonic()), _POLL_SECONDS))
        if _shutdown_requested:
            return True
        if time.monotonic() >= deadline:
            return False


async def acquire_slot(slots: asyncio.Semaphore, *, stop: Callable[[], bool]) -> bool:
    """
    Take a slot from ``slots``; False, with nothing taken, once ``stop()`` holds.

    A queue loop that blocked in ``slots.acquire()`` while every slot is busy
    would notice shutdown only when a job ends: it would then claim one more
    job that shutdown cuts, or be cancelled in the wait and never drain the
    jobs it started. Free slots are taken at once; full ones are re-checked
    every 250 ms.
    """
    while not stop():
        if not slots.locked():
            await slots.acquire()  # a slot is free: returns without waiting
            return True
        await asyncio.sleep(_POLL_SECONDS)
    return False


def background_stop_seconds() -> float:
    """Return how long shutdown waits for background loops (env override)."""
    raw = os.environ.get("BACKGROUND_STOP_SECONDS", "").strip()
    if not raw:
        return DEFAULT_BACKGROUND_STOP_SECONDS
    try:
        return max(0.0, float(raw))
    except ValueError:
        logger.warning(
            "Invalid BACKGROUND_STOP_SECONDS=%r; using %.0fs",
            raw,
            DEFAULT_BACKGROUND_STOP_SECONDS,
        )
        return DEFAULT_BACKGROUND_STOP_SECONDS


async def stop_background_work(app: object, limit: float | None = None) -> bool:
    """
    Request shutdown and wait up to ``limit`` seconds for ``app.state.worker``.

    Returns True when the worker finished in time. Otherwise logs a warning
    and cancels it here, waiting up to ``CANCEL_GRACE_SECONDS`` so every
    interrupted job logs itself and is acked before the datasources close.
    """
    request_shutdown()
    worker = getattr(getattr(app, "state", None), "worker", None)
    if not isinstance(worker, asyncio.Task) or worker.done():
        return True
    if limit is None:
        limit = background_stop_seconds()
    started = time.monotonic()
    logger.info("Stopping background workers (waiting up to %.0fs)", limit)
    done, _pending = await asyncio.wait({worker}, timeout=limit)
    if done:
        logger.info("Background workers stopped in %.1fs", time.monotonic() - started)
        return True
    logger.warning(
        "Background workers still running after %.0fs; cancelling them. "
        "Free-tier jobs they started stay in flight and run again after the "
        "restart; other started jobs are acked and NOT re-queued (see the "
        "job_interrupted lines); jobs not yet claimed stay queued.",
        limit,
    )
    worker.cancel()
    await asyncio.wait({worker}, timeout=CANCEL_GRACE_SECONDS)
    return False


def track_lifespan(app: Starlette) -> None:
    """
    Wrap ``app.router.lifespan_context`` to record the phase (idempotent).

    Call after every router is included: FastAPI merges router lifespans
    into ``lifespan_context`` on ``include_router``.
    """
    router = app.router
    inner: Callable[[Any], AbstractAsyncContextManager[Any]] = router.lifespan_context
    if getattr(inner, _SENTINEL, False):
        return

    @asynccontextmanager
    async def tracked(app_: Starlette) -> AsyncIterator[object]:
        reset_shutdown()
        _set_phase(LifespanPhase.STARTING)
        async with inner(app_) as state:
            _set_phase(LifespanPhase.RUNNING)
            try:
                yield state
            finally:
                _set_phase(LifespanPhase.STOPPING)
                await stop_background_work(app_)

    setattr(tracked, _SENTINEL, True)
    router.lifespan_context = tracked
