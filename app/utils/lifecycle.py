"""
Application lifespan phase and cooperative shutdown of background loops.

``track_lifespan`` wraps the app's lifespan so the process knows whether it
is starting, running or stopping (the Sentry filter only treats a lifespan
``CancelledError`` as shutdown noise while stopping; at startup it is a real
failure). On shutdown it asks the background loops to stop, waits a bounded
time for them, and logs what was still running before the lifespan of
fastapi-mongo-base cancels the worker task and closes the datasources.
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

DEFAULT_BACKGROUND_STOP_SECONDS = 5.0
_POLL_SECONDS = 0.25
_SENTINEL = "_mirza_lifespan_tracked"


class LifespanPhase(enum.StrEnum):
    """Where the ASGI lifespan of this process is."""

    IDLE = "idle"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"


_phase = LifespanPhase.IDLE
_shutdown_requested = False


def lifespan_phase() -> LifespanPhase:
    """Return the current lifespan phase of this process."""
    return _phase


def _set_phase(phase: LifespanPhase) -> None:
    global _phase
    _phase = phase


def shutdown_requested() -> bool:
    """Return True once the service is shutting down."""
    return _shutdown_requested


def request_shutdown() -> None:
    """Ask background loops to finish their current item and return."""
    global _shutdown_requested
    _shutdown_requested = True


def reset_shutdown() -> None:
    """Clear the shutdown request (a new lifespan is starting)."""
    global _shutdown_requested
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

    Returns True when the worker finished in time. Otherwise logs a warning;
    the caller (fastapi-mongo-base's lifespan) then cancels it, and every
    interrupted job logs itself as interrupted.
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
        logger.info(
            "Background workers stopped in %.1fs", time.monotonic() - started
        )
        return True
    logger.warning(
        "Background workers still running after %.0fs; cancelling them "
        "(queued jobs are recovered on the next start)",
        limit,
    )
    return False


def track_lifespan(app: Starlette) -> None:
    """
    Wrap ``app.router.lifespan_context`` to record the phase (idempotent).

    Call after every router is included: FastAPI merges router lifespans
    into ``lifespan_context`` on ``include_router``.
    """
    router = app.router
    inner: Callable[[Any], AbstractAsyncContextManager[Any]] = (
        router.lifespan_context
    )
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
