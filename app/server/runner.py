"""
Run uvicorn with a real graceful shutdown.

The previous ``main.py`` installed its own SIGINT/SIGTERM handler next to the
one uvicorn installs in ``Server.serve`` (``capture_signals``), logged
"Shutdown complete." straight away and cancelled the serve task. In-flight
requests were cut, starlette logged a lifespan ``CancelledError`` (GlitchTip
AI-TOOLKIT-2), and on SIGINT the second ``handle_exit`` set ``force_exit``.

Here uvicorn alone handles the signals: it stops accepting, waits up to
``GRACEFUL_SHUTDOWN_SECONDS`` for open requests and WebSockets, then runs the
lifespan shutdown. "Shutdown complete." is logged only after that.
``GracefulServer`` also tells the queue workers to stop claiming jobs as soon
as the signal arrives, not only once the drain is over.
"""

from __future__ import annotations

import logging
import os
import signal
from collections.abc import Callable
from types import FrameType
from typing import Any

import uvicorn

from utils.lifecycle import request_drain
from utils.secret_scrub import install_log_scrubbing

logger = logging.getLogger(__name__)

DEFAULT_GRACEFUL_SHUTDOWN_SECONDS = 25
_STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM)


def graceful_shutdown_seconds() -> int:
    """Return the request drain timeout (``GRACEFUL_SHUTDOWN_SECONDS``, default 25)."""
    raw = os.environ.get("GRACEFUL_SHUTDOWN_SECONDS", "").strip()
    if not raw:
        return DEFAULT_GRACEFUL_SHUTDOWN_SECONDS
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning(
            "Invalid GRACEFUL_SHUTDOWN_SECONDS=%r; using %ds",
            raw,
            DEFAULT_GRACEFUL_SHUTDOWN_SECONDS,
        )
        return DEFAULT_GRACEFUL_SHUTDOWN_SECONDS


def build_config(
    app: str | Callable[..., Any], *, port: int, **kwargs: object
) -> uvicorn.Config:
    """Return the uvicorn config used in production (one worker, access log)."""
    options: dict[str, Any] = {
        "host": "0.0.0.0",  # ruff: ignore[hardcoded-bind-all-interfaces]
        "port": port,
        "access_log": True,
        "workers": 1,
        "timeout_graceful_shutdown": graceful_shutdown_seconds(),
    }
    options.update(kwargs)
    config = uvicorn.Config(app, **options)
    # uvicorn.Config configures uvicorn's own log handlers; scrub them too.
    install_log_scrubbing()
    return config


class GracefulServer(uvicorn.Server):
    """uvicorn server that also stops background job claims on SIGINT/SIGTERM."""

    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        """
        Start the drain: no new queued jobs, then uvicorn's own handling.

        Without this the workers would keep claiming jobs during the request
        drain (up to ``GRACEFUL_SHUTDOWN_SECONDS``), and the lifespan shutdown
        would then cut those jobs instead of leaving them queued.
        """
        request_drain()
        super().handle_exit(sig, frame)


async def serve(server: uvicorn.Server) -> None:
    """
    Serve until uvicorn has drained and shut down after SIGINT/SIGTERM.

    After ``serve()`` uvicorn restores the previous signal handlers and raises
    the captured signal again. Pointing the previous handler at
    ``server.handle_exit`` (a no-op once stopped) lets the process finish its
    own cleanup and exit 0 instead of being killed by that replay before
    "Shutdown complete." is logged and pending Sentry events are flushed. A
    signal that arrives before uvicorn starts also stops it cleanly.
    """
    previous = {sig: signal.getsignal(sig) for sig in _STOP_SIGNALS}
    for sig in _STOP_SIGNALS:
        signal.signal(sig, server.handle_exit)
    try:
        await server.serve()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, signal.SIG_DFL if handler is None else handler)
    logger.info("Shutdown complete.")
