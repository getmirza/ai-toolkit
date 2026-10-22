"""Application entry point with graceful shutdown support."""

import asyncio
import logging
import os
import socket
import sys
from pathlib import Path

import uvicorn

from server import runner
from server.server import app
from utils.sentry_setup import log_startup_identity

__all__ = ["app"]


def _resolve_listen_port() -> int:
    """Use PORT env or 8000; if that address is in use, bind to an ephemeral port."""
    preferred = int(os.environ.get("PORT", "8000"))
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind(("0.0.0.0", preferred))  # ruff: ignore[hardcoded-bind-all-interfaces]
    except OSError:
        s.close()
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("0.0.0.0", 0))  # ruff: ignore[hardcoded-bind-all-interfaces]
        chosen: int = s.getsockname()[1]
        s.close()
        logging.warning(
            "Port %s is in use; listening on OS-assigned port %s",
            preferred,
            chosen,
        )
        return chosen
    else:
        port: int = s.getsockname()[1]
        s.close()
        return port


async def main() -> None:
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="[%(levelname)s] %(message)s",
        )
    module = Path(__file__).stem
    port = _resolve_listen_port()
    config = runner.build_config(f"{module}:app", port=port)
    log_startup_identity()
    logging.info("Uvicorn listening on port %s", port)
    # uvicorn handles SIGINT/SIGTERM: drain, lifespan shutdown, then return.
    await runner.serve(uvicorn.Server(config))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception:
        logging.exception("Unexpected exception occurred")
        sys.exit(1)
