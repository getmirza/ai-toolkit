"""
Serve a slow endpoint through server.runner, for the SIGTERM/SIGINT tests.

Usage: python tests/fixtures/graceful_server.py <port> <slow_seconds>
Prints lifespan and request milestones on stdout.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI

from server import runner
from utils.lifecycle import draining, track_lifespan, wait_for_shutdown


def make_app(slow_seconds: float) -> FastAPI:
    """App with a lifespan-owned background loop and one slow route."""

    async def background_loop() -> None:
        noticed = False
        while not await wait_for_shutdown(0.1):
            if draining() and not noticed:
                noticed = True
                print("background-draining", flush=True)  # ruff: ignore[print]
        print("background-stopped", flush=True)  # ruff: ignore[print]

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        print("lifespan-startup", flush=True)  # ruff: ignore[print]
        app.state.worker = asyncio.create_task(background_loop())
        try:
            yield
        finally:
            app.state.worker.cancel()
            print("lifespan-shutdown", flush=True)  # ruff: ignore[print]

    app = FastAPI(lifespan=lifespan)

    @app.get("/slow")
    async def slow() -> dict[str, bool]:
        print("slow-start", flush=True)  # ruff: ignore[print]
        await asyncio.sleep(slow_seconds)
        print("slow-end", flush=True)  # ruff: ignore[print]
        return {"done": True}

    track_lifespan(app)
    return app


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s %(message)s",
        stream=sys.stdout,
    )
    config = runner.build_config(
        make_app(float(sys.argv[2])), port=int(sys.argv[1]), host="127.0.0.1"
    )
    asyncio.run(runner.serve(runner.GracefulServer(config)))
