"""
SIGTERM/SIGINT drain in-flight requests instead of cancelling the server.

Regression for GlitchTip AI-TOOLKIT-2: the old main.py logged "Shutdown
complete." right after the signal and cancelled ``server.serve()``; in-flight
requests were cut and starlette logged a lifespan ``CancelledError``.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import socket
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from server import runner
from utils import lifecycle
from utils.lifecycle import LifespanPhase, track_lifespan

pytestmark = pytest.mark.unit

APP_DIR = Path(__file__).resolve().parents[2]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(autouse=True)
def _isolate(monkeypatch: pytest.MonkeyPatch):
    # Logging scrubbing is covered in test_secret_scrub; keep pytest's handlers as they are.
    monkeypatch.setattr(runner, "install_log_scrubbing", lambda: None)
    yield
    lifecycle.reset_shutdown()
    lifecycle._set_phase(LifespanPhase.IDLE)


class TestConfig:
    @pytest.mark.parametrize(
        ("raw", "expected"), [(None, 25), ("", 25), ("40", 40), ("-3", 0), ("ten", 25)]
    )
    def test_graceful_shutdown_seconds(
        self, raw: str | None, expected: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if raw is None:
            monkeypatch.delenv("GRACEFUL_SHUTDOWN_SECONDS", raising=False)
        else:
            monkeypatch.setenv("GRACEFUL_SHUTDOWN_SECONDS", raw)
        assert runner.graceful_shutdown_seconds() == expected

    def test_build_config_keeps_production_options(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GRACEFUL_SHUTDOWN_SECONDS", "12")
        calls: list[bool] = []
        monkeypatch.setattr(runner, "install_log_scrubbing", lambda: calls.append(True))
        config = runner.build_config("main:app", port=8123, log_config=None)
        assert (config.host, config.port, config.workers) == ("0.0.0.0", 8123, 1)  # ruff: ignore[hardcoded-bind-all-interfaces]
        assert config.access_log is True
        assert config.timeout_graceful_shutdown == 12
        assert calls == [True]  # uvicorn's own handlers get scrubbed too

    @pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
    def test_stop_signal_starts_the_background_drain(self, sig: signal.Signals) -> None:
        server = runner.GracefulServer(
            runner.build_config(FastAPI(), port=8123, log_config=None)
        )
        server.handle_exit(sig, None)
        assert lifecycle.draining()
        assert not lifecycle.shutdown_requested()  # loops stop at lifespan shutdown
        assert server.should_exit
        assert not server.force_exit


def _slow_app(events: list[str]) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        events.append("startup")
        try:
            yield
        finally:
            events.append("shutdown")

    app = FastAPI(lifespan=lifespan)

    @app.get("/slow")
    async def slow() -> dict[str, bool]:
        events.append("slow-start")
        await asyncio.sleep(0.8)
        # The queue workers already stopped claiming while this request drains.
        events.append("slow-end:draining" if lifecycle.draining() else "slow-end")
        return {"done": True}

    track_lifespan(app)
    return app


async def _wait_for(predicate, within: float = 10) -> None:
    deadline = time.monotonic() + within
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        await asyncio.sleep(0.02)


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
async def test_signal_drains_in_flight_request_in_process(
    sig: signal.Signals,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Route uvicorn's and our loggers to caplog (other tests may have disabled
    # them through dictConfig or set propagate=False via uvicorn's config).
    for name in ("uvicorn", "uvicorn.error", "server.runner", "utils.lifecycle"):
        monkeypatch.setattr(logging.getLogger(name), "disabled", False)
        monkeypatch.setattr(logging.getLogger(name), "propagate", True)
    caplog.set_level(logging.INFO)
    events: list[str] = []
    port = _free_port()
    config = runner.build_config(
        _slow_app(events),
        port=port,
        host="127.0.0.1",
        timeout_graceful_shutdown=5,
        log_config=None,
    )
    server = runner.GracefulServer(config)

    def guard(*_: object) -> None:  # a stray signal must never kill pytest
        events.append("guard")

    original = signal.signal(sig, guard)
    try:
        serving = asyncio.create_task(runner.serve(server))
        await _wait_for(lambda: server.started)
        async with httpx.AsyncClient(timeout=10, trust_env=False) as client:
            request = asyncio.create_task(client.get(f"http://127.0.0.1:{port}/slow"))
            await _wait_for(lambda: "slow-start" in events)
            os.kill(os.getpid(), sig)
            response = await request
        await asyncio.wait_for(serving, 15)
        assert signal.getsignal(sig) is guard  # previous handler restored
    finally:
        signal.signal(sig, original)

    assert response.status_code == 200
    assert response.json() == {"done": True}
    assert events == ["startup", "slow-start", "slow-end:draining", "shutdown"]
    messages = [record.getMessage() for record in caplog.records]
    assert messages[-1] == "Shutdown complete."
    assert "Waiting for connections to close. (CTRL+C to force quit)" in messages
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert "CancelledError" not in caplog.text


@pytest.mark.slow
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_signal_drains_and_exits_cleanly_as_a_process(sig: signal.Signals) -> None:
    port = _free_port()
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("SENTRY_", "COV_CORE"))
    }
    env.update(PYTHONPATH=str(APP_DIR), GRACEFUL_SHUTDOWN_SECONDS="10")
    process = subprocess.Popen(  # ruff: ignore[subprocess-without-shell-equals-true]
        [sys.executable, "tests/fixtures/graceful_server.py", str(port), "1.5"],
        cwd=APP_DIR,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    lines: list[str] = []
    reader = threading.Thread(target=lambda: lines.extend(process.stdout), daemon=True)
    reader.start()
    result: dict[str, object] = {}
    try:
        deadline = time.monotonic() + 60
        while not any("Uvicorn running" in line for line in lines):
            assert process.poll() is None, "".join(lines)
            assert time.monotonic() < deadline, "".join(lines)
            time.sleep(0.05)

        def call() -> None:
            try:
                response = httpx.get(
                    f"http://127.0.0.1:{port}/slow", timeout=20, trust_env=False
                )
                result["status"], result["body"] = response.status_code, response.json()
            except httpx.HTTPError as exc:
                result["error"] = repr(exc)

        caller = threading.Thread(target=call)
        caller.start()
        while not any("slow-start" in line for line in lines):
            assert time.monotonic() < deadline, "".join(lines)
            time.sleep(0.02)
        process.send_signal(sig)
        caller.join(30)
        returncode = process.wait(30)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(10)
        reader.join(5)

    output = "".join(lines)
    assert result == {"status": 200, "body": {"done": True}}, output
    assert returncode == 0, output
    for milestone in (
        "background-draining",
        "slow-end",
        "background-stopped",
        "lifespan-shutdown",
    ):
        assert milestone in output, output
    assert output.rstrip().splitlines()[-1].endswith("Shutdown complete."), output
    # Background work hears the signal while the request is still draining.
    assert output.index("background-draining") < output.index("slow-end")
    assert output.index("slow-end") < output.index("lifespan-shutdown")
    assert "Traceback" not in output, output
    assert "CancelledError" not in output, output
    assert "ERROR" not in output, output
