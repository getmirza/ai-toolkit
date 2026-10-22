"""Lifespan phase tracking and the bounded, cooperative stop of background loops."""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from fastapi import FastAPI

from utils import lifecycle
from utils.lifecycle import (
    LifespanPhase,
    background_stop_seconds,
    lifespan_phase,
    request_shutdown,
    shutdown_requested,
    stop_background_work,
    track_lifespan,
    wait_for_shutdown,
)

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _reset(caplog: pytest.LogCaptureFixture):
    lifecycle.logger.disabled = False
    caplog.set_level(logging.INFO, logger=lifecycle.logger.name)
    yield
    lifecycle.reset_shutdown()
    lifecycle._set_phase(LifespanPhase.IDLE)


async def _cooperative_loop(ticks: list[int]) -> None:
    while not await wait_for_shutdown(0.05):
        ticks.append(1)


class TestWaitForShutdown:
    async def test_times_out_without_shutdown(self) -> None:
        started = time.monotonic()
        assert await wait_for_shutdown(0.05) is False
        assert time.monotonic() - started >= 0.05

    async def test_wakes_early_on_shutdown(self) -> None:
        waiter = asyncio.create_task(wait_for_shutdown(30))
        await asyncio.sleep(0.05)
        request_shutdown()
        assert await asyncio.wait_for(waiter, 2) is True
        assert shutdown_requested()

    async def test_zero_timeout_still_yields(self) -> None:
        assert await wait_for_shutdown(0) is False


class TestStopSeconds:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [(None, 5.0), ("", 5.0), ("2.5", 2.5), ("-1", 0.0), ("soon", 5.0)],
    )
    def test_env(
        self, raw: str | None, expected: float, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if raw is None:
            monkeypatch.delenv("BACKGROUND_STOP_SECONDS", raising=False)
        else:
            monkeypatch.setenv("BACKGROUND_STOP_SECONDS", raw)
        assert background_stop_seconds() == expected


class TestStopBackgroundWork:
    async def test_without_worker(self) -> None:
        assert await stop_background_work(SimpleNamespace()) is True
        assert shutdown_requested()

    async def test_cooperative_worker_stops_in_time(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        ticks: list[int] = []
        worker = asyncio.create_task(_cooperative_loop(ticks))
        await asyncio.sleep(0.12)
        app = SimpleNamespace(state=SimpleNamespace(worker=worker))
        assert await stop_background_work(app, limit=2) is True
        assert worker.done() and not worker.cancelled()
        assert ticks
        assert "Background workers stopped" in caplog.text

    async def test_stubborn_worker_is_reported_then_left_to_cancel(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        worker = asyncio.create_task(asyncio.sleep(30))
        app = SimpleNamespace(state=SimpleNamespace(worker=worker))
        try:
            assert await stop_background_work(app, limit=0.05) is False
            assert "still running after 0s; cancelling" in caplog.text
        finally:
            worker.cancel()

    async def test_finished_worker(self) -> None:
        worker = asyncio.create_task(asyncio.sleep(0))
        await worker
        app = SimpleNamespace(state=SimpleNamespace(worker=worker))
        assert await stop_background_work(app) is True


def _app(phases: list[str], *, fail_startup: bool = False) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        phases.append(f"enter:{lifespan_phase()}")
        if fail_startup:
            raise asyncio.CancelledError
        app.state.worker = asyncio.create_task(_cooperative_loop([]))
        try:
            yield
        finally:
            phases.append(f"exit:{lifespan_phase()}:{shutdown_requested()}")
            app.state.worker.cancel()

    return FastAPI(lifespan=lifespan)


class TestTrackLifespan:
    async def test_phases_and_background_stop(self) -> None:
        phases: list[str] = []
        app = _app(phases)
        track_lifespan(app)
        track_lifespan(app)  # idempotent
        request_shutdown()  # a previous lifespan in this process
        assert lifespan_phase() is LifespanPhase.IDLE
        async with app.router.lifespan_context(app):
            assert lifespan_phase() is LifespanPhase.RUNNING
            assert not shutdown_requested()
        assert lifespan_phase() is LifespanPhase.STOPPING
        # The app's own teardown ran after the workers were asked to stop.
        assert phases == ["enter:starting", "exit:stopping:True"]
        assert app.state.worker.done() and not app.state.worker.cancelled()

    async def test_failed_startup_stays_in_starting(self) -> None:
        app = _app([], fail_startup=True)
        track_lifespan(app)
        with pytest.raises(asyncio.CancelledError):
            async with app.router.lifespan_context(app):
                pass
        assert lifespan_phase() is LifespanPhase.STARTING
