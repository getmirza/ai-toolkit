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
    acquire_slot,
    background_stop_seconds,
    draining,
    lifespan_phase,
    request_drain,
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


class TestDrain:
    def test_stop_signal_drains_without_stopping_loops(self) -> None:
        assert not draining()
        request_drain()
        assert draining()
        assert not shutdown_requested()  # loops keep running and draining jobs

    def test_shutdown_implies_draining_and_reset_clears_both(self) -> None:
        request_shutdown()
        assert draining()
        request_drain()
        lifecycle.reset_shutdown()
        assert not draining()
        assert not shutdown_requested()


class TestAcquireSlot:
    async def test_free_slot_is_taken_at_once(self) -> None:
        slots = asyncio.Semaphore(1)
        assert await acquire_slot(slots, stop=shutdown_requested) is True
        assert slots.locked()

    async def test_nothing_taken_once_stopping(self) -> None:
        slots = asyncio.Semaphore(1)
        request_shutdown()
        assert await acquire_slot(slots, stop=shutdown_requested) is False
        assert not slots.locked()

    async def test_wait_for_a_busy_slot_ends_on_stop(self) -> None:
        slots = asyncio.Semaphore(1)
        await slots.acquire()  # a long job holds the only slot
        waiter = asyncio.create_task(acquire_slot(slots, stop=shutdown_requested))
        await asyncio.sleep(0.05)
        assert not waiter.done()
        request_shutdown()
        assert await asyncio.wait_for(waiter, 2) is False
        slots.release()
        assert not slots.locked()  # the stopped waiter took nothing

    async def test_wait_for_a_busy_slot_gets_it_when_freed(self) -> None:
        slots = asyncio.Semaphore(1)
        await slots.acquire()
        waiter = asyncio.create_task(acquire_slot(slots, stop=shutdown_requested))
        await asyncio.sleep(0.05)
        slots.release()
        assert await asyncio.wait_for(waiter, 2) is True
        assert slots.locked()


class TestStopSeconds:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [(None, 12.0), ("", 12.0), ("2.5", 2.5), ("-1", 0.0), ("soon", 12.0)],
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

    async def test_stubborn_worker_is_reported_and_cancelled_before_return(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        cleanup: list[str] = []

        async def stubborn() -> None:
            try:
                await asyncio.sleep(30)
            finally:
                await asyncio.sleep(0.01)  # e.g. the ack of an interrupted job
                cleanup.append("acked")

        worker = asyncio.create_task(stubborn())
        await asyncio.sleep(0)
        app = SimpleNamespace(state=SimpleNamespace(worker=worker))
        assert await stop_background_work(app, limit=0.05) is False
        # Cancelled and wound down here, while the datasources are still open.
        assert worker.cancelled()
        assert cleanup == ["acked"]
        assert "still running after 0s; cancelling them" in caplog.text
        assert "other started jobs are acked and NOT re-queued" in caplog.text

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
