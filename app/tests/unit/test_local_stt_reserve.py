"""Queued speech jobs leave part of the local engine free for fast work."""

import asyncio
from unittest.mock import patch

import pytest

from server.config import Settings
from utils.free_fallback import policy, queue, worker
from utils.free_fallback.policy import Capability

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("capacity", "reserved", "expected"),
    [(3, 1, 2), (3, 0, 3), (3, 3, 1), (1, 1, 1), (5, 2, 3)],
)
def test_queued_slots_are_capacity_minus_reserve_but_at_least_one(
    monkeypatch, capacity, reserved, expected
):
    monkeypatch.setattr(Settings, "local_stt_capacity", capacity)
    monkeypatch.setattr(Settings, "local_stt_reserved_fast", reserved)
    assert policy.queued_stt_slots() == expected


async def peak_running(
    pool: worker.FreeFallbackWorker, capability: Capability, jobs: int
) -> int:
    """Start ``jobs`` jobs at once and return how many ran at the same time."""
    running = 0
    peak = 0
    release = asyncio.Event()

    async def handler(_uid: str) -> None:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await release.wait()
        running -= 1

    with patch.object(worker, "resolve_handler", return_value=handler):
        started = [
            asyncio.create_task(
                pool._dispatch(
                    queue.FreeFallbackJob(capability=capability, task_uid=f"t{i}")
                )
            )
            for i in range(jobs)
        ]
        for _ in range(20):  # let every job reach its slot
            await asyncio.sleep(0)
        seen = peak
        release.set()
        await asyncio.gather(*started)
    return seen


async def test_speech_jobs_never_exceed_the_speech_slots():
    pool = worker.FreeFallbackWorker(slots=5, stt_slots=2)
    assert await peak_running(pool, Capability.stt, jobs=5) == 2


async def test_every_speech_job_still_runs():
    pool = worker.FreeFallbackWorker(slots=5, stt_slots=1)
    done: list[str] = []

    async def handler(uid: str) -> None:
        await asyncio.sleep(0)
        done.append(uid)

    with patch.object(worker, "resolve_handler", return_value=handler):
        await asyncio.gather(*[
            pool._dispatch(
                queue.FreeFallbackJob(capability=Capability.stt, task_uid=f"t{i}")
            )
            for i in range(4)
        ])
    assert sorted(done) == ["t0", "t1", "t2", "t3"]


async def test_other_job_types_are_not_capped_by_the_speech_slots():
    pool = worker.FreeFallbackWorker(slots=5, stt_slots=1)
    assert await peak_running(pool, Capability.ocr, jobs=3) == 3


async def test_without_speech_slots_nothing_changes():
    pool = worker.FreeFallbackWorker(slots=5)
    assert await peak_running(pool, Capability.stt, jobs=4) == 4


def test_server_worker_uses_the_settings(monkeypatch):
    monkeypatch.setattr(Settings, "local_stt_capacity", 3)
    monkeypatch.setattr(Settings, "local_stt_reserved_fast", 1)
    monkeypatch.setattr(worker, "_worker", None)
    pool = worker.get_worker()
    assert pool._stt_slots is not None
    assert pool._stt_slots._value == 2
