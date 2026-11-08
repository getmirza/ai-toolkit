"""Per-user task limit: free 1, paying 3, package can set its own number."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from utils import task_limits


@pytest.fixture(autouse=True)
def _clean() -> None:
    task_limits._gates.clear()
    task_limits._package_cache.clear()


def _task(uid: str, *, user: str = "u1", free: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        uid=uid, user_id=user, workspace_id=None, is_free_fallback=free
    )


async def _run_all(tasks: list[SimpleNamespace]) -> int:
    """Run tasks together; return the most that were running at one moment."""
    running = peak = 0

    async def work(task: SimpleNamespace) -> None:
        nonlocal running, peak
        async with task_limits.task_slot(task):
            running += 1
            peak = max(peak, running)
            await asyncio.sleep(0.02)
            running -= 1

    await asyncio.gather(*(work(t) for t in tasks))
    return peak


@pytest.mark.unit
class TestDefaults:
    async def test_free_user_runs_one_at_a_time(self) -> None:
        with patch.object(task_limits, "package_limit", AsyncMock(return_value=None)):
            peak = await _run_all([_task(str(i), free=True) for i in range(6)])
        assert peak == 1

    async def test_paying_user_runs_three_at_a_time(self) -> None:
        with patch.object(task_limits, "package_limit", AsyncMock(return_value=None)):
            peak = await _run_all([_task(str(i)) for i in range(9)])
        assert peak == 3

    async def test_users_do_not_block_each_other(self) -> None:
        with patch.object(task_limits, "package_limit", AsyncMock(return_value=None)):
            peak = await _run_all(
                [_task(str(i), user=f"u{i}", free=True) for i in range(4)]
            )
        assert peak == 4  # four different free users, one task each

    async def test_a_package_number_replaces_the_default(self) -> None:
        with patch.object(task_limits, "package_limit", AsyncMock(return_value=8)):
            peak = await _run_all([_task(str(i)) for i in range(12)])
        assert peak == 8  # an API package above the paid default
        with patch.object(task_limits, "package_limit", AsyncMock(return_value=2)):
            peak = await _run_all([_task(str(i)) for i in range(6)])
        assert peak == 2  # and one below it


@pytest.mark.unit
class TestWaiting:
    async def test_waiting_tasks_start_in_order(self) -> None:
        order: list[str] = []

        async def work(task: SimpleNamespace) -> None:
            async with task_limits.task_slot(task):
                order.append(task.uid)
                await asyncio.sleep(0.01)

        with patch.object(task_limits, "package_limit", AsyncMock(return_value=None)):
            tasks = [_task(str(i), free=True) for i in range(5)]
            runners = []
            for t in tasks:
                runners.append(asyncio.create_task(work(t)))
                await asyncio.sleep(0)  # arrive one after another
            await asyncio.gather(*runners)
        assert order == ["0", "1", "2", "3", "4"]

    async def test_a_cancelled_waiter_gives_nothing_away_and_blocks_no_one(self) -> None:
        with patch.object(task_limits, "package_limit", AsyncMock(return_value=None)):
            hold = asyncio.Event()

            async def first() -> None:
                async with task_limits.task_slot(_task("a", free=True)):
                    await hold.wait()

            a = asyncio.create_task(first())
            await asyncio.sleep(0.01)
            b = asyncio.create_task(
                task_limits.acquire("user:u1", 1)
            )  # waits behind a
            await asyncio.sleep(0.01)
            b.cancel()
            with pytest.raises(asyncio.CancelledError):
                await b
            hold.set()
            await a
        assert task_limits.snapshot() == {}  # nothing left taken

    async def test_slot_is_returned_when_the_task_fails(self) -> None:
        with patch.object(task_limits, "package_limit", AsyncMock(return_value=None)):
            with pytest.raises(RuntimeError):
                async with task_limits.task_slot(_task("x", free=True)):
                    raise RuntimeError("boom")
        assert task_limits.snapshot() == {}

    async def test_task_without_owner_is_not_limited(self) -> None:
        task = SimpleNamespace(uid="n", user_id="", workspace_id=None)
        async with task_limits.task_slot(task):
            assert task_limits.snapshot() == {}


@pytest.mark.unit
class TestPackageNumber:
    def test_largest_active_value_wins_from_enrollment_or_bundle(self) -> None:
        enrollments = [
            {"status": "active", "meta_data": {"max_parallel_tasks": 5}, "bundles": []},
            {
                "status": "active",
                "meta_data": None,
                "bundles": [{"meta_data": {"max_parallel_tasks": "10"}}],
            },
            {"status": "inactive", "meta_data": {"max_parallel_tasks": 99}},
        ]
        assert task_limits.package_limit_from(enrollments) == 10

    def test_no_or_invalid_number_means_no_package_limit(self) -> None:
        assert task_limits.package_limit_from([]) is None
        bad = [{"meta_data": {"max_parallel_tasks": 0}, "bundles": []}]
        assert task_limits.package_limit_from(bad) is None
        junk = [{"meta_data": {"max_parallel_tasks": "many"}, "bundles": []}]
        assert task_limits.package_limit_from(junk) is None

    async def test_lookup_failure_falls_back_to_the_tier_default(self) -> None:
        with (
            patch.object(task_limits.Settings, "finance_api_key", "k"),
            patch.object(
                task_limits, "_fetch_enrollments", AsyncMock(side_effect=OSError)
            ),
        ):
            assert await task_limits.package_limit(user_id="u", workspace_id=None) is None
            limit, source = await task_limits.resolve_limit(_task("z"))
        assert (limit, source) == (3, "paid")
