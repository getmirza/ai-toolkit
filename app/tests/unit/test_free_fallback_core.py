"""Unit tests for the free / grace tier policy, Redis queue, routing, and worker."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import fakeredis
import pytest
from fastapi_mongo_base.tasks import TaskStatusEnum

from server.config import Settings
from utils.free_fallback import policy, queue, routing, worker
from utils.free_fallback.policy import Capability


def FakeRedis() -> fakeredis.FakeAsyncRedis:  # ruff: ignore[invalid-function-name]
    """In-memory Redis that runs the queue's Lua scripts (fakeredis + lupa)."""
    return fakeredis.FakeAsyncRedis(decode_responses=True)


def _job(uid: str, scope: str | None = "workspace:w1") -> queue.FreeFallbackJob:
    return queue.FreeFallbackJob(capability=Capability.ocr, task_uid=uid, scope=scope)


async def _queued_uids(redis: fakeredis.FakeAsyncRedis, key: str) -> list[str]:
    """Job uids of a list, oldest first."""
    raws = await redis.lrange(key, 0, -1)
    return [queue.parse_job(raw).task_uid for raw in reversed(raws)]


def _enabled(**overrides: object):
    values = {
        "free_fallback_enabled": True,
        "free_fallback_capabilities": "chat,tts,stt,ocr,text",
        "openrouter_api_key": "or-key",
        "free_tts_base_url": "http://tts",
        "free_stt_base_url": "http://stt",
        **overrides,
    }
    return patch.multiple(Settings, **values)


def _task(**attrs: object) -> MagicMock:
    task = MagicMock()
    task.uid = "task-1"
    task.user_id = "user-1"
    task.workspace_id = None
    task.task_status = TaskStatusEnum.processing
    task.is_free_fallback = False
    task.fallback_tier = None
    task.fallback_state = None
    task.fallback_notice = None
    task.save_report = AsyncMock()
    for key, value in attrs.items():
        setattr(task, key, value)
    return task


@pytest.mark.unit
class TestPolicy:
    def test_disabled_by_master_flag(self) -> None:
        with _enabled(free_fallback_enabled=False):
            assert not any(policy.is_enabled(c) for c in Capability)

    def test_all_enabled_when_configured(self) -> None:
        with _enabled():
            assert all(policy.is_enabled(c) for c in Capability)

    def test_capability_must_be_listed(self) -> None:
        with _enabled(free_fallback_capabilities="chat, ocr"):
            assert policy.is_enabled(Capability.ocr)
            assert not policy.is_enabled(Capability.tts)

    @pytest.mark.parametrize(
        ("setting", "capability"),
        [
            ("openrouter_api_key", Capability.chat),
            ("free_tts_base_url", Capability.tts),
            ("free_stt_base_url", Capability.stt),
        ],
    )
    def test_unconfigured_engine_disables_capability(
        self, setting: str, capability: Capability
    ) -> None:
        with _enabled(**{setting: None}):
            assert not policy.is_enabled(capability)

    @pytest.mark.parametrize(
        ("configured", "expected"), [(0, 1), (2, 2), (5, 5), (9, 5)]
    )
    def test_max_workers_is_clamped(self, configured: int, expected: int) -> None:
        with patch.object(Settings, "free_fallback_max_workers", configured):
            assert policy.max_workers() == expected

    def test_default_workers_and_workspace_cap(self) -> None:
        assert Settings.free_fallback_max_workers == 5
        assert policy.FREE_FALLBACK_MAX_PENDING_PER_WORKSPACE == 1

    @pytest.mark.parametrize(
        ("workspace_id", "expected"),
        [("w1", "workspace:w1"), (None, "user:u1"), ("", "user:u1")],
    )
    def test_admission_scope_prefers_workspace(
        self, workspace_id: str | None, expected: str
    ) -> None:
        assert policy.admission_scope(workspace_id=workspace_id, user_id="u1") == (
            expected
        )

    @pytest.mark.parametrize(
        ("depth", "waiting", "expected"),
        [
            (19, 9, []),
            (20, 0, ["queue_depth_spike"]),
            (0, 10, ["scope_backlog_spike"]),
            (25, 12, ["queue_depth_spike", "scope_backlog_spike"]),
        ],
    )
    def test_backlog_alerts(self, depth: int, waiting: int, expected: list) -> None:
        with patch.multiple(
            Settings,
            free_fallback_queue_depth_warn=20,
            free_fallback_scope_backlog_warn=10,
        ):
            assert (
                policy.backlog_alerts(queue_depth=depth, scope_waiting=waiting)
                == expected
            )


@pytest.mark.unit
class TestQueue:
    async def test_reserve_ack_round_trip_is_fifo(self) -> None:
        redis = FakeRedis()
        await queue.admit(redis, _job("a", "workspace:w1"))
        await queue.admit(redis, _job("b", "workspace:w2"))
        assert await queue.depth(redis) == 2

        raw = await queue.reserve(redis)
        assert raw is not None
        assert queue.parse_job(raw).task_uid == "a"
        assert await redis.lrange(queue.INFLIGHT_KEY, 0, -1) == [raw]

        assert await queue.ack(redis, raw, "workspace:w1") is None
        assert await redis.llen(queue.INFLIGHT_KEY) == 0
        assert await redis.exists(queue.SLOT_KEY_PREFIX + "workspace:w1") == 0
        assert await queue.depth(redis) == 1

    async def test_second_job_of_scope_waits_not_rejected(self) -> None:
        redis = FakeRedis()
        first = await queue.admit(redis, _job("a"))
        second = await queue.admit(redis, _job("b"))
        third = await queue.admit(redis, _job("c"))

        assert first == queue.Admission("queued", 1, 0)
        assert second == queue.Admission("waiting", 1, 1)
        assert third == queue.Admission("waiting", 1, 2)
        assert await _queued_uids(redis, queue.QUEUE_KEY) == ["a"]

    async def test_ack_promotes_waiting_job_behind_other_scopes(self) -> None:
        redis = FakeRedis()
        await queue.admit(redis, _job("a1", "workspace:a"))
        await queue.admit(redis, _job("a2", "workspace:a"))
        await queue.admit(redis, _job("a3", "workspace:a"))
        await queue.admit(redis, _job("b1", "workspace:b"))

        raw = await queue.reserve(redis)
        promoted = await queue.ack(redis, raw, "workspace:a")

        assert queue.parse_job(promoted).task_uid == "a2"
        # FIFO: b1 was already queued, so it runs before the promoted a2.
        assert await _queued_uids(redis, queue.QUEUE_KEY) == ["b1", "a2"]
        waiting = queue.WAITING_KEY_PREFIX + "workspace:a"
        assert await _queued_uids(redis, waiting) == ["a3"]
        slot = queue.SLOT_KEY_PREFIX + "workspace:a"
        assert await redis.get(slot) == promoted
        assert await redis.ttl(slot) > 0

    async def test_ack_by_non_owner_keeps_slot(self) -> None:
        redis = FakeRedis()
        await queue.admit(redis, _job("a"))
        await queue.admit(redis, _job("b"))
        stale = _job("old").model_dump_json()
        await redis.lpush(queue.INFLIGHT_KEY, stale)

        assert await queue.ack(redis, stale, "workspace:w1") is None
        assert await redis.llen(queue.INFLIGHT_KEY) == 0
        assert await redis.llen(queue.WAITING_KEY_PREFIX + "workspace:w1") == 1

    async def test_admit_repairs_waiting_line_without_owner(self) -> None:
        redis = FakeRedis()
        await queue.admit(redis, _job("a"))
        await queue.admit(redis, _job("b"))
        await redis.delete(queue.SLOT_KEY_PREFIX + "workspace:w1")  # expired

        admission = await queue.admit(redis, _job("c"))

        assert admission.state == "waiting"
        assert await _queued_uids(redis, queue.QUEUE_KEY) == ["a", "b"]
        waiting = queue.WAITING_KEY_PREFIX + "workspace:w1"
        assert await _queued_uids(redis, waiting) == ["c"]

    async def test_admit_requires_scope(self) -> None:
        with pytest.raises(ValueError, match="scoped"):
            await queue.admit(FakeRedis(), _job("a", scope=None))

    async def test_unscoped_ack_only_removes_inflight(self) -> None:
        redis = FakeRedis()
        await redis.lpush(queue.INFLIGHT_KEY, "raw")
        assert await queue.ack(redis, "raw") is None
        assert await redis.llen(queue.INFLIGHT_KEY) == 0

    async def test_bytes_responses_are_decoded(self) -> None:
        redis = fakeredis.FakeAsyncRedis()
        assert (await queue.admit(redis, _job("a"))).state == "queued"
        await queue.admit(redis, _job("b"))
        raw = await queue.reserve(redis)
        promoted = await queue.ack(redis, raw, "workspace:w1")
        assert queue.parse_job(promoted).task_uid == "b"

    async def test_reserve_empty_returns_none(self) -> None:
        assert await queue.reserve(FakeRedis()) is None

    async def test_reserve_decodes_bytes(self) -> None:
        redis = MagicMock()
        redis.lmove = AsyncMock(return_value=b"payload")
        assert await queue.reserve(redis) == "payload"

    async def test_depth_without_redis_is_zero(self) -> None:
        assert await queue.depth(None) == 0

    async def test_recover_inflight_requeues_jobs(self) -> None:
        redis = FakeRedis()
        await queue.admit(redis, _job("a"))
        await queue.reserve(redis)

        assert await queue.recover_inflight(redis) == 1
        assert await queue.depth(redis) == 1
        assert await queue.recover_inflight(redis) == 0

    def test_parse_job_rejects_malformed(self) -> None:
        assert queue.parse_job("not json") is None


@pytest.mark.unit
class TestRouteTask:
    async def test_disabled_leaves_task_untouched(self) -> None:
        task = _task()
        with _enabled(free_fallback_enabled=False):
            result = await routing.route_task(task, Capability.ocr)
        assert result is routing.RouteResult.disabled
        assert task.is_free_fallback is False
        task.save_report.assert_not_awaited()

    async def test_queued_marks_task_and_admits_scoped_job(self) -> None:
        task = _task(workspace_id="w9")
        redis = FakeRedis()
        with _enabled(), patch.object(routing, "get_redis", return_value=redis):
            result = await routing.route_task(task, Capability.stt)

        assert result is routing.RouteResult.queued
        assert task.is_free_fallback is True
        assert task.fallback_tier == "grace"
        assert task.fallback_state == "queued"
        assert task.fallback_notice == policy.FREE_FALLBACK_NOTICE
        assert task.task_status == TaskStatusEnum.init
        task.save_report.assert_awaited_once_with(policy.FREE_FALLBACK_NOTICE)
        job = queue.parse_job((await redis.lrange(queue.QUEUE_KEY, 0, -1))[0])
        assert (job.capability, job.task_uid, job.scope) == (
            Capability.stt,
            "task-1",
            "workspace:w9",
        )

    async def test_busy_workspace_waits_in_line_never_rejected(self) -> None:
        redis = FakeRedis()
        tasks = [
            _task(uid=f"t{i}", user_id=f"u{i}", workspace_id="w1") for i in range(3)
        ]
        with _enabled(), patch.object(routing, "get_redis", return_value=redis):
            results = [await routing.route_task(t, Capability.ocr) for t in tasks]

        assert results == [routing.RouteResult.queued] * 3
        assert all(t.fallback_state == "queued" for t in tasks)
        assert await _queued_uids(redis, queue.QUEUE_KEY) == ["t0"]
        waiting = queue.WAITING_KEY_PREFIX + "workspace:w1"
        assert await _queued_uids(redis, waiting) == ["t1", "t2"]

    async def test_without_workspace_scope_is_user(self) -> None:
        redis = FakeRedis()
        with _enabled(), patch.object(routing, "get_redis", return_value=redis):
            await routing.route_task(_task(uid="a"), Capability.ocr)
            await routing.route_task(_task(uid="b", user_id="user-2"), Capability.ocr)
        assert await _queued_uids(redis, queue.QUEUE_KEY) == ["a", "b"]

    async def test_backlog_spike_logs_warning(self) -> None:
        redis = FakeRedis()
        with (
            _enabled(
                free_fallback_queue_depth_warn=1, free_fallback_scope_backlog_warn=1
            ),
            patch.object(routing, "get_redis", return_value=redis),
            patch.object(routing, "logger") as logger,
        ):
            await routing.route_task(_task(uid="a"), Capability.ocr)
            await routing.route_task(_task(uid="b"), Capability.ocr)

        admitted = [c.args[4] for c in logger.info.call_args_list]
        assert admitted == ["queued", "waiting"]
        alerts = [(c.args[1], c.args[3]) for c in logger.warning.call_args_list]
        assert alerts == [
            ("queue_depth_spike", "a"),
            ("queue_depth_spike", "b"),
            ("scope_backlog_spike", "b"),
        ]

    @pytest.mark.parametrize("redis_broken", [False, True])
    async def test_runs_in_process_when_redis_unusable(
        self, redis_broken: bool
    ) -> None:
        task = _task()
        redis = None
        if redis_broken:
            redis = MagicMock()
            redis.eval = AsyncMock(side_effect=ConnectionError("down"))
        fake_worker = MagicMock()
        with (
            _enabled(),
            patch.object(routing, "get_redis", return_value=redis),
            patch.object(routing, "get_worker", return_value=fake_worker),
        ):
            result = await routing.route_task(task, Capability.ocr)

        assert result is routing.RouteResult.queued
        job = fake_worker.submit_local.call_args.args[0]
        assert job.task_uid == "task-1"


@pytest.mark.unit
class TestBeginProcessing:
    async def test_marks_queued_task_processing(self) -> None:
        task = _task(is_free_fallback=True, fallback_state="queued")
        assert await routing.begin_processing(task) is True
        assert task.fallback_state == "processing"
        assert task.task_status == TaskStatusEnum.processing
        task.save_report.assert_awaited_once()

    @pytest.mark.parametrize(
        ("is_free", "state"), [(False, "queued"), (True, "completed"), (True, None)]
    )
    async def test_skips_tasks_not_pending(self, is_free: bool, state: str) -> None:
        task = _task(is_free_fallback=is_free, fallback_state=state)
        assert await routing.begin_processing(task) is False
        task.save_report.assert_not_awaited()


@pytest.mark.unit
class TestWorker:
    def test_resolve_handler_imports_registered_path(self) -> None:
        from apps.ocr import free_engine

        assert worker.resolve_handler(Capability.ocr) is free_engine.run_free_task

    async def test_dispatch_logs_handler_failure(self) -> None:
        handler = AsyncMock(side_effect=RuntimeError("boom"))
        job = queue.FreeFallbackJob(capability=Capability.tts, task_uid="t")
        with patch.object(worker, "resolve_handler", return_value=handler):
            await worker.FreeFallbackWorker(slots=1)._dispatch(job)
        handler.assert_awaited_once_with("t")

    async def test_poll_once_runs_job_and_acks(self) -> None:
        redis = FakeRedis()
        await queue.admit(redis, _job("a"))
        handler = AsyncMock()
        pool = worker.FreeFallbackWorker(slots=1)
        with patch.object(worker, "resolve_handler", return_value=handler):
            assert await pool.poll_once(redis) is True
            await asyncio.gather(*pool._running)
        handler.assert_awaited_once_with("a")
        assert await redis.llen(queue.INFLIGHT_KEY) == 0
        assert await redis.exists(queue.SLOT_KEY_PREFIX + "workspace:w1") == 0
        assert await pool.poll_once(redis) is False

    async def test_workspace_runs_one_at_a_time_in_fifo_order(self) -> None:
        redis = FakeRedis()
        for uid, scope in [("a1", "a"), ("a2", "a"), ("b1", "b"), ("a3", "a")]:
            await queue.admit(redis, _job(uid, f"workspace:{scope}"))
        order: list[str] = []
        handler = AsyncMock(side_effect=order.append)
        pool = worker.FreeFallbackWorker(slots=5)
        with patch.object(worker, "resolve_handler", return_value=handler):
            while await pool.poll_once(redis):
                await asyncio.gather(*pool._running)
        assert order == ["a1", "b1", "a2", "a3"]
        assert await redis.dbsize() == 0

    async def test_failed_job_still_releases_scope(self) -> None:
        redis = FakeRedis()
        await queue.admit(redis, _job("a"))
        await queue.admit(redis, _job("b"))
        pool = worker.FreeFallbackWorker(slots=1)
        handler = AsyncMock(side_effect=RuntimeError("boom"))
        with patch.object(worker, "resolve_handler", return_value=handler):
            await pool.poll_once(redis)
            await asyncio.gather(*pool._running)
        assert await _queued_uids(redis, queue.QUEUE_KEY) == ["b"]

    async def test_ack_failure_is_logged_and_slot_released(self) -> None:
        redis = FakeRedis()
        await queue.admit(redis, _job("a"))
        pool = worker.FreeFallbackWorker(slots=1)
        with (
            patch.object(worker, "resolve_handler", return_value=AsyncMock()),
            patch.object(queue, "ack", AsyncMock(side_effect=ConnectionError("x"))),
        ):
            await pool.poll_once(redis)
            await asyncio.gather(*pool._running)
        assert not pool._slots.locked()
        assert await redis.llen(queue.INFLIGHT_KEY) == 1

    async def test_poll_once_acks_malformed_job(self) -> None:
        redis = FakeRedis()
        await redis.lpush(queue.QUEUE_KEY, "garbage")
        pool = worker.FreeFallbackWorker(slots=1)
        assert await pool.poll_once(redis) is True
        await asyncio.gather(*pool._running)
        assert await redis.llen(queue.INFLIGHT_KEY) == 0

    async def test_poll_once_releases_slot_on_redis_error(self) -> None:
        redis = MagicMock()
        redis.lmove = AsyncMock(side_effect=ConnectionError("down"))
        pool = worker.FreeFallbackWorker(slots=1)
        with pytest.raises(ConnectionError):
            await pool.poll_once(redis)
        assert not pool._slots.locked()

    async def test_slots_bound_concurrency(self) -> None:
        active = 0
        peak = 0

        async def handler(_uid: str) -> None:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1

        pool = worker.FreeFallbackWorker(slots=2)
        with patch.object(worker, "resolve_handler", return_value=handler):
            for i in range(6):
                pool.submit_local(
                    queue.FreeFallbackJob(capability=Capability.ocr, task_uid=str(i))
                )
            await asyncio.gather(*pool._running)
        assert peak == 2

    async def test_run_recovers_then_polls_and_backs_off(self) -> None:
        pool = worker.FreeFallbackWorker(slots=1, poll_interval=0, error_backoff=0)
        calls = 0

        async def poll_once(_redis: object) -> bool:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise ConnectionError("down")
            if calls == 2:
                return False
            raise asyncio.CancelledError

        redis = FakeRedis()
        with (
            patch.object(pool, "poll_once", poll_once),
            pytest.raises(asyncio.CancelledError),
        ):
            await pool.run(redis)
        assert calls == 3

    def test_get_worker_is_singleton(self) -> None:
        with patch.object(worker, "_worker", None):
            assert worker.get_worker() is worker.get_worker()

    async def test_lifespan_worker_skips_when_disabled_or_no_redis(self) -> None:
        with patch.object(worker, "get_redis") as get_redis:
            with _enabled(free_fallback_enabled=False):
                await worker.run_free_fallback_worker()
            get_redis.assert_not_called()
            get_redis.return_value = None
            with _enabled():
                await worker.run_free_fallback_worker()

    async def test_lifespan_worker_runs_pool(self) -> None:
        pool = MagicMock()
        pool.run = AsyncMock()
        redis = FakeRedis()
        with (
            _enabled(),
            patch.object(worker, "get_redis", return_value=redis),
            patch.object(worker, "get_worker", return_value=pool),
        ):
            await worker.run_free_fallback_worker()
        pool.run.assert_awaited_once_with(redis)
