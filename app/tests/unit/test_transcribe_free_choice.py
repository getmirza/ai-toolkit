"""
Ask before the free tier: an opted-in (bot) transcription waits for the user.

Today an unfunded transcription is moved to the free queue at once. A caller
that sets ``ask_before_free_fallback`` must instead stop the task in
``needs_choice`` before any processing, and run the free tier only after the
user chooses it. Callers that do not opt in keep the automatic behaviour.
"""

from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.transcribe import services
from apps.transcribe.schemas import TranscribeTaskSchemaCreate
from utils.free_fallback import Capability, RouteResult

NO_CREDIT = Decimal(0)
PLENTY = Decimal(10_000_000)


def _task(*, ask: bool = False, state: str | None = None, is_free: bool = False):
    task = MagicMock()
    task.uid = "t-ask-1"
    task.user_id = "u-1"
    task.workspace_id = None
    task.provider = "soniox"
    task.file_url = "https://example.com/meeting.mp3"
    task.audio_duration = 3600.0
    task.meta_data = {}
    task.processing_phase = None
    task.task_status = TaskStatusEnum.init
    task.ask_before_free_fallback = ask
    task.fallback_state = state
    task.fallback_denied = False
    task.is_free_fallback = is_free
    task.update_and_emit = AsyncMock()
    task.save_report = AsyncMock()
    return task


def _patched_process(quota: Decimal, route: RouteResult = RouteResult.queued):
    """Patch everything after the quota check so the test sees only the branch."""
    conditions = MagicMock()
    conditions.release_condition = AsyncMock()
    return (
        patch.object(services.finance, "check_quota", AsyncMock(return_value=quota)),
        patch.object(
            services.free_fallback,
            "route_task",
            AsyncMock(return_value=route),
        ),
        patch.object(services, "_prepare_video_audio", AsyncMock()),
        patch.object(
            services, "run_on_soniox", AsyncMock(side_effect=lambda t, **_: t)
        ),
        patch.object(
            services, "save_error", AsyncMock(side_effect=lambda t, *_a, **_k: t)
        ),
        patch.object(services.conditions, "get_conditions", return_value=conditions),
    )


@pytest.mark.unit
class TestOptInHoldsUnfundedTask:
    """Opted-in bot task: short credit stops the task before any processing."""

    async def test_short_credit_waits_for_choice_and_runs_nothing(self) -> None:
        """Precondition: the free tier is enabled for this server (see is_offered)."""
        task = _task(ask=True)
        quota, route, prep, soniox, save_error, conds = _patched_process(NO_CREDIT)
        with (
            quota,
            route as route_mock,
            prep,
            soniox as soniox_mock,
            save_error as err,
            conds,
            patch("utils.free_fallback.routing.is_enabled", return_value=True),
        ):
            result = await services.process_transcribe(task)

        route_mock.assert_not_awaited()
        soniox_mock.assert_not_awaited()
        err.assert_not_awaited()
        assert result is task
        assert task.fallback_state == "needs_choice"
        assert task.task_status == TaskStatusEnum.init
        assert task.fallback_choice_amount is not None
        assert task.fallback_choice_amount > 0
        assert task.fallback_choice_balance == pytest.approx(0.0)

    async def test_hold_logs_a_structured_event(self, caplog) -> None:
        task = _task(ask=True)
        quota, route, prep, soniox, save_error, conds = _patched_process(NO_CREDIT)
        with (
            quota,
            route,
            prep,
            soniox,
            save_error,
            conds,
            patch("utils.free_fallback.routing.is_enabled", return_value=True),
            caplog.at_level("INFO"),
        ):
            await services.process_transcribe(task)
        assert "free_fallback.choice_asked" in caplog.text
        assert f"task={task.uid}" in caplog.text

    async def test_enough_credit_processes_without_a_question(self) -> None:
        task = _task(ask=True)
        quota, route, prep, soniox, save_error, conds = _patched_process(PLENTY)
        with quota, route as route_mock, prep, soniox as soniox_mock, save_error, conds:
            await services.process_transcribe(task)

        route_mock.assert_not_awaited()
        soniox_mock.assert_awaited_once()
        assert task.fallback_state is None

    async def test_old_client_without_flag_still_falls_back_automatically(self) -> None:
        """Backward compatibility: callers that do not opt in keep today's path."""
        task = _task(ask=False)
        quota, route, prep, soniox, save_error, conds = _patched_process(NO_CREDIT)
        with quota, route as route_mock, prep, soniox as soniox_mock, save_error, conds:
            await services.process_transcribe(task)

        route_mock.assert_awaited_once()
        assert route_mock.await_args.args[1] is Capability.stt
        soniox_mock.assert_not_awaited()


@pytest.mark.unit
def _claim(*, won: bool, stored: dict | None = None):
    """Simulate the database claim: whether this tap won, and the stored state."""
    return (
        patch.object(services, "_claim_choice", AsyncMock(return_value=won)),
        patch.object(services, "_stored_choice_state", AsyncMock(return_value=stored)),
    )


class TestChooseFreeFallback:
    """The user's tap on the question: run free once, or decline."""

    async def test_free_choice_routes_to_free_tier_once(self) -> None:
        task = _task(state="needs_choice")
        route = AsyncMock(return_value=RouteResult.queued)
        conds = MagicMock(release_condition=AsyncMock())
        claim, stored = _claim(won=True)
        with (
            claim,
            stored,
            patch.object(services.free_fallback, "route_task", route),
            patch.object(services.conditions, "get_conditions", return_value=conds),
            patch.object(services.finance, "meter_cost", AsyncMock()) as meter,
        ):
            result = await services.choose_free_fallback(task, "free")

        assert result is task
        route.assert_awaited_once()
        assert route.await_args.args[1] is Capability.stt
        meter.assert_not_awaited()  # free tier is never charged

    async def test_repeated_free_tap_does_not_route_twice(self) -> None:
        task = _task(state="queued", is_free=True)
        route = AsyncMock(return_value=RouteResult.queued)
        claim, stored = _claim(
            won=False, stored={"fallback_state": "queued", "is_free_fallback": True}
        )
        with claim, stored, patch.object(services.free_fallback, "route_task", route):
            result = await services.choose_free_fallback(task, "free")
        assert result is task
        route.assert_not_awaited()

    async def test_free_tap_while_first_tap_is_routing_returns_without_routing(
        self,
    ) -> None:
        task = _task(state="needs_choice")
        route = AsyncMock()
        claim, stored = _claim(won=False, stored={"fallback_state": "choosing"})
        with claim, stored, patch.object(services.free_fallback, "route_task", route):
            result = await services.choose_free_fallback(task, "free")
        assert result is task
        route.assert_not_awaited()

    async def test_free_choice_disabled_keeps_quota_error(self) -> None:
        task = _task(state="needs_choice")
        conds = MagicMock(release_condition=AsyncMock())
        claim, stored = _claim(won=True)
        with (
            claim,
            stored,
            patch.object(
                services.free_fallback,
                "route_task",
                AsyncMock(return_value=RouteResult.disabled),
            ),
            patch.object(services.conditions, "get_conditions", return_value=conds),
            patch.object(services, "save_error", AsyncMock()) as save_error,
        ):
            await services.choose_free_fallback(task, "free")
        save_error.assert_awaited_once_with(task, "insufficient_quota")
        assert task.fallback_state == "failed"

    async def test_decline_processes_nothing_and_is_terminal(self) -> None:
        task = _task(state="needs_choice")
        route = AsyncMock()
        save_error = AsyncMock(side_effect=lambda t, *_a, **_k: t)
        claim, stored = _claim(won=True)
        with (
            claim,
            stored,
            patch.object(services.free_fallback, "route_task", route),
            patch.object(services, "save_error", save_error),
        ):
            await services.choose_free_fallback(task, "decline")
        route.assert_not_awaited()
        assert task.fallback_state == "declined"
        save_error.assert_awaited_once_with(task, "free_choice_declined")

    async def test_repeated_decline_is_idempotent(self) -> None:
        task = _task(state="declined")
        route = AsyncMock()
        claim, stored = _claim(won=False, stored={"fallback_state": "declined"})
        with claim, stored, patch.object(services.free_fallback, "route_task", route):
            result = await services.choose_free_fallback(task, "decline")
        assert result is task
        route.assert_not_awaited()

    async def test_free_after_decline_is_a_conflict(self) -> None:
        task = _task(state="declined")
        claim, stored = _claim(won=False, stored={"fallback_state": "declined"})
        with claim, stored, pytest.raises(BaseHTTPException) as exc:
            await services.choose_free_fallback(task, "free")
        assert exc.value.status_code == 409

    async def test_decline_after_free_is_a_conflict(self) -> None:
        task = _task(state="queued", is_free=True)
        claim, stored = _claim(
            won=False, stored={"fallback_state": "queued", "is_free_fallback": True}
        )
        with claim, stored, pytest.raises(BaseHTTPException) as exc:
            await services.choose_free_fallback(task, "decline")
        assert exc.value.status_code == 409

    async def test_choice_on_task_not_awaiting_one_is_a_conflict(self) -> None:
        """A paid or finished task has no question open; nothing may change."""
        task = _task(state=None)
        route = AsyncMock()
        claim, stored = _claim(won=False, stored={"fallback_state": None})
        with (
            claim,
            stored,
            patch.object(services.free_fallback, "route_task", route),
            pytest.raises(BaseHTTPException) as exc,
        ):
            await services.choose_free_fallback(task, "free")
        assert exc.value.status_code == 409
        route.assert_not_awaited()

    async def test_free_choice_logs_the_decision(self, caplog) -> None:
        task = _task(state="needs_choice")
        conds = MagicMock(release_condition=AsyncMock())
        claim, stored = _claim(won=True)
        with (
            claim,
            stored,
            patch.object(
                services.free_fallback,
                "route_task",
                AsyncMock(return_value=RouteResult.queued),
            ),
            patch.object(services.conditions, "get_conditions", return_value=conds),
            caplog.at_level("INFO"),
        ):
            await services.choose_free_fallback(task, "free")
        assert "free_fallback.choice_made" in caplog.text
        assert "choice=free" in caplog.text


@pytest.mark.unit
class TestQuestionOnlyWhenFreeRouteRuns:
    """Never ask about a free route that the caller cannot get."""

    async def test_denied_caller_keeps_the_quota_error(self) -> None:
        task = _task(ask=True)
        task.fallback_denied = True
        quota, route, prep, soniox, save_error, conds = _patched_process(
            NO_CREDIT, route=RouteResult.disabled
        )
        with quota, route as route_mock, prep, soniox, save_error as err, conds:
            await services.process_transcribe(task)
        assert task.fallback_state is None
        route_mock.assert_awaited_once()
        err.assert_awaited_once_with(task, "insufficient_quota")

    async def test_free_tier_disabled_keeps_the_quota_error(self) -> None:
        task = _task(ask=True)
        quota, route, prep, soniox, save_error, conds = _patched_process(
            NO_CREDIT, route=RouteResult.disabled
        )
        with (
            quota,
            route as route_mock,
            prep,
            soniox,
            save_error as err,
            conds,
            patch("utils.free_fallback.routing.is_enabled", return_value=False),
        ):
            await services.process_transcribe(task)
        assert task.fallback_state is None
        err.assert_awaited_once_with(task, "insufficient_quota")
        route_mock.assert_awaited_once()


@pytest.mark.unit
class TestTopUpThenResend:
    """After a top-up the user sends the file again: a new task runs paid."""

    async def test_resent_task_with_credit_uses_paid_route(self) -> None:
        declined = _task(ask=True, state="declined")
        fresh = _task(ask=True)
        fresh.uid = "t-ask-2"
        quota, route, prep, soniox, save_error, conds = _patched_process(PLENTY)
        with quota, route as route_mock, prep, soniox as soniox_mock, save_error, conds:
            await services.process_transcribe(fresh)
        assert declined.fallback_state == "declined"
        route_mock.assert_not_awaited()
        soniox_mock.assert_awaited_once()


@pytest.mark.unit
class TestCreateSchema:
    def test_flag_defaults_to_false_for_old_clients(self) -> None:
        data = TranscribeTaskSchemaCreate(file_url="https://example.com/a.mp3")
        assert data.ask_before_free_fallback is False

    def test_bot_can_opt_in(self) -> None:
        data = TranscribeTaskSchemaCreate(
            file_url="https://example.com/a.mp3", ask_before_free_fallback=True
        )
        assert data.ask_before_free_fallback is True


@pytest.mark.unit
class TestRoute:
    def test_choice_endpoint_is_registered(self) -> None:
        from apps.transcribe.routes import TranscribeRouter

        paths = {
            (route.path, tuple(sorted(route.methods or [])))
            for route in TranscribeRouter().router.routes
            if hasattr(route, "methods")
        }
        assert ("/transcribes/{uid}/free-fallback-choice", ("POST",)) in paths
