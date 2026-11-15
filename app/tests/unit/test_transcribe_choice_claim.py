"""
One winner for the free-tier answer, checked against the database.

Two taps (or a «تأیید» and a «رد») load the same parked task and race. The
claim is one conditional write on fallback_state == "needs_choice", so the
free route runs once and the other answer is refused or repeated.

A claim never stays in "choosing": a failed route puts the question back, a
claim left behind by a crash is reset, and an unanswered question is declined.
"""

import asyncio
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from fastapi_mongo_base.core.exceptions import BaseHTTPException

from apps.transcribe import reconciler, services
from apps.transcribe.models import TranscribeTask
from utils.free_fallback import RouteResult

URL = "https://example.com/meeting.mp3"


@pytest.fixture
def owner():
    return {"tenant_id": "tenant", "user_id": str(uuid4()), "workspace_id": "ws"}


@pytest.fixture(autouse=True)
def signals(monkeypatch):
    monkeypatch.setattr(TranscribeTask, "emit_signals", AsyncMock())


async def _parked(owner, **fields) -> str:
    """Create a task waiting for the user's answer; return its uid."""
    task = await TranscribeTask.create_item({**owner, "file_url": URL})
    await TranscribeTask.get_pymongo_collection().update_one(
        {"uid": task.uid},
        {"$set": {"fallback_state": "needs_choice", "task_status": "init", **fields}},
    )
    return task.uid


async def _load(uid: str) -> TranscribeTask:
    return await TranscribeTask.find_one({"uid": uid})


async def _stored(uid: str) -> dict:
    return await TranscribeTask.get_pymongo_collection().find_one({"uid": uid})


async def _stored_state(uid: str) -> str | None:
    return (await _stored(uid)).get("fallback_state")


def _release():
    return patch.object(
        services.conditions,
        "get_conditions",
        return_value=MagicMock(release_condition=AsyncMock()),
    )


@pytest.mark.unit
async def test_double_free_tap_routes_once(db, owner) -> None:
    uid = await _parked(owner)
    first, second = await _load(uid), await _load(uid)
    route = AsyncMock(return_value=RouteResult.queued)
    with patch.object(services.free_fallback, "route_task", route), _release():
        results = await asyncio.gather(
            services.choose_free_fallback(first, "free"),
            services.choose_free_fallback(second, "free"),
            return_exceptions=True,
        )
    assert route.await_count == 1
    assert not any(isinstance(r, Exception) for r in results)


@pytest.mark.unit
async def test_free_and_decline_race_has_one_winner(db, owner) -> None:
    uid = await _parked(owner)
    free_task, decline_task = await _load(uid), await _load(uid)
    route = AsyncMock(return_value=RouteResult.queued)
    save_error = AsyncMock(side_effect=lambda t, *_a, **_k: t)
    with (
        patch.object(services.free_fallback, "route_task", route),
        patch.object(services, "save_error", save_error),
        _release(),
    ):
        results = await asyncio.gather(
            services.choose_free_fallback(free_task, "free"),
            services.choose_free_fallback(decline_task, "decline"),
            return_exceptions=True,
        )

    conflicts = [r for r in results if isinstance(r, BaseHTTPException)]
    assert len(conflicts) == 1
    assert conflicts[0].status_code == 409
    state = await _stored_state(uid)
    if route.await_count == 1:
        assert state in {"choosing", "queued"}
        save_error.assert_not_awaited()
    else:
        assert state == "declined"
        save_error.assert_awaited_once()


@pytest.mark.unit
async def test_decline_then_free_is_refused_in_the_database(db, owner) -> None:
    uid = await _parked(owner)
    save_error = AsyncMock(side_effect=lambda t, *_a, **_k: t)
    route = AsyncMock(return_value=RouteResult.queued)
    with (
        patch.object(services, "save_error", save_error),
        patch.object(services.free_fallback, "route_task", route),
    ):
        await services.choose_free_fallback(await _load(uid), "decline")
        with pytest.raises(BaseHTTPException) as exc:
            await services.choose_free_fallback(await _load(uid), "free")
    assert exc.value.status_code == 409
    route.assert_not_awaited()
    assert await _stored_state(uid) == "declined"


# --- A failed route never leaves the claim behind -------------------------


@pytest.mark.unit
async def test_failed_route_puts_the_question_back_and_a_retap_works(db, owner) -> None:
    """(a) Exception after the claim: 5xx to the bot, question back, re-tap works."""
    uid = await _parked(owner)
    failing = AsyncMock(side_effect=RuntimeError("redis down"))
    with (
        patch.object(services.free_fallback, "route_task", failing),
        _release(),
        pytest.raises(BaseHTTPException) as exc,
    ):
        await services.choose_free_fallback(await _load(uid), "free")
    assert exc.value.status_code == 503
    assert await _stored_state(uid) == "needs_choice"

    retry = AsyncMock(return_value=RouteResult.queued)
    with patch.object(services.free_fallback, "route_task", retry), _release():
        await services.choose_free_fallback(await _load(uid), "free")
    retry.assert_awaited_once()


# --- Recovery of claims left behind by a crash, and of unanswered questions --


@pytest.mark.unit
async def test_claim_left_behind_by_a_crash_is_reset_to_the_question(
    db, owner, caplog
) -> None:
    """(b) A choosing claim older than the claim timeout goes back to needs_choice."""
    old = datetime.now(UTC) - timedelta(minutes=10)
    uid = await _parked(owner, fallback_state="choosing", fallback_choice_at=old)
    with caplog.at_level("WARNING"):
        counts = await reconciler.settle_parked_choices()
    assert await _stored_state(uid) == "needs_choice"
    assert counts["choice_recovered"] == 1
    assert "free_fallback.choice_recovered" in caplog.text


@pytest.mark.unit
async def test_fresh_claim_is_left_alone(db, owner) -> None:
    fresh = datetime.now(UTC) - timedelta(seconds=10)
    uid = await _parked(owner, fallback_state="choosing", fallback_choice_at=fresh)
    await reconciler.settle_parked_choices()
    assert await _stored_state(uid) == "choosing"


@pytest.mark.unit
async def test_unanswered_question_is_declined_after_the_ttl(db, owner) -> None:
    """Bot gone: a question nobody answered in the TTL is declined, not waiting forever."""
    asked = datetime.now(UTC) - timedelta(hours=7)
    uid = await _parked(owner, fallback_asked_at=asked)
    save_error = AsyncMock(side_effect=lambda t, *_a, **_k: t)
    with patch.object(reconciler.services, "save_error", save_error):
        counts = await reconciler.settle_parked_choices()
    assert await _stored_state(uid) == "declined"
    assert counts["choice_expired"] == 1
    save_error.assert_awaited_once()
    assert save_error.await_args.args[1] == "free_choice_declined"


@pytest.mark.unit
async def test_recent_question_is_not_expired(db, owner) -> None:
    asked = datetime.now(UTC) - timedelta(hours=1)
    uid = await _parked(owner, fallback_asked_at=asked)
    await reconciler.settle_parked_choices()
    assert await _stored_state(uid) == "needs_choice"


@pytest.mark.unit
async def test_periodic_reconciler_runs_the_parked_choice_recovery() -> None:
    """The existing periodic loop also settles parked choices."""
    from apps.transcribe import reconciler as module

    with (
        patch.object(module.Settings, "transcribe_reconcile_enabled", True),
        patch.object(module, "wait_for_shutdown", AsyncMock(side_effect=[False, True])),
        patch.object(module, "reconcile_once", AsyncMock(return_value={})),
        patch.object(
            module, "settle_parked_choices", AsyncMock(return_value={})
        ) as settle,
        patch.object(module.diarizer, "settle_abandoned", AsyncMock(return_value=0)),
        patch.object(
            module.realtime, "settle_pending_audio", AsyncMock(return_value=0)
        ),
    ):
        await module.run_transcribe_reconciler()
    settle.assert_awaited_once()


@pytest.mark.unit
async def test_claim_time_survives_the_route_save(db, owner) -> None:
    """A full task save by the free route must not erase the claim time."""
    uid = await _parked(owner)

    async def route_saves_task(task, _capability):
        # route_task persists the whole in-memory task before admitting it.
        await task.save()
        return RouteResult.queued

    with (
        patch.object(services.free_fallback, "route_task", route_saves_task),
        _release(),
    ):
        await services.choose_free_fallback(await _load(uid), "free")
    stored = await _stored(uid)
    assert stored["fallback_state"] == "choosing"
    assert stored.get("fallback_choice_at") is not None
