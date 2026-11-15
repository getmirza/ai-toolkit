"""
One winner for the free-tier answer, checked against the database.

Two taps (or a «تأیید» and a «رد») load the same parked task and race. The
claim is one conditional write on fallback_state == "needs_choice", so the
free route runs once and the other answer is refused or repeated.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from fastapi_mongo_base.core.exceptions import BaseHTTPException

from apps.transcribe import services
from apps.transcribe.models import TranscribeTask
from utils.free_fallback import RouteResult

URL = "https://example.com/meeting.mp3"


@pytest.fixture
def owner():
    return {"tenant_id": "tenant", "user_id": str(uuid4()), "workspace_id": "ws"}


@pytest.fixture(autouse=True)
def signals(monkeypatch):
    monkeypatch.setattr(TranscribeTask, "emit_signals", AsyncMock())


async def _parked(owner) -> str:
    """Create a task waiting for the user's answer; return its uid."""
    task = await TranscribeTask.create_item({**owner, "file_url": URL})
    await TranscribeTask.get_pymongo_collection().update_one(
        {"uid": task.uid},
        {"$set": {"fallback_state": "needs_choice", "task_status": "init"}},
    )
    return task.uid


async def _load(uid: str) -> TranscribeTask:
    return await TranscribeTask.find_one({"uid": uid})


async def _stored_state(uid: str) -> str | None:
    doc = await TranscribeTask.get_pymongo_collection().find_one({"uid": uid})
    return doc.get("fallback_state")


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
