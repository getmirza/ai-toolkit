"""States and titles the library hooks could not finish (``apps/library/heal.py``)."""

import uuid
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest

from apps.dictation import services as dictation_services
from apps.library import heal
from apps.library.models import Source
from apps.transcribe.models import TranscribeTask

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.fixture
async def clean(db: None) -> None:
    await Source.get_pymongo_collection().delete_many({})


async def make(
    status: str,
    *,
    state: str = "text_pending",
    title: str = "",
    age: timedelta = timedelta(hours=1),
    **extra: object,
) -> str:
    user = f"user-{uuid.uuid4().hex[:8]}"
    task = await TranscribeTask.create_item({
        "tenant_id": "tenant",
        "user_id": user,
        "file_url": "http://media:8000/api/media/v1/f/abc",
        "task_status": status,
        "workspace_id": "ws-1",
    })
    await TranscribeTask.get_pymongo_collection().update_one(
        {"uid": task.uid}, {"$set": {"result": "a text about a meeting"}}
    )
    source = await Source.create_item({
        "tenant_id": "tenant",
        "user_id": user,
        "library_id": "lib",
        "kind": "link",
        "origin": "telegram",
        "client_ref": f"ref-{uuid.uuid4().hex[:10]}",
        "title": title,
        "state": state,
        "task_refs": [{"kind": "transcribe", "uid": task.uid}],
    })
    then = datetime.now(UTC) - age
    await Source.get_pymongo_collection().update_one(
        {"uid": source.uid},
        {"$set": {"created_at": then, "updated_at": then, **extra}},
    )
    return source.uid


async def read(uid: str) -> dict:
    return await Source.get_pymongo_collection().find_one({"uid": uid})


@pytest.mark.parametrize(
    ("status", "state"),
    [("completed", "text_ready"), ("error", "failed"), ("processing", "text_pending")],
)
async def test_a_pending_source_takes_the_state_of_its_ended_job(
    clean: None, status: str, state: str
) -> None:
    uid = await make(status)
    await heal.settle_finished()
    assert (await read(uid))["state"] == state


async def test_a_source_that_just_changed_is_left_to_the_hook(clean: None) -> None:
    uid = await make("completed", age=timedelta(minutes=1))
    assert await heal.settle_finished() == 0
    assert (await read(uid))["state"] == "text_pending"


async def test_a_new_untitled_source_is_titled_once(
    clean: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    title = AsyncMock(return_value="Weekly meeting")
    monkeypatch.setattr(dictation_services, "file_title", title)
    uid = await make("completed", state="text_ready")

    assert await heal.title_new() == 1
    assert await heal.title_new() == 0

    assert (await read(uid))["title"] == "Weekly meeting"
    title.assert_awaited_once()
    assert title.await_args.kwargs["workspace_id"] == "ws-1"


async def test_a_title_that_could_not_be_made_is_not_asked_again(
    clean: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    title = AsyncMock(return_value=None)
    monkeypatch.setattr(dictation_services, "file_title", title)
    await make("completed", state="text_ready")
    await heal.title_new()
    await heal.title_new()
    title.assert_awaited_once()


async def test_titled_old_and_imported_sources_are_never_charged(
    clean: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    title = AsyncMock(return_value="x")
    monkeypatch.setattr(dictation_services, "file_title", title)
    await make("completed", state="text_ready", title="Mine")
    await make("completed", state="text_ready", age=timedelta(days=3))
    await make("completed", state="text_ready", backfill_run="run-1")
    assert await heal.title_new() == 0
    title.assert_not_awaited()


async def test_a_source_of_the_app_is_left_to_the_app(
    clean: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    title = AsyncMock(return_value="x")
    monkeypatch.setattr(dictation_services, "file_title", title)
    await make("completed", state="text_ready", origin="app")
    assert await heal.title_new() == 0
    title.assert_not_awaited()
