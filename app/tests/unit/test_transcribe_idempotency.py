"""
A repeated create with one Idempotency-Key returns the first task and bills nothing.

The caller (mirza-core) sends one stable key per job. When its first create timed out
or its worker died before it saved the task id, it sends the same create again; that
must not make a second task, so the user is never charged twice for one file.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi import Response
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from pymongo.errors import DuplicateKeyError

from apps.transcribe.models import TranscribeTask
from apps.transcribe.routes import TranscribeRouter
from utils import content_cache, task_routes

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("db")]

FILE = "https://example.com/meeting.ogg"


class FakeRequest:
    def __init__(self, key: str | None = None):
        self.headers = {} if key is None else {"Idempotency-Key": key}
        self.state = SimpleNamespace()


class Background:
    def __init__(self):
        self.started: list[object] = []

    def add_task(self, func, *args, **kwargs):
        self.started.append(func)


@pytest.fixture
def owner(monkeypatch):
    who = {"tenant_id": "tenant", "user_id": str(uuid4())}
    monkeypatch.setattr(task_routes.auth, "authorize_create_on_behalf", AsyncMock())
    monkeypatch.setattr(task_routes.auth, "request_client", lambda *_a: "test")
    monkeypatch.setattr(task_routes, "require_tenant_id", lambda _u: who["tenant_id"])
    monkeypatch.setattr(task_routes, "require_user_id", lambda _u: who["user_id"])
    monkeypatch.setattr(
        content_cache, "reuse_or_register", AsyncMock(return_value=False)
    )
    monkeypatch.setattr(TranscribeTask, "emit_signals", AsyncMock())
    return who


def _router():
    return SimpleNamespace(
        model=TranscribeTask, get_user=AsyncMock(return_value=object())
    )


def _data(file_url: str = FILE, user_id: str | None = None):
    body = {"file_url": file_url, "meta_data": {"case_id": "c1"}}
    if user_id:
        body["user_id"] = user_id
    return SimpleNamespace(
        user_id=user_id,
        workspace_id=None,
        model_dump=lambda exclude_none=True: dict(body),
    )


async def _create(key, background, data=None):
    return await task_routes.create_and_start_task(
        _router(), FakeRequest(key), data or _data(), background
    )


async def _count(owner) -> int:
    return await TranscribeTask.find({"user_id": owner["user_id"]}).count()


async def test_same_key_twice_returns_the_first_task_and_starts_it_once(owner):
    background = Background()
    first = await _create("case:c1:transcribe", background)
    second_request = FakeRequest("case:c1:transcribe")
    second = await task_routes.create_and_start_task(
        _router(), second_request, _data(), background
    )

    assert second.uid == first.uid
    assert await _count(owner) == 1
    assert len(background.started) == 1  # only the first one is processed (and billed)
    assert second_request.state.idempotent_replay is True


async def test_without_a_key_every_create_is_a_new_task(owner):
    background = Background()
    first = await _create(None, background)
    second = await _create(None, background)

    assert first.uid != second.uid
    assert await _count(owner) == 2
    assert first.idempotency_key is None


async def test_same_key_for_a_different_file_is_refused(owner):
    await _create("case:c1:transcribe", Background())
    with pytest.raises(BaseHTTPException) as refused:
        await _create(
            "case:c1:transcribe", Background(), _data("https://example.com/other.ogg")
        )

    assert refused.value.status_code == 409
    assert await _count(owner) == 1


async def test_a_malformed_key_is_refused_before_anything_is_made(owner):
    with pytest.raises(BaseHTTPException) as refused:
        await _create("has spaces and ;", Background())

    assert refused.value.status_code == 400
    assert await _count(owner) == 0


async def test_the_key_belongs_to_one_user(owner, monkeypatch):
    first = await _create("case:c1:transcribe", Background())
    other_user = str(uuid4())
    monkeypatch.setattr(task_routes, "require_user_id", lambda _u: other_user)
    second = await _create("case:c1:transcribe", Background())

    assert second.uid != first.uid
    assert second.user_id == other_user


async def test_a_race_lost_on_the_unique_index_returns_the_winner(owner, monkeypatch):
    """Both creates passed the lookup; the database let one insert through."""
    winner = await _create("case:c1:transcribe", Background())
    real_find = task_routes._earlier_task
    lookups = {"n": 0}

    async def find_after_the_lookup(*args):
        lookups["n"] += 1
        return None if lookups["n"] == 1 else await real_find(*args)

    async def insert_loses(_values):
        raise DuplicateKeyError("E11000")

    monkeypatch.setattr(task_routes, "_earlier_task", find_after_the_lookup)
    monkeypatch.setattr(TranscribeTask, "create_item", insert_loses)
    background = Background()
    loser = await _create("case:c1:transcribe", background)

    assert loser.uid == winner.uid
    assert background.started == []


def test_the_database_keeps_one_task_per_key():
    indexes = [i.document for i in TranscribeTask.Settings.indexes]
    guard = next(i for i in indexes if i["name"] == "one_task_per_idempotency_key")

    assert guard["unique"] is True
    assert guard["sparse"] is True  # tasks without a key stay out of it
    assert list(guard["key"]) == ["idempotency_key"]


def test_the_model_is_still_set_up_at_startup():
    """Its own Settings must not inherit the base's abstract flag."""
    from fastapi_mongo_base.db.mongo import discover_beanie_document_models

    assert TranscribeTask in discover_beanie_document_models()
    assert TranscribeTask.get_collection_name() == "TranscribeTask"


def test_the_stored_key_is_scoped_to_tenant_and_user():
    same = task_routes.scoped_key("t", "u1", "k")
    assert same == task_routes.scoped_key("t", "u1", "k")
    assert same != task_routes.scoped_key("t", "u2", "k")
    assert same != task_routes.scoped_key("t2", "u1", "k")


async def test_the_route_answers_a_repeat_with_200_and_skips_the_library(
    owner, monkeypatch
):
    from apps.transcribe import routes

    attach = AsyncMock()
    monkeypatch.setattr(routes.library_hooks, "attach_task", attach)
    monkeypatch.setattr(routes.eta, "attach", AsyncMock())
    router = TranscribeRouter()
    monkeypatch.setattr(router, "get_user", AsyncMock(return_value=object()))
    data = routes.TranscribeTaskSchemaCreate(file_url=FILE)

    first = await router.create_transcribe_item(
        FakeRequest("k1"), data, Background(), response=Response()
    )
    repeat_response = Response()
    repeat = await router.create_transcribe_item(
        FakeRequest("k1"), data, Background(), response=repeat_response
    )

    assert repeat.uid == first.uid
    assert repeat_response.status_code == 200
    assert repeat_response.headers["Idempotent-Replayed"] == "true"
    assert attach.await_count == 1


async def _age(task, seconds: int) -> None:
    from datetime import UTC, datetime, timedelta

    await TranscribeTask.get_pymongo_collection().update_one(
        {"uid": task.uid},
        {"$set": {"created_at": datetime.now(UTC) - timedelta(seconds=seconds)}},
    )


@pytest.fixture
def queue_on(monkeypatch):
    from server.config import Settings

    monkeypatch.setattr(Settings, "transcribe_queue_enabled", True)


async def _never_started(**kwargs) -> int:
    from apps.transcribe import reconciler

    return await reconciler.start_never_started(**kwargs)


@pytest.fixture
def starts(monkeypatch):
    """Count start_processing calls made by the reconciler."""
    calls: list[str] = []

    async def start(self, **_kwargs):
        calls.append(self.uid)
        self.task_status = "init"
        await self.save()

    monkeypatch.setattr(TranscribeTask, "start_processing", start)
    return calls


@pytest.mark.usefixtures("queue_on")
async def test_a_resend_returns_the_draft_and_the_reconciler_starts_it_once(
    owner, starts
):
    """The first create made the task and died before starting it; core resent at once."""
    first = await _create("k-dead", Background())  # its background start never runs
    resend = Background()
    again = await _create("k-dead", resend)
    assert again.uid == first.uid
    assert resend.started == []  # a replay never starts anything itself

    await _age(first, 600)
    await _never_started()
    await _never_started()  # started once, then it is no longer a draft
    assert starts.count(first.uid) == 1
    assert (await TranscribeTask.find_one({"uid": first.uid})).task_status == "init"


@pytest.mark.usefixtures("queue_on")
async def test_a_young_draft_is_left_to_its_own_create(owner, starts):
    first = await _create("k-fresh", Background())
    await _age(first, 120)  # a slow first start, not a dead one

    await _never_started()
    assert first.uid not in starts


async def test_without_the_queue_a_draft_is_never_restarted(owner, starts, monkeypatch):
    from server.config import Settings

    monkeypatch.setattr(Settings, "transcribe_queue_enabled", False)
    first = await _create("k-noqueue", Background())
    await _age(first, 600)

    assert await _never_started() == 0
    assert first.uid not in starts


@pytest.mark.usefixtures("queue_on")
async def test_keyless_and_started_tasks_are_left_alone(owner, starts):
    keyless = await _create(None, Background())
    started = await _create("k-started", Background())
    await TranscribeTask.get_pymongo_collection().update_one(
        {"uid": started.uid}, {"$set": {"task_status": "init"}}
    )
    await _age(keyless, 600)
    await _age(started, 600)

    await _never_started()
    assert keyless.uid not in starts
    assert started.uid not in starts


@pytest.mark.usefixtures("queue_on")
async def test_a_failed_start_is_tried_again_on_the_next_pass(owner, monkeypatch):
    first = await _create("k-flaky", Background())
    await _age(first, 600)
    attempts = {"n": 0}

    async def flaky(self, **_kwargs):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("queue down")  # ruff: ignore[raise-vanilla-args]
        self.task_status = "init"
        await self.save()

    async def start(self, **kwargs):
        if self.uid == first.uid:
            return await flaky(self, **kwargs)
        self.task_status = "init"  # leftovers of other tests
        await self.save()

    monkeypatch.setattr(TranscribeTask, "start_processing", start)
    await _never_started()
    await _never_started()
    assert attempts["n"] == 2
    assert (await TranscribeTask.find_one({"uid": first.uid})).task_status == "init"


async def test_only_the_file_decides_if_a_resend_is_the_same_request(owner):
    """Fields resolved per deploy (model name, lane) must not turn a resend into a 409."""
    first = await _create("k-file", Background())
    body = {"file_url": FILE, "model": "another-tier", "meta_data": {"case_id": "c1"}}
    changed = SimpleNamespace(
        user_id=None, workspace_id=None, model_dump=lambda exclude_none=True: dict(body)
    )
    again = await _create("k-file", Background(), changed)

    assert again.uid == first.uid
