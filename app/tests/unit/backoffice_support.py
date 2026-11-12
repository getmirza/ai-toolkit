"""Shared helpers for the back-office tests: fake callers and seeded rows."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import pytest
from usso import UserData

from apps.backoffice import access
from apps.transcribe.models import TranscribeTask
from server.server import app as fastapi_app

ADMIN_SCOPE = "admin:ai/*"
READ_SCOPE = "read:ai/backoffice"
UPDATE_SCOPE = "update:ai/backoffice"
_seeded: list[tuple[str, dict[str, Any]]] = []


def new_user() -> str:
    """Return a user id that the cleanup fixture removes after the test."""
    return f"bo-{uuid4().hex[:12]}"


@contextmanager
def as_caller(user: UserData) -> Iterator[None]:
    """Replace USSO authentication with a fixed caller for the requests inside."""
    fastapi_app.dependency_overrides[access.auth] = lambda: user
    try:
        yield
    finally:
        fastapi_app.dependency_overrides.pop(access.auth, None)


def human(*scopes: str) -> UserData:
    """Return a person signed in with a JWT, holding the given scopes."""
    return UserData(
        sub=f"bo-admin-{uuid4().hex[:6]}", tenant_id="t", scopes=list(scopes)
    )


def api_key(*scopes: str) -> UserData:
    """Return a service API key, as mirza-bot uses."""
    return UserData(
        sub="bo-mirza-bot", tenant_id="t", scopes=list(scopes), sub_type="api_key"
    )


def db() -> Any:
    """Return the ai-toolkit database that the app under test uses."""
    return TranscribeTask.get_pymongo_collection().database


def hours_ago(hours: float) -> datetime:
    """Return a UTC timestamp in the past, without sub-second noise."""
    return (datetime.now(UTC) - timedelta(hours=hours)).replace(microsecond=0)


async def _insert(collection: str, doc: dict[str, Any]) -> None:
    await db()[collection].insert_one(doc)
    _seeded.append((collection, doc))


async def seed_task(
    collection: str,
    user_id: str,
    status: str = "completed",
    created: datetime | None = None,
    **extra: Any,
) -> str:
    """Insert one task row shaped like production; returns its uid."""
    uid = str(uuid4())
    doc: dict[str, Any] = {
        "uid": uid,
        "user_id": user_id,
        "tenant_id": "t",
        "task_status": status,
        "created_at": created or hours_ago(1),
        "is_deleted": False,
        "meta_data": {"platform": "telegram", "client": "bot"},
    }
    doc.update(extra)
    await _insert(collection, doc)
    return uid


async def seed_charge(task_uid: str, amount: float, *, refunded: bool = False) -> None:
    """Insert a refund-ledger row for one task, as production writes it."""
    doc = {
        "_id": str(uuid4()),
        "task_uid": task_uid,
        "service": "transcribe",
        "amount": amount,
        "created_at": hours_ago(1),
        "kept": not refunded,
        "refunded_at": hours_ago(0.5) if refunded else None,
    }
    await _insert("task_charges", doc)


async def seed_insight(user_id: str, **extra: Any) -> None:
    """Insert a Mirza operational event carrying the user's identity fields."""
    doc: dict[str, Any] = {
        "uid": str(uuid4()),
        "user_id": user_id,
        "tenant_id": "t",
        "event_type": "job_received",
        "channel": "telegram",
        "occurred_at": hours_ago(2),
        "is_deleted": False,
    }
    doc.update(extra)
    await _insert("InsightEvent", doc)


@pytest.fixture
async def cleanup() -> AsyncGenerator[None]:
    """Delete every row the test seeded or wrote through the API."""
    yield
    for collection, doc in _seeded:
        await db()[collection].delete_one({"_id": doc["_id"]})
    _seeded.clear()
    await db()["backoffice_audit"].delete_many({"admin_user_id": {"$regex": "^bo-"}})
    await db()["backoffice_task_notes"].delete_many({
        "admin_user_id": {"$regex": "^bo-"}
    })
