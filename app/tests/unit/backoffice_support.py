"""Shared helpers for the back-office tests: fake callers and seeded rows."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import httpx
import pytest
from usso import UserData

from apps.backoffice import access
from apps.transcribe.models import TranscribeTask
from server.server import app as fastapi_app

SAAS_DOWN = "saas down"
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


TENANT = "bo-tenant"


def human(*scopes: str) -> UserData:
    """Return a person signed in with a JWT access token, holding the scopes."""
    return UserData(
        sub=f"bo-admin-{uuid4().hex[:6]}",
        tenant_id=TENANT,
        scopes=list(scopes),
        token_type="access",
    )


def api_key(*scopes: str) -> UserData:
    """Return a service API key, as mirza-bot uses (verify response shape)."""
    return UserData(
        sub="bo-mirza-bot",
        tenant_id=TENANT,
        scopes=list(scopes),
        sub_type="api_key",
        amr=["api_key"],
    )


class _PyMongoShapedCollection:
    """
    A mock collection whose ``aggregate`` is awaited first, like production.

    Production runs PyMongo's async driver: ``aggregate()`` is a coroutine that
    returns the cursor (``await (await coll.aggregate(...)).to_list()``). The
    mongomock test client follows Motor, where ``aggregate()`` returns the cursor
    directly, so code written for Motor passed the tests and failed in production
    with "'coroutine' object has no attribute 'to_list'" (GlitchTip AI-TOOLKIT-1V).
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    async def aggregate(self, *args: Any, **kwargs: Any) -> Any:
        return self._inner.aggregate(*args, **kwargs)


@pytest.fixture(autouse=True)
def _production_shaped_aggregate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Back-office reads see the PyMongo async ``aggregate`` call shape."""
    from apps.backoffice import sources, tasks, users

    real = sources.collection

    def shaped(name: str) -> Any:
        return _PyMongoShapedCollection(real(name))

    for module in (sources, tasks, users):
        monkeypatch.setattr(module, "collection", shaped)


@pytest.fixture(autouse=True)
def _fresh_back_office_caches() -> Iterator[None]:
    """Every back-office cache starts empty, so a test sees its own data."""
    from apps.backoffice import tasks, users

    def clear() -> None:
        users._activity_cache.clear()
        users._coins_cache.clear()
        users._balance_cache.clear()
        tasks._summary_cache.clear()

    clear()
    yield
    clear()


@pytest.fixture(autouse=True)
def _back_office_tenant(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the test back-office tenant; tests of the pin change it themselves."""
    from server.config import Settings

    monkeypatch.setattr(Settings, "backoffice_tenant_id", TENANT)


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


class FakeSaas:
    """
    saas API stand-in: /usages, /enrollments and /enrollments/quotas.

    Lists filter and page like saas (offset, limit, total); ``fail`` makes every
    call raise a transport error; ``calls`` records each request path.
    """

    def __init__(self) -> None:
        self.clients_opened = 0
        # saas overwrites the quota's user_id with the caller's own uid.
        self.caller_uid = "bo-key-owner"
        self.quota_params: list[dict[str, str]] = []
        # When set, saas answers with rows of this user id (a finance key that
        # lost its owner scope); the requested user is then the wrong one.
        self.leak_user: str | None = None
        self.usages: list[dict[str, Any]] = []
        self.enrollments: list[dict[str, Any]] = []
        self.quotas: dict[str, dict[str, Any]] = {}
        self.fail = False
        self.calls: list[str] = []
        self.page_size = 100

    def add_usage(
        self,
        user_id: str,
        consumptions: list[tuple[float, str]],
        *,
        created: datetime | None = None,
        asset: str = "coin",
    ) -> None:
        """One saas usage: consumptions are (amount, enrollment id) pairs."""
        self.usages.append({
            "user_id": user_id,
            "asset": asset,
            "created_at": created or hours_ago(2),
            "consumptions": [
                {"enrollment_id": eid, "amount": str(amount)}
                for amount, eid in consumptions
            ],
        })

    def add_enrollment(
        self, user_id: str, acquisition_type: str, price: float = 0
    ) -> None:
        """One saas enrollment as the list endpoint returns it."""
        self.enrollments.append({
            "user_id": user_id,
            "acquisition_type": acquisition_type,
            "price": str(price),
            "is_deleted": False,
        })

    def handler(self, request: httpx.Request) -> httpx.Response:
        """Answer one request the way the saas list endpoints do."""
        path = request.url.path
        self.calls.append(path)
        if self.fail:
            raise httpx.ConnectError(SAAS_DOWN)
        params = request.url.params
        if path.endswith("/enrollments/quotas"):
            self.quota_params.append(dict(params))
            # Personal scope: a workspace equal to the user id is that user.
            key = params.get("workspace_id") or params["user_id"]
            quota = self.quotas.get(key, {"quota": "0"})
            return httpx.Response(
                200, json={"asset": "coin", "user_id": self.caller_uid, **quota}
            )
        if path.endswith("/usages"):
            rows = [u for u in self.usages if _usage_matches(u, params)]
            return _page(_leaked(rows, self.leak_user), params, self.page_size)
        if path.endswith("/enrollments"):
            rows = [
                e for e in self.enrollments if e["user_id"] == params.get("user_id")
            ]
            return _page(_leaked(rows, self.leak_user), params, self.page_size)
        return httpx.Response(404)


def _leaked(rows: list[dict[str, Any]], leak_user: str | None) -> list[dict[str, Any]]:
    """Rows as saas would return them when the key's own scope replaced the filter."""
    if leak_user is None:
        return rows
    return [{**row, "user_id": leak_user} for row in rows]


def _usage_matches(usage: dict[str, Any], params: Any) -> bool:
    if usage["user_id"] != params.get("user_id"):
        return False
    if usage["asset"] != params.get("asset"):
        return False
    created = usage["created_at"]
    if created < datetime.fromisoformat(params["created_at_from"]):
        return False
    return created <= datetime.fromisoformat(params["created_at_to"])


def _page(rows: list[dict[str, Any]], params: Any, cap: int) -> httpx.Response:
    offset = int(params.get("offset", 0))
    limit = min(int(params.get("limit", 10)), cap)
    items = rows[offset : offset + limit]
    body = {
        "items": [
            {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in r.items()}
            for r in items
        ],
        "total": len(rows),
        "offset": offset,
        "limit": limit,
    }
    return httpx.Response(200, json=body)


@pytest.fixture
def saas(monkeypatch: pytest.MonkeyPatch) -> FakeSaas:
    """Route every saas call of ai-toolkit to a FakeSaas, with a finance key set."""
    from contextlib import asynccontextmanager

    from server.config import Settings
    from utils.billing import finance

    fake = FakeSaas()

    @asynccontextmanager
    async def client():  # type: ignore[no-untyped-def]
        fake.clients_opened += 1
        async with httpx.AsyncClient(
            base_url="https://saas.test/api/saas/v1/",
            transport=httpx.MockTransport(fake.handler),
        ) as ac:
            yield ac

    monkeypatch.setattr(finance, "get_ufaas_client", client)
    monkeypatch.setattr(Settings, "finance_api_key", "test-finance-key")
    yield fake
