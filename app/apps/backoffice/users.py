"""Back-office users: activity, saas figures (coins, balance, purchases), reveal."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import httpx

from server.config import Settings
from utils.billing import finance

from . import saas
from .cache import TTLCache
from .saas import ScopeMismatchError
from .sources import (
    CHANNELS,
    SOURCES,
    UNFUNDED,
    aggregate,
    channel_of,
    collection,
    status_query,
    utc,
)
from .tasks import TaskFilter, list_tasks

logger = logging.getLogger(__name__)
UserSort = Literal["last_active", "coins_used", "task_count"]
SAAS_TTL_SECONDS = 60.0
ACTIVITY_TTL_SECONDS = 60.0
FINANCE_CONCURRENCY = 8
# Saas lookups per request stop after this many failures (outage guard).
SAAS_FAILURE_LIMIT = 3
# Sorting by coins asks saas once per user: only the busiest users are candidates.
COINS_CANDIDATES = 200
# Per collection, the most aggregated (user, platform, client) groups read.
MAX_ACTIVITY_GROUPS = 50_000
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)

_activity_cache: TTLCache[str, ActivityResult] = TTLCache(
    maxsize=64, ttl=ACTIVITY_TTL_SECONDS
)
_coins_cache: TTLCache[str, float] = TTLCache(maxsize=5000, ttl=SAAS_TTL_SECONDS)
_balance_cache: TTLCache[str, dict[str, Any]] = TTLCache(
    maxsize=5000, ttl=SAAS_TTL_SECONDS
)


@dataclass
class Activity:
    """Totals of one user across every task collection and the event stream."""

    task_count: int = 0
    failed_count: int = 0
    last_active: datetime = _EPOCH
    channels: set[str] = field(default_factory=set)
    by_type: dict[str, int] = field(default_factory=dict)
    # Workspace of the user's newest task: the one production checks quota for.
    workspace_id: str | None = None
    workspace_at: datetime = _EPOCH


@dataclass(frozen=True)
class ActivityResult:
    """Per-user totals, and whether a collection was cut at MAX_ACTIVITY_GROUPS."""

    totals: dict[str, Activity]
    truncated: bool


@dataclass(frozen=True)
class UserFilter:
    """Optional filters of the user list."""

    channel: str | None = None
    active_since: datetime | None = None
    q: str | None = None


@dataclass
class SaasBreaker:
    """Counts saas failures for one request; past the limit, no more calls."""

    failures: int = 0

    def guard(self) -> None:
        """Refuse the call when the failure limit is reached."""
        if self.failures >= SAAS_FAILURE_LIMIT:
            raise SaasSkippedError

    def record_failure(self) -> None:
        """Count one failed saas call."""
        self.failures += 1


class SaasSkippedError(RuntimeError):
    """A saas call was not made because this request already failed too often."""


def _bump(activity: Activity, last: datetime | None) -> None:
    if last is not None and last > activity.last_active:
        activity.last_active = last


async def _activity(user_id: str | None) -> ActivityResult:
    """Per-user totals, cached for a minute. Cut results are flagged, not hidden."""
    key = user_id or "*"
    cached = _activity_cache.get(key)
    if cached is not None:
        return cached
    totals: dict[str, Activity] = {}
    truncated = False
    match_user = {"user_id": user_id} if user_id else {"user_id": {"$ne": None}}
    for source in SOURCES:
        # Grouped by user and by (platform, client): the channel is derived
        # per group in Python, which every MongoDB version evaluates the same.
        group_key = {
            "user": "$user_id",
            "platform": "$meta_data.platform",
            "client": "$meta_data.client",
            "workspace": "$workspace_id",
        }
        rows = await aggregate(
            collection(source.collection),
            [
                {"$match": {"is_deleted": {"$ne": True}, **match_user, **source.extra}},
                {
                    "$group": {
                        "_id": group_key,
                        "task_count": {"$sum": 1},
                        "failed_count": {
                            "$sum": {
                                "$cond": [{"$eq": ["$task_status", "error"]}, 1, 0]
                            },
                        },
                        "last_active": {"$max": "$created_at"},
                    }
                },
            ],
            MAX_ACTIVITY_GROUPS + 1,
        )
        truncated = truncated or len(rows) > MAX_ACTIVITY_GROUPS
        for row in rows[:MAX_ACTIVITY_GROUPS]:
            key_row = row["_id"]
            activity = totals.setdefault(key_row["user"], Activity())
            activity.task_count += row["task_count"]
            activity.failed_count += row["failed_count"]
            activity.by_type[source.type] = (
                activity.by_type.get(source.type, 0) + row["task_count"]
            )
            last = utc(row["last_active"])
            _bump(activity, last)
            workspace = key_row.get("workspace")
            if workspace and last and last >= activity.workspace_at:
                activity.workspace_id, activity.workspace_at = workspace, last
            channel = channel_of({
                "platform": key_row.get("platform"),
                "client": key_row.get("client"),
            })
            if channel:
                activity.channels.add(channel)
        # Lack of credit is stored as "error" but is not a failure.
        unfunded = await aggregate(
            collection(source.collection),
            [
                {
                    "$match": {
                        "is_deleted": {"$ne": True},
                        **match_user,
                        **source.extra,
                        **status_query(UNFUNDED),
                    }
                },
                {"$group": {"_id": "$user_id", "n": {"$sum": 1}}},
            ],
            MAX_ACTIVITY_GROUPS + 1,
        )
        truncated = truncated or len(unfunded) > MAX_ACTIVITY_GROUPS
        for row in unfunded[:MAX_ACTIVITY_GROUPS]:
            if (activity := totals.get(row["_id"])) is not None:
                activity.failed_count -= row["n"]
    events = await aggregate(
        collection("InsightEvent"),
        [
            {"$match": {"is_deleted": {"$ne": True}, **match_user}},
            {
                "$group": {
                    "_id": "$user_id",
                    "last_active": {"$max": "$occurred_at"},
                    "channels": {"$addToSet": "$channel"},
                }
            },
        ],
        MAX_ACTIVITY_GROUPS + 1,
    )
    truncated = truncated or len(events) > MAX_ACTIVITY_GROUPS
    for row in events[:MAX_ACTIVITY_GROUPS]:
        activity = totals.setdefault(row["_id"], Activity())
        _bump(activity, utc(row["last_active"]))
        activity.channels.update(c for c in row["channels"] if c in CHANNELS)
    return _activity_cache.set(key, ActivityResult(totals, truncated))


def _row(user_id: str, activity: Activity) -> dict[str, Any]:
    return {
        "user_id": user_id,
        "display_name": None,  # usso profile is not reachable from ai-toolkit
        "channels": sorted(activity.channels),
        "task_count": activity.task_count,
        "failed_count": activity.failed_count,
        "last_active": activity.last_active,
        "workspace_id": activity.workspace_id,
        "coins_used": None,
        "finance": None,
        "finance_error": None,
    }


def _matches(row: dict[str, Any], flt: UserFilter) -> bool:
    if flt.channel and flt.channel not in row["channels"]:
        return False
    if flt.active_since and row["last_active"] < flt.active_since:
        return False
    return not (flt.q and not row["user_id"].startswith(flt.q))


async def _saas_call[T](breaker: SaasBreaker, call: Callable[[], Awaitable[T]]) -> T:
    """Run one saas call under the request's failure breaker."""
    breaker.guard()
    try:
        return await call()
    except ScopeMismatchError:
        raise  # a data problem, not an outage: it does not trip the breaker
    except Exception:
        breaker.record_failure()
        raise


async def _coins(
    user_id: str,
    *,
    period_days: int,
    now: datetime,
    client: httpx.AsyncClient,
    breaker: SaasBreaker,
) -> float:
    key = f"{user_id}:{period_days}"
    if (cached := _coins_cache.get(key)) is not None:
        return cached
    spent = await _saas_call(
        breaker,
        lambda: saas.coins_used(
            user_id,
            since=now - timedelta(days=period_days),
            until=now,
            client=client,
        ),
    )
    return _coins_cache.set(key, round(float(spent), 4))


async def _balance(
    user_id: str,
    *,
    workspace_id: str | None,
    client: httpx.AsyncClient,
    breaker: SaasBreaker,
) -> dict[str, Any]:
    key = f"{user_id}:{workspace_id or ''}"
    if (cached := _balance_cache.get(key)) is not None:
        return dict(cached)
    quota = await _saas_call(
        breaker,
        lambda: saas.balance(user_id, workspace_id=workspace_id, client=client),
    )
    purchased = await _saas_call(
        breaker, lambda: saas.purchases(user_id, client=client)
    )
    value: dict[str, Any] = {
        "balance": float(quota.spendable()),
        "overdue": quota.overdue,
        "purchased": purchased,
    }
    _balance_cache.set(key, value)
    return dict(value)


async def _enrich(
    row: dict[str, Any],
    *,
    period_days: int,
    now: datetime,
    balance: bool,
    client: httpx.AsyncClient,
    breaker: SaasBreaker,
) -> None:
    """
    Fill coins_used, and finance when ``balance`` is set, from saas.

    A failure of any saas call nulls coins_used and finance and sets
    finance_error; the row is still returned. Error codes: scope_mismatch,
    finance_skipped:saas_unavailable, finance_unavailable:<exception type>,
    finance_not_configured.
    """
    if not Settings.finance_api_key:
        row["finance_error"] = "finance_not_configured"
        return
    user_id = row["user_id"]
    try:
        row["coins_used"] = await _coins(
            user_id, period_days=period_days, now=now, client=client, breaker=breaker
        )
        if balance:
            row["finance"] = await _balance(
                user_id,
                workspace_id=row.get("workspace_id"),
                client=client,
                breaker=breaker,
            )
    except ScopeMismatchError:
        row["coins_used"], row["finance"] = None, None
        row["finance_error"] = "scope_mismatch"
        logger.warning("backoffice saas returned another user's rows")
    except SaasSkippedError:
        row["coins_used"], row["finance"] = None, None
        row["finance_error"] = "finance_skipped:saas_unavailable"
    except Exception as exc:
        logger.warning("backoffice saas lookup failed error=%s", type(exc).__name__)
        row["coins_used"], row["finance"] = None, None
        row["finance_error"] = f"finance_unavailable:{type(exc).__name__}"


async def _enrich_all(
    rows: list[dict[str, Any]],
    *,
    period_days: int,
    now: datetime,
    balance: bool,
    client: httpx.AsyncClient,
    breaker: SaasBreaker,
) -> None:
    """Enrich rows with bounded concurrency, on one shared client."""
    gate = asyncio.Semaphore(FINANCE_CONCURRENCY)

    async def one(row: dict[str, Any]) -> None:
        async with gate:
            await _enrich(
                row,
                period_days=period_days,
                now=now,
                balance=balance,
                client=client,
                breaker=breaker,
            )

    await asyncio.gather(*(one(row) for row in rows))


async def list_users(
    *,
    sort: UserSort,
    descending: bool,
    limit: int,
    offset: int,
    flt: UserFilter,
    period_days: int,
    now: datetime,
) -> tuple[list[dict[str, Any]], int, bool]:
    """
    One page of users: (rows, total, truncated).

    saas is asked only for the page, except when sorting by coins_used: then
    the COINS_CANDIDATES busiest users (by task_count) are asked once each, and
    ``truncated`` is set when more users exist. One client and one failure
    breaker serve the whole request.
    """
    activity = await _activity(None)
    truncated = activity.truncated
    rows = [
        row
        for row in (_row(uid, act) for uid, act in activity.totals.items())
        if _matches(row, flt)
    ]
    breaker = SaasBreaker()
    async with finance.ufaas_session() as client:
        if sort == "coins_used":
            rows.sort(key=lambda r: (-r["task_count"], r["user_id"]))
            if len(rows) > COINS_CANDIDATES:
                truncated = True
                rows = rows[:COINS_CANDIDATES]
            await _enrich_all(
                rows,
                period_days=period_days,
                now=now,
                balance=False,
                client=client,
                breaker=breaker,
            )
        rows.sort(
            key=lambda r: (r[sort] if r[sort] is not None else 0, r["user_id"]),
            reverse=descending,
        )
        page = rows[offset : offset + limit]
        await _enrich_all(
            page,
            period_days=period_days,
            now=now,
            balance=True,
            client=client,
            breaker=breaker,
        )
    return page, len(rows), truncated


async def user_detail(
    user_id: str, *, period_days: int, now: datetime
) -> dict[str, Any] | None:
    """One user: the list row, counts per task type, saas figures, 20 newest tasks."""
    activity = (await _activity(user_id)).totals.get(user_id)
    if activity is None:
        return None
    row = _row(user_id, activity)
    async with finance.ufaas_session() as client:
        await _enrich(
            row,
            period_days=period_days,
            now=now,
            balance=True,
            client=client,
            breaker=SaasBreaker(),
        )
    recent, _more = await list_tasks(TaskFilter(user_id=user_id), before=None, limit=20)
    return {**row, "by_type": activity.by_type, "recent_tasks": recent}


async def reveal_contact(user_id: str) -> dict[str, Any]:
    """
    Telegram id, Bale id and phone of a user, from ai-toolkit's own records.

    Newest first; the first value found for each field wins. The username is
    not stored in ai-toolkit, so it is always null here.
    """
    found: dict[str, str | None] = {
        "telegram_user_id": None,
        "bale_user_id": None,
        "phone": None,
    }
    events = (
        await collection("InsightEvent")
        .find(
            {"user_id": user_id, "is_deleted": {"$ne": True}},
            {"_id": 0, "phone_number": 1, "telegram_user_id": 1},
        )
        .sort("occurred_at", -1)
        .to_list(length=200)
    )
    for event in events:
        found["phone"] = found["phone"] or event.get("phone_number")
        found["telegram_user_id"] = found["telegram_user_id"] or event.get(
            "telegram_user_id"
        )
    for source in SOURCES:
        docs = (
            await collection(source.collection)
            .find(
                {"user_id": user_id, "is_deleted": {"$ne": True}, **source.extra},
                {"_id": 0, "meta_data": 1},
            )
            .sort("created_at", -1)
            .to_list(length=100)
        )
        for doc in docs:
            meta = doc.get("meta_data") or {}
            found["phone"] = found["phone"] or meta.get("phone_number")
            found["telegram_user_id"] = found["telegram_user_id"] or meta.get(
                "telegram_user_id"
            )
            if meta.get("platform") == "bale":
                found["bale_user_id"] = found["bale_user_id"] or meta.get(
                    "platform_user_id"
                )
    return {**found, "username": None}


MAX_CONTACT_USERS = 100


async def contacts_for(user_ids: list[str]) -> dict[str, dict[str, Any]]:
    """
    Return contact handles of many users at once, for the task list.

    Same sources and precedence as ``reveal_contact`` (newest first, first value
    wins), but batched: one query per collection instead of one per user.
    ``best`` is the handle to reach the user: phone, then Telegram, then Bale.
    """
    ids = list(dict.fromkeys(u for u in user_ids if u))[:MAX_CONTACT_USERS]
    found: dict[str, dict[str, Any]] = {
        u: {"telegram_user_id": None, "bale_user_id": None, "phone": None} for u in ids
    }
    if not ids:
        return {}
    events = (
        await collection("InsightEvent")
        .find(
            {"user_id": {"$in": ids}, "is_deleted": {"$ne": True}},
            {"_id": 0, "user_id": 1, "phone_number": 1, "telegram_user_id": 1},
        )
        .sort("occurred_at", -1)
        .to_list(length=200 * len(ids))
    )
    for event in events:
        row = found.get(event.get("user_id"))
        if row is None:
            continue
        row["phone"] = row["phone"] or event.get("phone_number")
        row["telegram_user_id"] = row["telegram_user_id"] or event.get(
            "telegram_user_id"
        )
    for source in SOURCES:
        docs = (
            await collection(source.collection)
            .find(
                {"user_id": {"$in": ids}, "is_deleted": {"$ne": True}, **source.extra},
                {"_id": 0, "user_id": 1, "meta_data": 1},
            )
            .sort("created_at", -1)
            .to_list(length=20 * len(ids))
        )
        for doc in docs:
            row = found.get(doc.get("user_id"))
            if row is None:
                continue
            _merge_meta(row, doc.get("meta_data") or {})
    for row in found.values():
        row["best"] = _best_contact(row)
    return found


def _merge_meta(row: dict[str, Any], meta: dict[str, Any]) -> None:
    """Fill missing contact fields of ``row`` from a task's ``meta_data``."""
    row["phone"] = row["phone"] or meta.get("phone_number")
    row["telegram_user_id"] = row["telegram_user_id"] or meta.get("telegram_user_id")
    if meta.get("platform") == "bale":
        row["bale_user_id"] = row["bale_user_id"] or meta.get("platform_user_id")


def _best_contact(row: dict[str, Any]) -> dict[str, str] | None:
    """Return the handle to reach a user: phone, then Telegram, then Bale."""
    for kind, key in (
        ("phone", "phone"),
        ("telegram", "telegram_user_id"),
        ("bale", "bale_user_id"),
    ):
        if row.get(key):
            return {"kind": kind, "value": str(row[key])}
    return None
