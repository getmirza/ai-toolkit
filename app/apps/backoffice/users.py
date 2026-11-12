"""Back-office users: activity, coins and finance balance, contact reveal."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from server.config import Settings
from utils.billing import finance

from . import saas
from .sources import CHANNELS, SOURCES, channel_of, collection, utc
from .tasks import TaskFilter, list_tasks

logger = logging.getLogger(__name__)
UserSort = Literal["coins_used", "task_count", "last_active"]
FINANCE_TTL_SECONDS = 60.0
FINANCE_CONCURRENCY = 8
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_coins_cache: dict[str, tuple[float, float]] = {}
_balance_cache: dict[str, tuple[float, dict[str, Any]]] = {}


@dataclass
class Activity:
    """Totals of one user across every task collection and the event stream."""

    task_count: int = 0
    failed_count: int = 0
    last_active: datetime = _EPOCH
    channels: set[str] = field(default_factory=set)
    by_type: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class UserFilter:
    """Optional filters of the user list."""

    channel: str | None = None
    active_since: datetime | None = None
    q: str | None = None


def _bump(activity: Activity, last: datetime | None) -> None:
    if last is not None and last > activity.last_active:
        activity.last_active = last


async def _activity(user_id: str | None) -> dict[str, Activity]:
    """Per-user totals. One aggregation per collection; no per-user queries."""
    totals: dict[str, Activity] = {}
    match_user = {"user_id": user_id} if user_id else {"user_id": {"$ne": None}}
    for source in SOURCES:
        # Grouped by user and by (platform, client): the channel is derived
        # per group in Python, which every MongoDB version evaluates the same.
        group_key = {
            "user": "$user_id",
            "platform": "$meta_data.platform",
            "client": "$meta_data.client",
        }
        rows = (
            await collection(source.collection)
            .aggregate([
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
            ])
            .to_list(length=100_000)
        )
        for row in rows:
            key = row["_id"]
            activity = totals.setdefault(key["user"], Activity())
            activity.task_count += row["task_count"]
            activity.failed_count += row["failed_count"]
            activity.by_type[source.type] = (
                activity.by_type.get(source.type, 0) + row["task_count"]
            )
            _bump(activity, utc(row["last_active"]))
            channel = channel_of({
                "platform": key.get("platform"),
                "client": key.get("client"),
            })
            if channel:
                activity.channels.add(channel)
    events = (
        await collection("InsightEvent")
        .aggregate([
            {"$match": {"is_deleted": {"$ne": True}, **match_user}},
            {
                "$group": {
                    "_id": "$user_id",
                    "last_active": {"$max": "$occurred_at"},
                    "channels": {"$addToSet": "$channel"},
                }
            },
        ])
        .to_list(length=100_000)
    )
    for row in events:
        activity = totals.setdefault(row["_id"], Activity())
        _bump(activity, utc(row["last_active"]))
        activity.channels.update(c for c in row["channels"] if c in CHANNELS)
    return totals


def _row(user_id: str, activity: Activity) -> dict[str, Any]:
    return {
        "user_id": user_id,
        "display_name": None,  # usso profile is not reachable from ai-toolkit
        "channels": sorted(activity.channels),
        "task_count": activity.task_count,
        "failed_count": activity.failed_count,
        "last_active": activity.last_active,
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


def _fresh[T](entry: tuple[float, T] | None) -> T | None:
    """Return the cached value while its time has not run out, else None."""
    if entry is not None and entry[0] > time.monotonic():
        return entry[1]
    return None


def _store[T](cache: dict[str, tuple[float, T]], key: str, value: T) -> T:
    if len(cache) > 5000:
        cache.clear()
    cache[key] = (time.monotonic() + FINANCE_TTL_SECONDS, value)
    return value


async def _coins(user_id: str, period_days: int, now: datetime) -> float:
    """Net coins used in the period, from saas. Raises on saas failure."""
    key = f"{user_id}:{period_days}"
    cached = _fresh(_coins_cache.get(key))
    if cached is not None:
        return cached
    spent = await saas.coins_used(
        user_id, since=now - timedelta(days=period_days), until=now
    )
    return _store(_coins_cache, key, round(float(spent), 4))


async def _balance(user_id: str) -> dict[str, Any]:
    """Balance, overdue flag and purchases from saas. Raises on failure."""
    cached = _fresh(_balance_cache.get(user_id))
    if cached is not None:
        return dict(cached)
    quota = await finance.get_quota_snapshot(user_id)
    value: dict[str, Any] = {
        "balance": float(quota.spendable()),
        "overdue": quota.overdue,
        "purchased": await saas.purchases(user_id),
    }
    return dict(_store(_balance_cache, user_id, value))


async def _enrich(
    row: dict[str, Any], *, period_days: int, now: datetime, balance: bool
) -> None:
    """
    Fill coins_used, and finance when ``balance`` is set, from saas.

    Any saas failure leaves coins_used and finance null and sets finance_error
    to the error type; the row is still returned.
    """
    if not Settings.finance_api_key:
        row["finance_error"] = "finance_not_configured"
        return
    try:
        row["coins_used"] = await _coins(row["user_id"], period_days, now)
        if balance:
            row["finance"] = await _balance(row["user_id"])
    except Exception as exc:
        logger.warning("backoffice saas lookup failed error=%s", type(exc).__name__)
        row["coins_used"] = None
        row["finance"] = None
        row["finance_error"] = f"finance_unavailable:{type(exc).__name__}"


async def _enrich_all(
    rows: list[dict[str, Any]], *, period_days: int, now: datetime, balance: bool
) -> None:
    """Enrich rows with bounded concurrency (FINANCE_CONCURRENCY at a time)."""
    gate = asyncio.Semaphore(FINANCE_CONCURRENCY)

    async def one(row: dict[str, Any]) -> None:
        async with gate:
            await _enrich(row, period_days=period_days, now=now, balance=balance)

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
) -> tuple[list[dict[str, Any]], int]:
    """
    One page of users.

    Sorting by coins_used needs saas for every matching user (one usages list
    each, cached 60 s). Other sorts touch only the page.
    """
    activity = await _activity(None)
    rows = [
        row
        for row in (_row(uid, act) for uid, act in activity.items())
        if _matches(row, flt)
    ]
    if sort == "coins_used":
        await _enrich_all(rows, period_days=period_days, now=now, balance=False)
    rows.sort(
        key=lambda r: (r[sort] if r[sort] is not None else 0, r["user_id"]),
        reverse=descending,
    )
    page = rows[offset : offset + limit]
    await _enrich_all(page, period_days=period_days, now=now, balance=True)
    return page, len(rows)


async def user_detail(
    user_id: str, *, period_days: int, now: datetime
) -> dict[str, Any] | None:
    """One user: the list row, counts per task type, saas figures, 20 newest tasks."""
    activity = (await _activity(user_id)).get(user_id)
    if activity is None:
        return None
    row = _row(user_id, activity)
    await _enrich(row, period_days=period_days, now=now, balance=True)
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
