"""Back-office users: activity, coins and finance balance, contact reveal."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from server.config import Settings
from utils.billing import finance

from .sources import CHANNELS, SOURCES, channel_of, collection, utc
from .tasks import TaskFilter, list_tasks

logger = logging.getLogger(__name__)
UserSort = Literal["coins_used", "task_count", "last_active"]
FINANCE_TTL_SECONDS = 60.0
FINANCE_CONCURRENCY = 8
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_finance_cache: dict[str, tuple[float, dict[str, Any]]] = {}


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


def _chunks(items: list[str], size: int) -> list[list[str]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


async def coins_by_user(since: datetime) -> dict[str, float]:
    """
    Coins charged to each user since ``since``, from the refund ledger.

    The ledger (task_charges) has no user id, so each charge is joined to its
    task. Refunded charges do not count. Charges made before the ledger
    existed are not counted.
    """
    charges = (
        await collection("task_charges")
        .find(
            {"created_at": {"$gte": since}, "refunded_at": None},
            {"_id": 0, "task_uid": 1, "amount": 1},
        )
        .to_list(length=50_000)
    )
    by_task: dict[str, float] = defaultdict(float)
    for charge in charges:
        by_task[charge["task_uid"]] += float(charge.get("amount") or 0)
    owners: dict[str, str] = {}
    uids = list(by_task)
    for source in SOURCES:
        for chunk in _chunks(uids, 500):
            docs = (
                await collection(source.collection)
                .find({"uid": {"$in": chunk}}, {"_id": 0, "uid": 1, "user_id": 1})
                .to_list(length=500)
            )
            owners.update({d["uid"]: d["user_id"] for d in docs if d.get("user_id")})
    coins: dict[str, float] = defaultdict(float)
    for uid, amount in by_task.items():
        if uid in owners:
            coins[owners[uid]] += amount
    return {user: round(total, 4) for user, total in coins.items()}


def _row(user_id: str, activity: Activity, coins: dict[str, float]) -> dict[str, Any]:
    return {
        "user_id": user_id,
        "display_name": None,  # usso profile is not reachable from ai-toolkit
        "channels": sorted(activity.channels),
        "task_count": activity.task_count,
        "failed_count": activity.failed_count,
        "last_active": activity.last_active,
        "coins_used": coins.get(user_id, 0.0),
    }


def _matches(row: dict[str, Any], flt: UserFilter) -> bool:
    if flt.channel and flt.channel not in row["channels"]:
        return False
    if flt.active_since and row["last_active"] < flt.active_since:
        return False
    return not (flt.q and not row["user_id"].startswith(flt.q))


async def _finance(user_id: str) -> tuple[dict[str, Any] | None, str | None]:
    """Balance from finance, cached briefly. Failures never raise."""
    if not Settings.finance_api_key:
        return None, "finance_not_configured"
    now = time.monotonic()
    hit = _finance_cache.get(user_id)
    if hit is not None and hit[0] > now:
        return hit[1], None
    try:
        quota = await finance.get_quota_snapshot(user_id)
    except Exception as exc:
        logger.warning("backoffice finance lookup failed error=%s", type(exc).__name__)
        return None, f"finance_unavailable:{type(exc).__name__}"
    value = {
        "balance": float(quota.spendable()),
        "overdue": quota.overdue,
        "purchased": None,  # no purchase endpoint in ai-toolkit's saas client yet
    }
    if len(_finance_cache) > 5000:
        _finance_cache.clear()
    _finance_cache[user_id] = (now + FINANCE_TTL_SECONDS, value)
    return value, None


async def _attach_finance(rows: list[dict[str, Any]]) -> None:
    """Add finance and finance_error to each row, with bounded concurrency."""
    gate = asyncio.Semaphore(FINANCE_CONCURRENCY)

    async def one(row: dict[str, Any]) -> None:
        async with gate:
            row["finance"], row["finance_error"] = await _finance(row["user_id"])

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
    """One page of users, with finance for the rows on that page only."""
    activity = await _activity(None)
    coins = await coins_by_user(now - timedelta(days=period_days))
    rows = [
        row
        for row in (_row(uid, act, coins) for uid, act in activity.items())
        if _matches(row, flt)
    ]
    rows.sort(key=lambda r: (r[sort], r["user_id"]), reverse=descending)
    page = rows[offset : offset + limit]
    await _attach_finance(page)
    return page, len(rows)


async def user_detail(
    user_id: str, *, period_days: int, now: datetime
) -> dict[str, Any] | None:
    """One user: the list row, counts per task type, finance and 20 newest tasks."""
    activity = (await _activity(user_id)).get(user_id)
    if activity is None:
        return None
    coins = await coins_by_user(now - timedelta(days=period_days))
    finance_value, finance_error = await _finance(user_id)
    recent, _more = await list_tasks(TaskFilter(user_id=user_id), before=None, limit=20)
    return {
        **_row(user_id, activity, coins),
        "by_type": activity.by_type,
        "finance": finance_value,
        "finance_error": finance_error,
        "recent_tasks": recent,
    }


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
