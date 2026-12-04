"""Unified task list, task detail, admin notes and the summary counts."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from .cache import TTLCache
from .models import BackofficeTaskNote
from .sources import (
    CHANNELS,
    SOURCES,
    TEXT_LIMIT,
    UNFUNDED,
    Source,
    aggregate,
    channel_of,
    channel_query,
    clip,
    collection,
    public_url,
    short_error,
    shown_status,
    sources_for,
    status_query,
    utc,
)

# Fields that leave the database in a list row. Webhook headers, Telegram ids,
# phone numbers and webhook URLs are never projected, in lists or in detail.
LIST_PROJECTION: dict[str, int] = {
    "_id": 0,
    "uid": 1,
    "user_id": 1,
    "task_status": 1,
    "created_at": 1,
    "task_start_at": 1,
    "task_end_at": 1,
    "task_timeline": 1,
    "task_report": 1,
    "error": 1,
    "provider": 1,
    "model": 1,
    "provider_meta.provider": 1,
    "provider_meta.model": 1,
    "prompt_name": 1,
    "meta_data.platform": 1,
    "meta_data.client": 1,
}
DETAIL_PROJECTION: dict[str, int] = {
    **LIST_PROJECTION,
    "task_logs": 1,
    "lane": 1,
    "file_url": 1,
    "url": 1,
    "video_id": 1,
    "input_variables": 1,
    "result": 1,
    "meta_data.trace_id": 1,
    "meta_data.feedback": 1,
}


@dataclass(frozen=True)
class TaskFilter:
    """Optional filters of the task list."""

    task_type: str | None = None
    user_id: str | None = None
    status: str | None = None
    channel: str | None = None
    since: datetime | None = None
    until: datetime | None = None


_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def _created(doc: dict[str, Any]) -> datetime:
    return utc(doc.get("created_at")) or _EPOCH


def _variable_text(value: object) -> str | None:
    """Return a template variable as text: strings clipped, others serialized."""
    if isinstance(value, str):
        return clip(value)
    return clip(json.dumps(value, ensure_ascii=False, default=str))


def _query(
    source: Source,
    flt: TaskFilter,
    before: datetime | None,
    before_uid: str | None,
) -> dict[str, Any]:
    query: dict[str, Any] = {"is_deleted": {"$ne": True}, **source.extra}
    if flt.user_id:
        query["user_id"] = flt.user_id
    if flt.status:
        query.update(status_query(flt.status))
    if flt.channel:
        query.update(channel_query(flt.channel))
    created: dict[str, datetime] = {}
    if flt.since:
        created["$gte"] = flt.since
    if flt.until:
        created["$lte"] = flt.until
    if before and before_uid:
        # Keyset cursor: rows at the same instant continue by uid, so none is
        # skipped at a page boundary.
        query["$or"] = [
            {"created_at": {"$lt": before}},
            {"created_at": before, "uid": {"$lt": before_uid}},
        ]
    elif before:
        created["$lt"] = before
    if created:
        query["created_at"] = created
    return query


def _provider_model(doc: dict[str, Any]) -> tuple[str | None, str | None]:
    meta = doc.get("provider_meta") or {}
    return doc.get("provider") or meta.get("provider"), doc.get("model") or meta.get(
        "model"
    )


def _times(doc: dict[str, Any]) -> tuple[datetime | None, float | None]:
    """Finish time and duration (seconds), from task fields or the timeline."""
    timeline = doc.get("task_timeline") or {}
    started = utc(doc.get("task_start_at")) or utc(timeline.get("started_utc"))
    finished = utc(doc.get("task_end_at")) or utc(timeline.get("terminal_utc"))
    if started is None or finished is None:
        return finished, None
    return finished, round((finished - started).total_seconds(), 3)


_REFUND_RANK = {"needs_review": 2, "pending": 1}
_CODE_RE = re.compile(r"[A-Za-z0-9_.-]{1,64}")


def _refund_error(charge: dict[str, Any]) -> str | None:
    """Return the allowlisted saas error code of a charge's last failed refund."""
    code = (charge.get("last_refund_error") or {}).get("error_code")
    return code if isinstance(code, str) and _CODE_RE.fullmatch(code) else None


_AMOUNT_RE = re.compile(r"[0-9]{1,12}(\.[0-9]{1,8})?")


def _refund_amounts(charge: dict[str, Any]) -> dict[str, str] | None:
    """Return the coins that came back / are owed / are unusable, or None."""
    parts = {
        name: charge.get(f"refund_{name}_amount")
        for name in ("returned", "manual", "unusable")
    }
    if all(value is None for value in parts.values()):
        return None
    return {
        name: value if isinstance(value, str) and _AMOUNT_RE.fullmatch(value) else "0"
        for name, value in parts.items()
    }


def refund_state_of(charges: list[dict[str, Any]]) -> tuple[str | None, str | None]:
    """
    Return the refund state a person must see for a task, and its error code.

    A charge waiting for a person outranks one waiting for a retry; with
    neither, "refunded" if any charge was refunded, else None.
    """
    worst = max(
        (c for c in charges if c.get("refund_state") in _REFUND_RANK),
        key=lambda c: _REFUND_RANK[c["refund_state"]],
        default=None,
    )
    if worst is not None:
        return worst["refund_state"], _refund_error(worst)
    refunded = any(c.get("refunded_at") is not None for c in charges)
    return ("refunded" if refunded else None), None


def cost_of(charges: list[dict[str, Any]]) -> tuple[float, bool]:
    """Coins kept after refunds, and whether any charge was refunded."""
    kept = sum(
        float(c.get("amount") or 0) for c in charges if c.get("refunded_at") is None
    )
    refunded = any(c.get("refunded_at") is not None for c in charges)
    return round(kept, 4), refunded


def _row(
    task_type: str, doc: dict[str, Any], charges: list[dict[str, Any]]
) -> dict[str, Any]:
    status = shown_status(doc)
    finished, duration = _times(doc)
    provider, model = _provider_model(doc)
    cost, refunded = cost_of(charges)
    refund_state, refund_error = refund_state_of(charges)
    error = None
    if status in ("error", UNFUNDED):
        error = short_error(doc.get("error") or doc.get("task_report"))
    return {
        "type": task_type,
        "uid": doc.get("uid"),
        "user_id": doc.get("user_id"),
        "channel": channel_of(doc.get("meta_data")),
        "status": status,
        "created_at": utc(doc.get("created_at")),
        "finished_at": finished,
        "duration_s": duration,
        "provider": provider,
        "model": model,
        "prompt_name": doc.get("prompt_name"),
        "cost": cost,
        "refunded": refunded,
        "refund_state": refund_state,
        "refund_error": refund_error,
        "error": error,
    }


async def load_charges(uids: list[str]) -> dict[str, list[dict[str, Any]]]:
    """Ledger rows (task_charges) of the given tasks, grouped by task uid."""
    grouped: dict[str, list[dict[str, Any]]] = {uid: [] for uid in uids}
    if not uids:
        return grouped
    rows = (
        await collection("task_charges")
        .find(
            {"task_uid": {"$in": uids}},
            {
                "_id": 0,
                "task_uid": 1,
                "service": 1,
                "amount": 1,
                "refunded_at": 1,
                "created_at": 1,
                "refund_state": 1,
                "last_refund_error.error_code": 1,
                "refund_returned_amount": 1,
                "refund_manual_amount": 1,
                "refund_unusable_amount": 1,
            },
        )
        .to_list(length=10_000)
    )
    for row in rows:
        grouped.setdefault(row["task_uid"], []).append(row)
    return grouped


async def list_tasks(
    flt: TaskFilter,
    *,
    before: datetime | None,
    before_uid: str | None = None,
    limit: int,
) -> tuple[list[dict[str, Any]], bool]:
    """
    Newest tasks across types, one page, ordered by (created_at, uid) descending.

    Each collection gives at most ``limit + 1`` rows in that order, so the
    merged top ``limit`` is exact without a full scan. The next page starts
    after the last row's (created_at, uid) pair: pass both back as ``before``
    and ``before_uid``.
    """
    found: list[tuple[str, dict[str, Any]]] = []
    for source in sources_for(flt.task_type):
        cursor = (
            collection(source.collection)
            .find(_query(source, flt, before, before_uid), LIST_PROJECTION)
            .sort([("created_at", -1), ("uid", -1)])
            .limit(limit + 1)
        )
        found.extend((source.type, doc) for doc in await cursor.to_list(limit + 1))
    found.sort(key=lambda pair: (_created(pair[1]), pair[1]["uid"]), reverse=True)
    page = found[:limit]
    charges = await load_charges([doc["uid"] for _, doc in page])
    rows = [_row(t, doc, charges[doc["uid"]]) for t, doc in page]
    return rows, len(found) > limit


async def find_task(task_type: str, uid: str) -> tuple[Source, dict[str, Any]] | None:
    """Return the stored task of one type and uid, with its source collection."""
    for source in sources_for(task_type):
        doc = await collection(source.collection).find_one(
            {"uid": uid, "is_deleted": {"$ne": True}, **source.extra},
            DETAIL_PROJECTION,
        )
        if doc is not None:
            return source, doc
    return None


async def _trace_events(trace_id: str | None) -> list[dict[str, Any]]:
    if not trace_id:
        return []
    return (
        await collection("RequestEvent")
        .find(
            {"trace_id": trace_id},
            {
                "_id": 0,
                "ts": 1,
                "service": 1,
                "step": 1,
                "status": 1,
                "duration_ms": 1,
                "model": 1,
                "cost": 1,
                "detail": 1,
                "refs": 1,
            },
        )
        .sort("ts", 1)
        .to_list(length=200)
    )


async def task_detail(task_type: str, uid: str) -> dict[str, Any] | None:
    """Full view of one task: input, result, timeline, trace, cost, feedback."""
    found = await find_task(task_type, uid)
    if found is None:
        return None
    source, doc = found
    charges = (await load_charges([uid]))[uid]
    meta = doc.get("meta_data") or {}
    timeline = doc.get("task_timeline") or {}
    result = doc.get("result") or ""
    logs = [
        {
            "reported_at": utc(log.get("reported_at")),
            "status": log.get("task_status"),
            "message": short_error(log.get("message")),
            "duration": log.get("duration"),
        }
        for log in doc.get("task_logs") or []
    ]
    return {
        "row": _row(source.type, doc, charges),
        "input": {
            "file_url": public_url(doc.get("file_url")),
            "url": public_url(doc.get("url")),
            "video_id": doc.get("video_id"),
            "variables": {
                k: _variable_text(v)
                for k, v in (doc.get("input_variables") or {}).items()
            },
            "options": {"lane": doc.get("lane"), "prompt_name": doc.get("prompt_name")},
        },
        "result": {
            "text": clip(result),
            "truncated": len(result) > TEXT_LIMIT,
            "length": len(result),
            # The full text stays in the task record; phase 1 returns the first
            # TEXT_LIMIT characters only.
            "full_result_available": bool(result),
        },
        "timeline": {
            "times": {
                key: timeline.get(key)
                for key in (
                    "created_utc",
                    "started_utc",
                    "terminal_utc",
                    "terminal_status",
                    "attempt",
                )
            },
            "logs": logs,
        },
        "trace_events": await _trace_events(
            timeline.get("trace_id") or meta.get("trace_id")
        ),
        "cost": {
            "total": cost_of(charges)[0],
            "charges": [
                {
                    "service": c.get("service"),
                    "amount": float(c.get("amount") or 0),
                    "refunded": c.get("refunded_at") is not None,
                    "refund_state": c.get("refund_state"),
                    "refund_error": _refund_error(c),
                    "refund_amounts": _refund_amounts(c),
                    "created_at": utc(c.get("created_at")),
                }
                for c in charges
            ],
        },
        "feedback": meta.get("feedback"),
        "admin_notes": await list_notes(source.type, uid),
    }


def _note_out(note: BackofficeTaskNote) -> dict[str, Any]:
    return {
        "id": note.uid,
        "admin_user_id": note.admin_user_id,
        "rating": note.rating,
        "note": note.note,
        "tags": note.tags,
        "created_at": utc(note.created_at),
    }


async def list_notes(task_type: str, uid: str, limit: int = 50) -> list[dict[str, Any]]:
    """Admin notes of one task, newest first."""
    notes = (
        await BackofficeTaskNote
        .find({"task_type": task_type, "task_uid": uid})
        .sort("-created_at")
        .limit(limit)
        .to_list()
    )
    return [_note_out(note) for note in notes]


async def add_note(
    task_type: str,
    uid: str,
    *,
    admin_user_id: str,
    rating: int | None,
    note: str | None,
    tags: list[str],
) -> dict[str, Any]:
    """Store one note on a task. The caller has checked that the task exists."""
    saved = await BackofficeTaskNote(
        task_type=task_type,
        task_uid=uid,
        admin_user_id=admin_user_id,
        rating=rating,
        note=note,
        tags=tags,
    ).insert()
    return _note_out(saved)


_summary_cache: TTLCache[str, dict[str, Any]] = TTLCache(maxsize=1, ttl=60.0)


async def summary(now: datetime) -> dict[str, Any]:
    """Return the dashboard counts, computed at most once a minute."""
    if (cached := _summary_cache.get("summary")) is not None:
        return cached
    return _summary_cache.set("summary", await _summary(now))


async def _summary(now: datetime) -> dict[str, Any]:
    """Return counts for the dashboard header: users, activity, tasks, cost."""
    windows = {
        "24h": now - timedelta(hours=24),
        "7d": now - timedelta(days=7),
        "30d": now - timedelta(days=30),
    }
    users: set[str] = set()
    active: dict[str, set[str]] = {"7d": set(), "30d": set()}
    tasks: dict[str, dict[str, dict[str, int]]] = {name: {} for name in windows}
    for source in SOURCES:
        base: dict[str, Any] = {"is_deleted": {"$ne": True}, **source.extra}
        coll = collection(source.collection)
        users.update(u for u in await coll.distinct("user_id", base) if u)
        for name, since in windows.items():
            match = {**base, "created_at": {"$gte": since}}
            if name in active:
                active[name].update(
                    u for u in await coll.distinct("user_id", match) if u
                )
            rows = await aggregate(
                coll,
                [
                    {"$match": match},
                    {"$group": {"_id": "$task_status", "n": {"$sum": 1}}},
                ],
                1000,
            )
            by_type = tasks[name].setdefault(source.type, {})
            for row in rows:
                status = str(row["_id"])
                by_type[status] = by_type.get(status, 0) + row["n"]
            # Lack of credit is stored as "error": move it to its own count.
            unfunded = await aggregate(
                coll,
                [{"$match": {**match, **status_query(UNFUNDED)}}, {"$count": "n"}],
                1,
            )
            if unfunded:
                n = unfunded[0]["n"]
                by_type["error"] = by_type.get("error", 0) - n
                by_type[UNFUNDED] = by_type.get(UNFUNDED, 0) + n
    cost: dict[str, float] = {}
    for name, since in windows.items():
        total = await aggregate(
            collection("task_charges"),
            [
                {"$match": {"created_at": {"$gte": since}, "refunded_at": None}},
                {"$group": {"_id": None, "total": {"$sum": "$amount"}}},
            ],
            1,
        )
        cost[name] = round(float(total[0]["total"]) if total else 0.0, 4)
    stuck = await aggregate(
        collection("task_charges"),
        [
            {
                "$match": {
                    "refunded_at": None,
                    "refund_state": {"$in": list(_REFUND_RANK)},
                }
            },
            {"$group": {"_id": "$refund_state", "n": {"$sum": 1}}},
        ],
        10,
    )
    refunds = dict.fromkeys(_REFUND_RANK, 0)
    refunds.update({str(row["_id"]): row["n"] for row in stuck})
    return {
        "generated_at": now,
        "refunds": refunds,
        "users_total": len(users),
        "active_7d": len(active["7d"]),
        "active_30d": len(active["30d"]),
        "tasks": tasks,
        "failures_24h": sum(counts.get("error", 0) for counts in tasks["24h"].values()),
        "unfunded_24h": sum(
            counts.get(UNFUNDED, 0) for counts in tasks["24h"].values()
        ),
        "cost": cost,
        "channels": list(CHANNELS),
    }
