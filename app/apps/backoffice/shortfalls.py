"""
How often the keyboard fell short, by week and released version.

Reads the content-free keyboard windows (apps.dictation.quality_store): sums
only, no text, no account. They carry no phone id, so the answer counts field
sessions and distinct phone models, never "phones". Trial versions are left out.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any

from apps.dictation import quality_store

from .sources import aggregate, utc

Row = dict[str, Any]
WEEK = timedelta(days=7)
# A Saturday midnight in Tehran (UTC+3:30, no summer time since 2022).
SATURDAY = datetime(2026, 1, 2, 20, 30, tzinfo=UTC)
RELEASED = r"^\d+(\.\d+)+$"
MAX_ROWS = 200

# kind -> the counters of falling short, and the counter of all tries.
MEASURES: dict[str, tuple[list[str], str | None]] = {
    "restored": (["auto_reversed"], "auto_applied"),
    "swipe": (["swipe_retry", "swipe_manual", "swipe_corrected"], "swipe_attempts"),
    # A turn that failed, was cancelled or was deleted at once, then the keys within
    # five seconds. Keys after a good dictation are not in it. Each turn is a row.
    "voice": (["voice_manual"], None),
}
WEEK_OF: Row = {
    "$floor": {
        "$divide": [
            {"$subtract": ["$created_at", SATURDAY.replace(tzinfo=None)]},
            WEEK // timedelta(milliseconds=1),
        ]
    }
}


def _when(test: Row, value: str) -> Row:
    return {"$cond": [test, value, None]}


async def _sums(since: datetime, by: str | Row | None) -> dict[Any, Row]:
    """Return every measure of the released versions, grouped by ``by``."""
    coll = await quality_store.collection()
    seen: Row = {}
    for kind, (missed, of) in MEASURES.items():
        for field in missed:
            seen[f"{kind}_{field}"] = {"$sum": f"${field}"}
        test = {"$gt": [f"${of}", 0]} if of else {"$eq": ["$kind", "voice"]}
        seen[f"{kind}_of"] = {"$sum": f"${of}" if of else {"$cond": [test, 1, 0]}}
        seen[f"{kind}_sessions"] = {"$addToSet": _when(test, "$session_id")}
        seen[f"{kind}_models"] = {"$addToSet": _when(test, "$model")}
    rows = await aggregate(
        coll,
        [
            {
                "$match": {
                    "created_at": {"$gte": since},
                    "app_version": {"$regex": RELEASED},
                }
            },
            {"$group": {"_id": by, **seen}},
        ],
        MAX_ROWS,
    )
    return {row["_id"]: row for row in rows}


def _measure(row: Row | None, kind: str) -> Row:
    row = row or {}
    parts = {name: row.get(f"{kind}_{name}", 0) for name in MEASURES[kind][0]}
    return {
        "missed": sum(parts.values()),
        "parts": parts,
        "of": row.get(f"{kind}_of", 0),
        "sessions": len(set(row.get(f"{kind}_sessions", ())) - {None}),
        "models": len(set(row.get(f"{kind}_models", ())) - {None}),
    }


def _number(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


async def shortfalls(days: int, now: datetime) -> Row:
    """Return the period, each released version in it and the last weeks."""
    since = now - timedelta(days=days)
    this_week = (now - SATURDAY) // WEEK
    # Only weeks the store still holds from their first day.
    kept = timedelta(days=quality_store.RETENTION_DAYS)
    first_week = (now - kept - SATURDAY) // WEEK + 1
    coll = await quality_store.collection()
    total, versions, weeks, oldest = await asyncio.gather(
        _sums(since, None),
        _sums(since, "$app_version"),
        _sums(SATURDAY + first_week * WEEK, WEEK_OF),
        coll.find_one(
            {"app_version": {"$regex": RELEASED}},
            {"created_at": 1},
            sort=[("created_at", 1)],
        ),
    )
    began = utc(oldest["created_at"]) if oldest else None

    def week(number: int, kind: str) -> Row:
        start = SATURDAY + number * WEEK
        partial = number == this_week or began is None or start < began
        return {
            "start": start,
            "partial": partial,
            **_measure(weeks.get(number), kind),
        }

    return {
        "days": days,
        "began": began,
        "kinds": {
            kind: {
                "total": _measure(total.get(None), kind),
                "weeks": [
                    week(number, kind)
                    for number in range(this_week, first_week - 1, -1)
                    if began and SATURDAY + (number + 1) * WEEK > began
                ],
                "versions": [
                    {"version": version, **_measure(versions[version], kind)}
                    for version in sorted(versions, key=_number, reverse=True)
                ],
            }
            for kind in MEASURES
        },
    }
