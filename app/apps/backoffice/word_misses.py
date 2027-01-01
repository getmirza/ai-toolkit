"""
Where the person changed the keyboard's work or the keyboard did not help.

Reads the keyboard's word reports (apps.dictation.words). They carry a random
report id, never an account; nothing here joins them to a person.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from typing import Any

from pymongo.asynchronous.collection import AsyncCollection

from apps.dictation import words

from .sources import aggregate, utc

MAX_GROUPS = 200
MAX_SINGLES = 100
EARLY_LETTERS = 5

Row = dict[str, Any]
Words = AsyncCollection[Row]
_COUNTS = {
    "count": {"$sum": 1},
    "installs": {"$addToSet": "$report_id"},
    "last_at": {"$max": "$created_at"},
}


def _minute(value: datetime) -> datetime:
    """Drop the seconds: one phone's batch shares one exact time."""
    return utc(value).replace(second=0, microsecond=0)


async def _totals(coll: Words, match: Row, kind: str | Row = "$kind") -> dict[str, Row]:
    rows = await aggregate(
        coll, [{"$match": match}, {"$group": {"_id": kind, **_COUNTS}}], 20
    )
    return {
        row["_id"]: {"count": row["count"], "installs": len(row["installs"])}
        for row in rows
    }


async def _groups(
    coll: Words, match: Row, fields: dict[str, str], extra: Row
) -> list[Row]:
    """Group the same words; what happened on more phones first."""
    rows = await aggregate(
        coll,
        [
            {"$match": match},
            {"$sort": {"created_at": -1}},
            {"$group": {"_id": fields, **_COUNTS, **extra}},
            {"$set": {"installs": {"$size": "$installs"}}},
            {"$sort": {"installs": -1, "count": -1, "last_at": -1}},
            {"$limit": MAX_GROUPS + 1},
        ],
        MAX_GROUPS + 1,
    )
    return [
        {**row.pop("_id"), **row, "last_at": _minute(row["last_at"])} for row in rows
    ]


async def _singles(coll: Words, match: Row) -> list[Row]:
    rows = (
        await coll
        .find(match, {"_id": 0, "report_id": 0, "id": 0, "at": 0})
        .sort("created_at", -1)
        .to_list(length=MAX_SINGLES + 1)
    )
    return [{**row, "created_at": _minute(row["created_at"])} for row in rows]


async def word_misses(days: int, now: datetime) -> Row:
    """Return the five kinds of miss of the period, each with its counts."""
    since = {"created_at": {"$gte": now - timedelta(days=days)}}
    events, misses = await words.collection(), await words.misses()
    # A word of five letters or more that was not offered by the fifth letter.
    late = {"$gte": ["$letters", EARLY_LETTERS]}
    kind = {
        "$cond": [
            {"$eq": ["$kind", "no_offer"]},
            {"$cond": [late, "late", "never"]},
            "$kind",
        ]
    }
    # The newest report's suggestion lists stand for the word.
    newest = {
        "strips": {"$first": "$strips"},
        "offered_at": {"$first": "$offered_at"},
        "letters": {"$first": "$letters"},
        "app_version": {"$first": "$app_version"},
    }
    no_offer = {**since, "kind": "no_offer"}
    (
        corrections,
        totals,
        restored,
        never,
        late_rows,
        swipe,
        voice,
    ) = await asyncio.gather(
        _totals(events, since),
        _totals(misses, since, kind),
        _groups(
            events,
            {**since, "kind": "restore"},
            {"typed": "$typed", "suggested": "$suggested"},
            {},
        ),
        _groups(
            misses,
            {**no_offer, "letters": {"$lt": EARLY_LETTERS}},
            {"word": "$word"},
            newest,
        ),
        _groups(
            misses,
            {**no_offer, "letters": {"$gte": EARLY_LETTERS}},
            {"word": "$word"},
            newest,
        ),
        _singles(misses, {**since, "kind": "swipe_fix"}),
        _singles(misses, {**since, "kind": "voice_fix"}),
    )
    none = {"count": 0, "installs": 0}

    def answer(total: Row | None, rows: list[Row], most: int) -> Row:
        return {**(total or none), "items": rows[:most], "truncated": len(rows) > most}

    return {
        "days": days,
        "corrections": corrections.get("auto_correct", none),
        # False until the first keyboard that records them has reported, ever:
        # "nothing recorded yet" is not "nothing went wrong".
        "recording": await misses.find_one({}, {"_id": 1}) is not None,
        "kinds": {
            "restored": answer(corrections.get("restore"), restored, MAX_GROUPS),
            "never": answer(totals.get("never"), never, MAX_GROUPS),
            "swipe": answer(totals.get("swipe_fix"), swipe, MAX_SINGLES),
            "voice": answer(totals.get("voice_fix"), voice, MAX_SINGLES),
            "late": answer(totals.get("late"), late_rows, MAX_GROUPS),
        },
    }
