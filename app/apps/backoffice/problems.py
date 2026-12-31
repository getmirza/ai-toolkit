"""User problems: error reports and failed tasks, grouped for a decision."""

from __future__ import annotations

import asyncio
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from typing import Any

from pymongo.errors import DuplicateKeyError

from . import problem_source
from .models import BackofficeProblemDecision
from .sources import (
    SOURCES,
    TASK_TYPES,
    Source,
    aggregate,
    channel_of,
    collection,
    short_error,
    status_query,
    utc,
)
from .tasks import TEHRAN

MAX_ROWS = 50_000  # per read; the answer says when it was reached
MAX_REASONS = 6
MAX_PEOPLE = 100
MAX_RECENT = 30
KEPT = timedelta(days=90)  # how long reports are stored (see the model)
_EVENT_FIELDS = {"_id": 0, "project": 0, "received_at": 0}

Row = dict[str, Any]


def task_problem(task_type: str, doc: Row) -> Row:
    """Shape a failed task like an error report."""
    text = doc.get("error") or doc.get("task_report")
    reason = problem_source.normal_title(text) or "unknown"
    # "Upstream HTTP 429: {...}" and "Upstream HTTP 413: {...}" are one problem.
    code = re.sub(r"[^\w.-]+", "_", reason.split(":", 1)[0].strip())[:60]
    return {
        "source": "task",
        "app": channel_of(doc.get("meta_data")) or "unknown",
        "kind": f"task.{code}",
        "key": f"task:{task_type}.{code}",
        "title": reason,
        "detail": short_error(text),
        "at": utc(doc.get("created_at")),
        "user_id": doc.get("user_id"),
        "task_type": task_type,
        "task_uid": doc.get("uid"),
    }


async def _task_rows(source: Source, since: datetime) -> list[Row]:
    docs = (
        await collection(source.collection)
        .find(
            {
                "is_deleted": {"$ne": True},
                "created_at": {"$gte": since},
                **source.extra,
                **status_query("error"),
            },
            {
                "_id": 0,
                "uid": 1,
                "user_id": 1,
                "error": 1,
                "task_report": 1,
                "created_at": 1,
                "meta_data.platform": 1,
                "meta_data.client": 1,
            },
        )
        .sort("created_at", -1)
        .to_list(length=MAX_ROWS)
    )
    return [task_problem(source.type, doc) for doc in docs]


async def _event_rows(query: Row) -> list[Row]:
    rows = (
        await collection(problem_source.EVENTS)
        .find(query, _EVENT_FIELDS)
        .sort("at", -1)
        .to_list(length=MAX_ROWS)
    )
    return [{**row, "at": utc(row["at"])} for row in rows]


async def load_rows(since: datetime) -> list[Row]:
    """All reports and failed tasks since a moment, in one shape."""
    found = await asyncio.gather(
        _event_rows({"at": {"$gte": since}}),
        *(_task_rows(source, since) for source in SOURCES),
    )
    return [row for rows in found for row in rows]


def _people(rows: list[Row]) -> int:
    return len({row["user_id"] for row in rows if row.get("user_id")})


def _builds(rows: list[Row]) -> dict[str, int]:
    """Newest build of each app among the rows."""
    builds: dict[str, int] = {}
    for row in rows:
        if build := row.get("build"):
            builds[row["app"]] = max(build, builds.get(row["app"], 0))
    return builds


def newest_public(rows: list[Row]) -> dict[str, int]:
    """
    Newest build of each app that everybody can have.

    A test version (1.2.15-alpha2) is on a few phones only; against it every
    problem would look like an old one.
    """
    return _builds(rows) | _builds([
        row for row in rows if "-" not in (row.get("version") or "-")
    ])


def came_back(decision: BackofficeProblemDecision | None, rows: list[Row]) -> bool:
    """
    Tell whether a problem marked fixed was seen again.

    Phones with an old version keep reporting a fixed problem, so for the apps
    only a build newer than the ones that had it counts.
    """
    if decision is None or decision.state != "fixed":
        return False
    decided_at = utc(decision.decided_at)
    return any(
        row["at"] > decided_at
        and (
            row["source"] != "app"
            or (row.get("build") or 0) > decision.builds.get(row["app"], 0)
        )
        for row in rows
    )


def decision_view(decision: BackofficeProblemDecision | None) -> Row | None:
    """Return the decision as the page shows it."""
    if decision is None:
        return None
    return {
        "state": decision.state,
        "note": decision.note,
        "decided_at": utc(decision.decided_at),
    }


def _versions(rows: list[Row]) -> list[Row]:
    grouped: dict[tuple[str, int], list[Row]] = defaultdict(list)
    for row in rows:
        if row.get("build"):
            grouped[row["app"], row["build"]].append(row)
    return [
        {
            "app": app,
            "version": group[0]["version"],
            "build": build,
            "count": len(group),
            "people": _people(group),
        }
        for (app, build), group in sorted(
            grouped.items(), key=lambda item: item[0][1], reverse=True
        )
    ]


def _daily(rows: list[Row], days: list[str]) -> list[Row]:
    grouped: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        grouped[row["at"].astimezone(TEHRAN).date().isoformat()].append(row)
    return [
        {"date": day, "count": len(grouped[day]), "people": _people(grouped[day])}
        for day in days
    ]


def summarize(
    key: str,
    rows: list[Row],
    previous: list[Row] | None,
    *,
    days: list[str],
    newest: dict[str, int],
    first_seen: datetime | None,
    decision: BackofficeProblemDecision | None,
) -> Row:
    """
    One line of the list.

    ``previous`` is None when the period before is not fully stored: no trend
    is better than a wrong one. ``in_newest`` is None for anything but an app.
    """
    latest = max(rows, key=lambda row: row["at"])
    builds = _builds(rows)
    reasons = Counter(problem_source.normal_title(row.get("detail")) for row in rows)
    return {
        "key": key,
        "source": latest["source"],
        "kind": latest["kind"],
        "title": latest["title"],
        "task_type": latest.get("task_type"),
        "apps": sorted({row["app"] for row in rows}),
        "count": len(rows),
        "people": _people(rows),
        "previous_count": None if previous is None else len(previous),
        "previous_people": None if previous is None else _people(previous),
        "first_seen": first_seen,
        "last_seen": latest["at"],
        "daily": _daily(rows, days),
        "versions": _versions(rows),
        "in_newest": (
            any(build >= newest[app] for app, build in builds.items())
            if builds
            else None
        ),
        "reasons": [
            {"text": text, "count": count}
            for text, count in reasons.most_common(MAX_REASONS)
            if text
        ],
        "decision": decision_view(decision),
        "came_back": came_back(decision, rows),
    }


def day_labels(start: datetime, now: datetime) -> list[str]:
    """Tehran dates from ``start`` to ``now``, both included."""
    first, last = start.astimezone(TEHRAN).date(), now.astimezone(TEHRAN).date()
    return [
        (first + timedelta(days=n)).isoformat() for n in range((last - first).days + 1)
    ]


async def _stored_since() -> datetime | None:
    row = await collection(problem_source.EVENTS).find_one(
        {}, {"received_at": 1}, sort=[("received_at", 1)]
    )
    return utc(row["received_at"]) if row else None


async def _first_seen() -> dict[str, datetime | None]:
    rows = await aggregate(
        collection(problem_source.EVENTS),
        [{"$group": {"_id": "$key", "first": {"$min": "$at"}}}],
        MAX_ROWS,
    )
    return {row["_id"]: utc(row["first"]) for row in rows}


async def list_problems(days: int, now: datetime) -> Row:
    """Every problem seen in the last ``days`` days."""
    sync = await problem_source.sync()
    start = now - timedelta(days=days)
    before = start - timedelta(days=days)
    rows, stored_since, first_seen, decisions = await asyncio.gather(
        load_rows(before),
        _stored_since(),
        _first_seen(),
        BackofficeProblemDecision.find({}).to_list(),
    )
    decided = {d.key: d for d in decisions}
    current: dict[str, list[Row]] = defaultdict(list)
    previous: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        (current if row["at"] >= start else previous)[row["key"]].append(row)
    # Tasks are kept forever; reports only since the first copy.
    reports_complete = stored_since is not None and stored_since <= before
    labels = day_labels(start, now)
    newest = newest_public(rows)
    items = [
        summarize(
            key,
            group,
            previous.get(key, [])
            if reports_complete or group[0]["source"] == "task"
            else None,
            days=labels,
            newest=newest,
            first_seen=first_seen.get(key),
            decision=decided.get(key),
        )
        for key, group in current.items()
    ]
    items.sort(key=lambda i: (i["people"], i["count"]), reverse=True)
    users = [row for group in current.values() for row in group]
    return {
        "items": items,
        "days": days,
        "people": _people(users),
        "sync": sync,
        "generated_at": now,
        "truncated": len(rows) >= MAX_ROWS,
    }


async def rows_of(key: str, since: datetime) -> list[Row]:
    """Return the reports or failed tasks of one problem, newest first."""
    source, _, name = key.partition(":")
    if source != "task":
        return await _event_rows({"key": key, "at": {"$gte": since}})
    task_type = name.split(".", 1)[0]
    if task_type not in TASK_TYPES:
        return []
    found = await asyncio.gather(
        *(_task_rows(s, since) for s in SOURCES if s.type == task_type)
    )
    rows = [row for group in found for row in group if row["key"] == key]
    return sorted(rows, key=lambda row: row["at"], reverse=True)


async def problem_people(key: str, days: int, now: datetime) -> Row:
    """Who met one problem, and its newest occurrences."""
    rows = await rows_of(key, now - timedelta(days=days))
    grouped: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        if row.get("user_id"):
            grouped[row["user_id"]].append(row)
    people: list[Row] = [
        {
            "user_id": user_id,
            "count": len(group),
            "last_at": group[0]["at"],
            "app": group[0]["app"],
            "version": group[0].get("version"),
            "device": group[0].get("device"),
            "os": group[0].get("os"),
        }
        for user_id, group in grouped.items()
    ]
    people.sort(key=lambda p: p["count"], reverse=True)
    return {
        "people": people[:MAX_PEOPLE],
        "people_total": len(people),
        "recent": rows[:MAX_RECENT],
    }


async def decide(
    key: str, state: str | None, note: str | None, admin_user_id: str, now: datetime
) -> Row | None:
    """Save the decision on a problem, or take it back when ``state`` is None."""
    current = await BackofficeProblemDecision.find_one({"key": key})
    if state is None:
        if current is not None:
            await current.delete()
        return None
    values: Row = {
        "state": state,
        "note": note or None,
        "admin_user_id": admin_user_id,
        "decided_at": now,
        "builds": _builds(await rows_of(key, now - KEPT)),
    }
    if current is None:
        try:
            created = BackofficeProblemDecision(key=key, **values)
            return decision_view(await created.insert())
        except DuplicateKeyError:  # another admin decided in the same moment
            current = await BackofficeProblemDecision.find_one({"key": key})
    for name, value in values.items():
        setattr(current, name, value)
    return decision_view(await current.save())
