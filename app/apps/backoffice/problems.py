"""User problems: error reports and failed tasks, grouped for a decision."""

from __future__ import annotations

import asyncio
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from typing import Any

from pymongo.errors import DuplicateKeyError

from utils.billing.attempts import SEGMENTS

from . import problem_source
from .models import BackofficeProblemDecision
from .sources import (
    MESSENGERS,
    SOURCES,
    TASK_TYPES,
    Source,
    aggregate,
    channel_of,
    collection,
    is_dictation,
    short_error,
    status_query,
    utc,
)
from .tasks import TEHRAN

MAX_ROWS = 50_000  # per read; the answer says when it was reached
MAX_REASONS = 6
MAX_PEOPLE = 100
MAX_RECENT = 30
# Where the person met the problem. "server" = shared servers, nobody knows where.
SURFACES = ("keyboard", "bot", "other", "server")
_EVENT_FIELDS = {"_id": 0, "project": 0, "received_at": 0}

Row = dict[str, Any]


def surface_of(row: Row) -> str:
    """Tell the keyboard, the bot, the rest and the shared servers apart."""
    app = row["app"]
    if app in MESSENGERS or app == "mirza-bot":
        return "bot"
    if row["source"] == "server":
        return "server"
    return "keyboard" if app == "keyboard" else "other"


async def _keyboard_users() -> set[str]:
    """People whose keyboard has ever reported to us."""
    found = await asyncio.gather(
        collection("dictation_keyboard_device").distinct("user_id"),
        collection(problem_source.EVENTS).distinct("user_id", {"app": "keyboard"}),
    )
    return {user for users in found for user in users if user}


def _task_app(task_type: str, doc: Row, keyboard_users: set[str]) -> str | None:
    """
    App of a failed task: its channel, or "keyboard" for a keyboard dictation.

    Only the keyboard has the "keyboard_..." actions (rewrite, tidy). A plain
    dictation does not store which app sent it (keyboard and Qalam share the
    path), so it counts for the keyboard when the person is known to have it.
    A live link without an attempt id is a web page or a meeting, not a phone;
    one in "segments" mode is a meeting or Qalam's recorder.
    """
    meta = doc.get("meta_data") or {}
    channel = channel_of(meta)
    if channel in MESSENGERS:
        return channel
    if (
        meta.get("source") == "mirza-keyboard"
        or str(doc.get("prompt_name")).startswith("keyboard_")
        or (
            is_dictation(task_type, doc)
            and (task_type != "transcribe" or meta.get("attempt_id"))
            and meta.get("attempt_mode") != SEGMENTS
            and doc.get("user_id") in keyboard_users
        )
    ):
        return "keyboard"
    return channel


def task_problem(
    task_type: str, doc: Row, keyboard_users: frozenset[str] | set[str] = frozenset()
) -> Row:
    """Shape a failed task like an error report."""
    text = doc.get("error") or doc.get("task_report")
    reason = problem_source.normal_title(text) or "unknown"
    # "Upstream HTTP 429: {...}" and "Upstream HTTP 413: {...}" are one problem.
    code = re.sub(r"[^\w.-]+", "_", reason.split(":", 1)[0].strip())[:60]
    return {
        "source": "task",
        "app": _task_app(task_type, doc, keyboard_users) or "unknown",
        "kind": f"task.{code}",
        "key": f"task:{task_type}.{code}",
        "title": reason,
        "detail": short_error(text),
        "at": utc(doc.get("created_at")),
        "user_id": doc.get("user_id"),
        "task_type": task_type,
        "task_uid": doc.get("uid"),
    }


async def _task_rows(
    source: Source, since: datetime, keyboard_users: set[str]
) -> list[Row]:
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
                "meta_data.source": 1,
                "meta_data.realtime": 1,
                "meta_data.attempt_id": 1,
                "meta_data.attempt_mode": 1,
                "prompt_name": 1,
            },
        )
        .sort("created_at", -1)
        .to_list(length=MAX_ROWS)
    )
    return [task_problem(source.type, doc, keyboard_users) for doc in docs]


async def event_rows(query: Row) -> list[Row]:
    """Return stored error reports that match a query, newest first."""
    rows = (
        await collection(problem_source.EVENTS)
        .find(query, _EVENT_FIELDS)
        .sort("at", -1)
        .to_list(length=MAX_ROWS)
    )
    return [{**row, "at": utc(row["at"])} for row in rows]


async def load_rows(since: datetime) -> list[Row]:
    """All reports and failed tasks since a moment, in one shape."""
    users = await _keyboard_users()
    found = await asyncio.gather(
        event_rows({"at": {"$gte": since}}),
        *(_task_rows(source, since, users) for source in SOURCES),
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
    return _builds([row for row in rows if "-" not in (row.get("version") or "-")])


def in_newest(rows: list[Row], newest: dict[str, int]) -> bool | None:
    """Tell whether the newest public version has it; None when unknown."""
    apps = [app for app in _builds(rows) if app in newest]
    if not apps:
        return None
    public = newest_public(rows)
    if not public:  # on test versions only: neither an old problem nor a public one
        return None
    return any(public.get(app, 0) >= newest[app] for app in apps)


def came_back(decision: BackofficeProblemDecision | None, rows: list[Row]) -> bool:
    """
    Tell whether a problem marked fixed was seen again.

    Phones with an old version keep reporting a fixed problem, so for the apps
    only a build newer than all that existed at the decision counts.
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
    One line of the list: one problem on one surface.

    ``previous`` is None when the period before is not fully stored: no trend
    is better than a wrong one. ``in_newest`` is None for anything but an app.
    """
    latest = max(rows, key=lambda row: row["at"])
    reasons = Counter(problem_source.normal_title(row.get("detail")) for row in rows)
    return {
        "key": key,
        "surface": surface_of(latest),
        "source": latest["source"],
        "kind": latest["kind"],
        "title": latest["title"],
        "task_type": latest.get("task_type"),
        "apps": sorted({row["app"] for row in rows}),
        "count": len(rows),
        "people": _people(rows),
        "unknown_count": sum(not row.get("user_id") for row in rows),
        "previous_count": None if previous is None else len(previous),
        "previous_people": None if previous is None else _people(previous),
        "first_seen": first_seen,
        "last_seen": latest["at"],
        "daily": _daily(rows, days),
        "versions": _versions(rows),
        "in_newest": in_newest(rows, newest),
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


async def _first_seen() -> dict[tuple[str, str], datetime]:
    """First report of each problem on each surface."""
    rows = await aggregate(
        collection(problem_source.EVENTS),
        [
            {
                "$group": {
                    "_id": {"key": "$key", "source": "$source", "app": "$app"},
                    "first": {"$min": "$at"},
                }
            }
        ],
        MAX_ROWS,
    )
    first: dict[tuple[str, str], datetime] = {}
    for row in rows:
        if at := utc(row["first"]):
            place = row["_id"]["key"], surface_of(row["_id"])
            first[place] = min(at, first.get(place, at))
    return first


async def list_problems(days: int, now: datetime) -> Row:
    """Every problem seen in the last ``days`` days."""
    sync = await problem_source.sync()
    start = now - timedelta(days=days)
    before = start - timedelta(days=days)
    rows, complete_since, first_seen, decisions = await asyncio.gather(
        load_rows(before),
        problem_source.complete_since(),
        _first_seen(),
        BackofficeProblemDecision.find({}).to_list(),
    )
    decided = {d.key: d for d in decisions}
    # The same failed task can hit the bot and the keyboard: a line and numbers
    # for each. The decision is about the problem, so they share it.
    current: dict[tuple[str, str], list[Row]] = defaultdict(list)
    previous: dict[tuple[str, str], list[Row]] = defaultdict(list)
    people: dict[str, set[str]] = {surface: set() for surface in SURFACES}
    for row in rows:
        place = surface_of(row)
        (current if row["at"] >= start else previous)[row["key"], place].append(row)
        if row["at"] >= start and row.get("user_id"):
            people[place].add(row["user_id"])

    def complete(row: Row, since: datetime) -> bool:
        # Tasks are kept forever; reports only since the first copy.
        if row["source"] == "task":
            return True
        project = problem_source.APP_PROJECT if row["source"] == "app" else row["app"]
        known = complete_since.get(project)
        return known is not None and known <= since

    labels = day_labels(start, now)
    newest = newest_public(rows)
    items = [
        summarize(
            key,
            group,
            previous.get((key, place), []) if complete(group[0], before) else None,
            days=labels,
            newest=newest,
            first_seen=first_seen.get((key, place))
            if complete(group[0], start)
            else None,
            decision=decided.get(key),
        )
        for (key, place), group in current.items()
    ]
    items.sort(key=lambda i: (i["people"], i["count"]), reverse=True)
    return {
        "items": items,
        "days": days,
        "people": {surface: len(users) for surface, users in people.items()},
        "sync": sync,
        "generated_at": now,
        # An hour of slack: the first copy starts a moment after ``now``.
        "truncated": len(rows) >= MAX_ROWS
        or any(t > start + timedelta(hours=1) for t in complete_since.values()),
    }


async def rows_of(key: str, since: datetime) -> list[Row]:
    """Return the reports or failed tasks of one problem, newest first."""
    source, _, name = key.partition(":")
    if source != "task":
        return await event_rows({"key": key, "at": {"$gte": since}})
    task_type = name.split(".", 1)[0]
    if task_type not in TASK_TYPES:
        return []
    users = await _keyboard_users()
    found = await asyncio.gather(
        *(_task_rows(s, since, users) for s in SOURCES if s.type == task_type)
    )
    rows = [row for group in found for row in group if row["key"] == key]
    return sorted(rows, key=lambda row: row["at"], reverse=True)


async def problem_people(
    key: str, days: int, now: datetime, surface: str | None = None
) -> Row:
    """Who met one problem on one surface (or anywhere), and its newest occurrences."""
    rows = [
        row
        for row in await rows_of(key, now - timedelta(days=days))
        if surface is None or surface_of(row) == surface
    ]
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
        "builds": await problem_source.newest_builds(),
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
