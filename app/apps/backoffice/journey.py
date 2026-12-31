"""One person's way through Mirza: what they did, in order, and where it failed."""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from datetime import date, datetime, time, timedelta
from typing import Any

from . import journey_store, problem_source, problems
from .sources import (
    SOURCES,
    UNFUNDED,
    Source,
    channel_of,
    collection,
    short_error,
    shown_status,
    utc,
)
from .tasks import TEHRAN

logger = logging.getLogger(__name__)
KEPT_DAYS = 30
MAX_ROWS = 20_000
# One dictation sends several records, moments apart.
SAME_DICTATION = timedelta(seconds=4)
TASK_NEAR = timedelta(seconds=10)
PROBLEM_NEAR = timedelta(seconds=8)
NEXT_KEY = timedelta(seconds=120)
MAX_STEP_REPORTS = 40
STEP_READERS = 6
STEPS_LIMIT_S = 15.0
# Steps that say what the person did or saw; "log" lines are technical.
STEP_KINDS = frozenset({"action", "screen", "app.lifecycle", "network.event"})

Row = dict[str, Any]

# Which of the records of one dictation a row is. Two of the same part can
# never belong to one dictation.
_PARTS = (
    ("accepted", "accepted_by_enter"),
    ("undone", "cancel_undone"),
    ("cancelled", "cancelled"),
    ("early", "live_text_final"),
    ("finished", "release_to_text_ms"),
    ("link", "path"),
    ("handed_on", "handed_on"),
    ("restart", "restart_after_silence_end_ms"),
)


def _part(data: Row) -> str | None:
    return next((part for part, name in _PARTS if name in data), None)


def _outcome(data: Row) -> str:
    """How the dictation ended for the person."""
    if data.get("cancelled"):
        return "cancelled"
    # Words were already in the field: what the link did later was not felt.
    if data.get("accepted_by_enter") or data.get("taken_by_app"):
        return "ok"
    if data.get("failure_reason") == "no_speech":
        return "no_speech"
    if data.get("status") == "failed":
        return "failed"
    if "release_to_text_ms" in data or data.get("status") in ("ok", "degraded"):
        return "ok"
    if data.get("live_text_final") == "failed":
        return "partial"  # the live words stayed, the better text did not come
    if data.get("live_text_final") in ("same", "replaced", "dropped"):
        return "ok"
    if data.get("status") == "abandoned":
        return "cancelled"
    return "unknown"


def _dictation(row: Row) -> Row:
    return {
        "kind": "dictation",
        "at": row["at"],
        "version": row.get("version"),
        "data": {},
        "parts": set(),
        "last": row["at"],
        "task": None,
        "problems": [],
    }


def group_dictations(rows: list[Row]) -> list[Row]:
    """Join the records of each dictation; ``rows`` are oldest first."""
    groups: list[Row] = []
    for row in rows:
        data = row["data"]
        part = _part(data)
        if part is None:
            continue
        current = groups[-1] if groups else None
        if (
            current is None
            or row["at"] - current["last"] > SAME_DICTATION
            or part in current["parts"]
        ):
            current = _dictation(row)
            groups.append(current)
        current["parts"].add(part)
        current["last"] = row["at"]
        current["data"].update(data)
    return [g for g in groups if g["parts"] - {"restart", "handed_on"}]


def _is_dictation(task_type: str, doc: Row) -> bool:
    """Tell whether a task is a dictation or its tidy, not work of its own."""
    meta = doc.get("meta_data") or {}
    if task_type == "transcribe":
        return bool(meta.get("realtime")) or meta.get("source") == "mirza-keyboard"
    return meta.get("source") == "dictation" and str(doc.get("prompt_name")).startswith(
        "cleanup"
    )


def attach_tasks(dictations: list[Row], tasks: list[Row]) -> list[Row]:
    """
    Give each dictation its server task; return the tasks that are left.

    A dictation with a task but no record of the app (older versions, or the
    person switched usage reports off) becomes a dictation of its own.
    """
    by_uid = {uid: d for d in dictations if (uid := d["data"].get("task_uid"))}
    left: list[Row] = []
    alone: list[Row] = []
    for task in tasks:
        if not task["dictation"]:
            left.append(task)
            continue
        if task["type"] != "transcribe":  # the tidy after it: only its failure matters
            if task["status"] in ("error", UNFUNDED):
                left.append(task)
            continue
        found = by_uid.get(task["uid"]) or min(
            (
                d
                for d in dictations
                if d["task"] is None
                and "task_uid" not in d["data"]
                and abs(d["at"] - task["at"]) <= TASK_NEAR
            ),
            key=lambda d: abs(d["at"] - task["at"]),
            default=None,
        )
        if found is None:
            found = _dictation(task)
            alone.append(found)
        found["task"] = task
    dictations.extend(alone)
    return left


def attach_problems(dictations: list[Row], reports: list[Row]) -> list[Row]:
    """Put each dictation report on its dictation; return the ones left alone."""
    left = []
    for report in reports:
        near = [
            d
            for d in dictations
            if report["kind"].startswith("dictation_")
            # Old audio sent again: not the dictation that happens to be near.
            and not report["kind"].startswith("dictation_recovery")
            and d["at"] - timedelta(seconds=_seconds(d) or 0) - PROBLEM_NEAR
            <= report["at"]
            <= d["last"] + PROBLEM_NEAR
        ]
        if near:
            min(near, key=lambda d: abs(d["at"] - report["at"]))["problems"].append(
                report
            )
        else:
            left.append(report)
    return left


def _seconds(dictation: Row) -> float | None:
    data, task = dictation["data"], dictation["task"] or {}
    for value in (data.get("audio_s"), task.get("seconds"), data.get("recorded_s")):
        if isinstance(value, int | float):
            return value
    return None


def _dictation_view(dictation: Row) -> Row:
    data, task = dictation["data"], dictation["task"]
    outcome = _outcome(data)
    if outcome == "unknown" and task is not None:
        # The server finished; nothing says the words reached the field.
        outcome = "server_done" if task["status"] == "completed" else "failed"
    if any(p["kind"].startswith("dictation_failed") for p in dictation["problems"]):
        # The person saw an error message.
        told = {p["kind"].partition(".")[2] for p in dictation["problems"]}
        if "no_speech" in told:
            outcome = "no_speech"
        else:
            outcome = "partial" if "raw_text" in told else "failed"
    stopped = None
    if data.get("accepted_by_enter"):
        stopped = "enter"
    elif data.get("taken_by_app"):
        stopped = "sent"
    return {
        "kind": "dictation",
        "at": dictation["at"],
        "outcome": outcome,
        "trouble": outcome in ("failed", "no_speech", "partial"),
        "version": dictation["version"],
        "seconds": _seconds(dictation),
        "characters": data.get("text_length"),
        "wait_ms": data.get("release_to_text_ms"),
        "stopped": stopped,
        "undone": bool(data.get("cancel_undone")),
        "replaced": data.get("live_text_final") == "replaced",
        "path": data.get("path"),
        "route": data.get("route"),
        "network": data.get("network_type"),
        "vpn": data.get("vpn_active"),
        "reason": data.get("failure_reason") or (task or {}).get("error"),
        "task_uid": task["uid"] if task else None,
        "problems": [_problem_view(p) for p in dictation["problems"]],
    }


def _problem_view(row: Row) -> Row:
    names = ("source", "app", "title", "detail", "version", "device", "os", "event_id")
    return {
        "kind": "problem",
        "at": row["at"],
        "problem": row["kind"],
        "key": row["key"],
        "trouble": True,
        **{name: row.get(name) for name in names},
    }


def _task_view(task: Row) -> Row:
    return {
        "kind": "task",
        "trouble": task["status"] in ("error", UNFUNDED),
        **{k: v for k, v in task.items() if k not in ("dictation", "version")},
    }


def _signal_views(rows: list[Row]) -> list[Row]:
    """Voice to typing, a change of route, a purchase: one line each."""
    views: list[Row] = []
    switch: Row | None = None
    for row in rows:
        event, data = row["event"], row["data"]
        view = {"at": row["at"], "version": row.get("version"), "trouble": False}
        if event == "voice_to_keys":
            state = str(data.get("state") or "").rpartition("$")[2].lower()
            switch = {"kind": "to_keys", **view, "during": state or None, "next": None}
            views.append(switch)
        elif event == "voice_to_keys_next":
            if switch and row["at"] - switch["at"] <= NEXT_KEY:
                switch["next"] = data.get("kind")
            switch = None
        elif event == "dictation_route_poor":
            views.append({
                "kind": "route",
                **view,
                "reason": data.get("failure_reason"),
                "route": data.get("next_route"),
            })
        elif event.startswith("myket_purchase"):
            failed = event.endswith("failed")
            views.append({
                "kind": "purchase",
                **view,
                "failed": failed,
                "trouble": failed,
            })
    return views


def build(signals: list[Row], tasks: list[Row], reports: list[Row]) -> list[Row]:
    """Everything one person did, oldest first."""
    signals = sorted(signals, key=lambda r: r["at"])
    dictations = group_dictations([
        r for r in signals if r["event"] == "dictation_timing"
    ])
    left_tasks = attach_tasks(dictations, tasks)
    left_reports = attach_problems(dictations, reports)
    items = [
        *(_dictation_view(d) for d in dictations),
        *(_task_view(t) for t in left_tasks),
        *(_problem_view(r) for r in left_reports),
        *_signal_views(signals),
    ]
    return sorted(items, key=lambda i: i["at"])


async def _signals(user_id: str, since: datetime) -> list[Row]:
    rows = (
        await collection(journey_store.EVENTS)
        .find({"user_id": user_id, "at": {"$gte": since}}, {"_id": 0})
        .sort("at", -1)
        .to_list(length=MAX_ROWS)
    )
    return [{**row, "at": utc(row["at"])} for row in rows]


async def _tasks(source: Source, user_id: str, since: datetime) -> list[Row]:
    docs = (
        await collection(source.collection)
        .find(
            {
                "user_id": user_id,
                "created_at": {"$gte": since},
                "is_deleted": {"$ne": True},
                **source.extra,
            },
            {
                "_id": 0,
                "uid": 1,
                "created_at": 1,
                "task_status": 1,
                "error": 1,
                "task_report": 1,
                "prompt_name": 1,
                "audio_duration_seconds": 1,
                "meta_data.platform": 1,
                "meta_data.client": 1,
                "meta_data.source": 1,
                "meta_data.realtime": 1,
                "meta_data.app_version": 1,
            },
        )
        .sort("created_at", -1)
        .to_list(length=MAX_ROWS)
    )
    rows = []
    for doc in docs:
        status = shown_status(doc)
        failed = status in ("error", UNFUNDED)
        meta = doc.get("meta_data") or {}
        rows.append({
            "type": source.type,
            "uid": doc.get("uid"),
            "at": utc(doc.get("created_at")),
            "status": status,
            "channel": channel_of(meta),
            "prompt": doc.get("prompt_name"),
            "seconds": doc.get("audio_duration_seconds"),
            "error": short_error(doc.get("error") or doc.get("task_report"))
            if failed
            else None,
            # The failure under the name the problems page uses for it.
            "problem": problems.task_problem(source.type, doc)["kind"]
            if failed
            else None,
            "version": meta.get("app_version"),
            "dictation": _is_dictation(source.type, doc),
        })
    return rows


async def _versions(user_id: str, since: datetime) -> list[Row]:
    """First start of each keyboard version on the person's phones."""
    docs = (
        await collection("dictation_keyboard_device")
        .find({"user_id": user_id}, {"_id": 0, "versions": 1})
        .to_list(length=20)
    )
    return [
        {"kind": "version", "at": at, "version": v.get("version"), "trouble": False}
        for doc in docs
        for v in doc.get("versions") or []
        if (at := utc(v.get("at"))) and at >= since
    ]


def _step(raw: Row) -> Row | None:
    """One step without its details: those can name the app the person was in."""
    kind, words = raw["category"], str(raw["text"]).split(" ")
    if kind not in STEP_KINDS or raw["at"] is None:
        return None
    detail = " ".join(words[1:]) if kind == "network.event" else None
    return {
        "kind": "step",
        "at": raw["at"],
        "category": kind,
        "text": f"{words[0]} {detail}" if detail else words[0],
        "trouble": False,
    }


async def _steps(
    reports: list[Row], start: datetime, end: datetime
) -> tuple[list[Row], bool]:
    """
    Read the steps of one day from the error reports; tell if all were read.

    The app sends its last steps only with a report, so a day without a report
    has none. Reports close in time repeat the same steps.
    """
    # A report of the next hours still carries steps of this day.
    wanted = [
        r
        for r in reports
        if r["source"] == "app" and start <= r["at"] < end + timedelta(hours=12)
    ]
    gate = asyncio.Semaphore(STEP_READERS)

    async def read(report: Row) -> list[Row]:
        async with gate:
            found = await problem_source.read_steps(
                report["issue_id"], report["event_id"]
            )
        return found or []

    found = await asyncio.gather(
        *(
            asyncio.wait_for(read(report), STEPS_LIMIT_S)
            for report in wanted[:MAX_STEP_REPORTS]
        ),
        return_exceptions=True,
    )
    failed = sum(isinstance(r, BaseException) for r in found)
    if failed:
        logger.warning("backoffice.journey steps not read failed=%d", failed)
    steps: dict[tuple[datetime, str], Row] = {}
    for rows in found:
        for raw in rows if isinstance(rows, list) else []:
            step = _step(raw)
            if step and start <= step["at"] < end:
                steps[step["at"], step["text"]] = step
    return list(steps.values()), not failed and len(wanted) <= MAX_STEP_REPORTS


def _day(at: datetime) -> str:
    return at.astimezone(TEHRAN).date().isoformat()


async def journey(user_id: str, day: date | None, now: datetime) -> Row:
    """
    One day of one person, and how busy each of the last days was.

    Without ``day`` the newest day with any activity is shown.
    """
    since = datetime.combine(
        now.astimezone(TEHRAN).date() - timedelta(days=KEPT_DAYS - 1), time(), TEHRAN
    )
    sync = await problem_source.sync()
    signals, reports, versions, *found = await asyncio.gather(
        _signals(user_id, since),
        problems.event_rows({"user_id": user_id, "at": {"$gte": since}}),
        _versions(user_id, since),
        *(_tasks(source, user_id, since) for source in SOURCES),
    )
    tasks = [task for rows in found for task in rows]
    items = [*build(signals, tasks, reports), *versions]
    by_day: dict[str, list[Row]] = defaultdict(list)
    for item in items:
        by_day[_day(item["at"])].append(item)
    chosen = day.isoformat() if day else max(by_day, default=_day(now))
    start = datetime.combine(date.fromisoformat(chosen), time(), TEHRAN)
    steps, complete = await _steps(reports, start, start + timedelta(days=1))
    return {
        "user_id": user_id,
        "date": chosen,
        "days": [
            {
                "date": label,
                "count": len(by_day[label]),
                "trouble": sum(i["trouble"] for i in by_day[label]),
            }
            for label in problems.day_labels(since, now)
        ],
        "items": sorted([*by_day[chosen], *steps], key=lambda i: i["at"]),
        "steps_complete": complete,
        # App reports are kept since this moment; before it only tasks show.
        "signals_since": await _signals_since(),
        "truncated": any(len(rows) >= MAX_ROWS for rows in (signals, reports, *found)),
        "sync": sync,
    }


async def _signals_since() -> datetime | None:
    first = await collection(journey_store.EVENTS).find_one(
        {}, {"received_at": 1}, sort=[("received_at", 1)]
    )
    return utc(first["received_at"]) if first else None
