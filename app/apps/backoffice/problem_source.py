"""Error reports of the apps and services, copied from the error tracker."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import time
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from pymongo.errors import BulkWriteError

from server.config import Settings

from .sources import aggregate, collection, short_error, utc

logger = logging.getLogger(__name__)
EVENTS = "backoffice_problem_events"
SYNC = "backoffice_problem_sync"
APP_PROJECT = "mirza-qalam"  # the keyboard and Qalam apps report to one project
SERVER_PROJECTS = (
    "ai-toolkit",
    "mirza-bot",
    "shop",
    "saas",
    "usso",
    "accounting",
    "media",
    "notification",
)
PAGE = 100
MAX_PAGES = 40
SYNC_EVERY_S = 120.0
READ_LIMIT_S = 15.0  # one project: then keep what was read, and say it is partial
SYNC_LIMIT_S = 40.0  # backstop for a tracker that hangs
TRACKER_KEEPS = timedelta(days=30)
TITLE_LIMIT = 90
DUPLICATE = 11000  # MongoDB's code for a row that is already there

_RELEASE = re.compile(r"^app\.getmirza\.(\w+)@([\w.-]+)\+(\d+)$")
_VARIABLE = re.compile(r"\b[0-9a-f]{8}[0-9a-f-]{4,}\b|\d+")
_NEXT = re.compile(r'<([^>]+)>;\s*rel="next";\s*results="true"')
# "dictation_failed" carries the sentence the person saw; one name for very
# different problems. First match wins.
_DICTATION_REASONS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("raw_text", re.compile(r"متن خام|raw text", re.IGNORECASE)),
    ("no_speech", re.compile(r"صدایی شنیده نشد|No speech", re.IGNORECASE)),
    ("no_credit", re.compile(r"آنلاین شما تمام|اعتبار کافی|credit", re.IGNORECASE)),
    ("signed_out", re.compile(r"وارد نشده|sign(ed)? in", re.IGNORECASE)),
    ("connection", re.compile(r"اتصال|اینترنت|internet|connection", re.IGNORECASE)),
    ("server", re.compile(r"سرور|server", re.IGNORECASE)),
)

_lock = asyncio.Lock()
_last_sync: float | None = None
_last_failed: list[str] = []


def normal_title(text: object) -> str:
    """First line without ids, numbers and settings, so repeats look the same."""
    line = str(text or "").strip().split("\n", 1)[0].split(" (configured", 1)[0]
    return _VARIABLE.sub("N", short_error(line) or "")[:TITLE_LIMIT].strip()


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def app_problem(kind: str, detail: str) -> str:
    """Problem name; a failed dictation is split by what the person was told."""
    if kind != "dictation_failed":
        return kind
    for reason, pattern in _DICTATION_REASONS:
        if pattern.search(detail):
            return f"{kind}.{reason}"
    return kind


def parse_event(project: str, event: dict[str, Any]) -> dict[str, Any] | None:
    """Slim row of one tracker event; None for test builds and second copies."""
    tags = {t["key"]: t["value"] for t in event.get("tags") or []}
    received = utc(event.get("dateReceived"))
    if tags.get("environment") != "production" or received is None:
        return None
    text = str(event.get("title") or event.get("message") or "")
    row: dict[str, Any] = {
        "event_id": str(event["id"]),
        "issue_id": str(event["groupID"]),
        "project": project,
        # The phone's clock can be wrong; an error never happens after it arrives.
        "at": min(utc(event.get("dateCreated")) or received, received),
        "received_at": received,
        "user_id": tags.get("user.id"),
        "device": tags.get("device"),
        "screen": tags.get("screen"),
        "operation_id": tags.get("operation_id"),
    }
    if project != APP_PROJECT:
        title = normal_title(text)
        row |= {
            "source": "server",
            "app": project,
            "kind": "server",
            "key": f"server:{project}.{_digest(title)}",
            "title": title,
            "detail": short_error(text),
        }
        return row

    release = _RELEASE.match(tags.get("release") or "")
    row["source"] = "app"
    row["app"] = release[1] if release else "unknown"
    row["version"] = release[2] if release else None
    row["build"] = int(release[3]) if release else None
    system = (event.get("contexts") or {}).get("os") or {}
    row["os"] = system.get("version")
    kind = tags.get("problem")
    if kind:
        # The app sends each problem as a message and, with an exception, a
        # second time as an error event (AppStart.kt, Report.sink).
        if event.get("type") == "error":
            return None
        detail = text.removeprefix(f"{kind}: ")
        name = app_problem(kind, detail)
        return row | {
            "kind": name,
            "key": f"app:{name}",
            "title": kind,
            "detail": short_error(detail),
        }
    title = normal_title(text)
    return row | {
        "kind": "crash",
        "key": f"app:crash.{_digest(title)}",
        "title": title,
        "detail": short_error(text),
    }


def configured() -> bool:
    """Tell whether the error tracker can be read."""
    return bool(Settings.glitchtip_api_token)


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        headers={
            "Authorization": f"Bearer {Settings.glitchtip_api_token}",
            "User-Agent": "mirza-backoffice",
        },
        timeout=httpx.Timeout(20.0, connect=5.0),
    )


async def _store(rows: list[dict[str, Any]]) -> None:
    """Add the rows that are not stored yet."""
    if not rows:
        return
    events = collection(EVENTS)
    known = await events.distinct(
        "event_id", {"event_id": {"$in": [r["event_id"] for r in rows]}}
    )
    # A page can move while it is read, so the same event may come twice.
    new = {r["event_id"]: r for r in rows if r["event_id"] not in set(known)}
    if not new:
        return
    try:
        await events.insert_many(list(new.values()), ordered=False)
    except BulkWriteError as exc:
        # Another worker stored some of them first; anything else is a failure.
        if any(e.get("code") != DUPLICATE for e in exc.details["writeErrors"]):
            raise


async def _sync_project(client: httpx.AsyncClient, project: str) -> int:
    """Copy events newer than the saved position, which moves only at the end."""
    state = await collection(SYNC).find_one({"_id": project}) or {}
    seen_until = utc(state.get("received_at"))
    base = f"{Settings.glitchtip_api_url}/projects/{Settings.glitchtip_org}/{project}"
    url: str | None = f"{base}/events/?limit={PAGE}"
    rows: list[dict[str, Any]] = []
    newest = seen_until
    oldest: datetime | None = None
    started = datetime.now(UTC)
    deadline = time.monotonic() + READ_LIMIT_S
    complete_since: datetime | None = None
    for _ in range(MAX_PAGES):
        response = await client.get(url)
        response.raise_for_status()
        events = response.json()
        fresh = [
            e
            for e in events
            # ">=": two events can arrive in the same instant; known rows are skipped.
            if seen_until is None
            or (utc(e.get("dateReceived")) or seen_until) >= seen_until
        ]
        for event in fresh:
            received = utc(event.get("dateReceived"))
            if received:
                newest = max(newest or received, received)
                oldest = min(oldest or received, received)
            if row := parse_event(project, event):
                rows.append(row)
        following = _NEXT.search(response.headers.get("Link", ""))
        if len(fresh) < len(events) or not following:
            complete_since = utc(state.get("complete_since")) or started - TRACKER_KEEPS
            break
        url = following[1]
        if time.monotonic() > deadline:
            break
    if complete_since is None:
        # What is older than this walk is missing: the counts must say so.
        complete_since = oldest
        logger.warning(
            "backoffice.problems sync stopped before the end project=%s", project
        )
    await _store(rows)
    await collection(SYNC).update_one(
        {"_id": project},
        {
            "$set": {
                "received_at": newest,
                "synced_at": datetime.now(UTC),
                "complete_since": complete_since,
            }
        },
        upsert=True,
    )
    return len(rows)


async def complete_since() -> dict[str, datetime]:
    """Moment of each project after which no report is missing."""
    states = await collection(SYNC).find({}).to_list(length=50)
    return {s["_id"]: t for s in states if (t := utc(s.get("complete_since")))}


async def newest_builds() -> dict[str, int]:
    """Newest build of each app that has sent any report."""
    rows = await aggregate(
        collection(EVENTS),
        [
            {"$match": {"source": "app", "build": {"$ne": None}}},
            {"$group": {"_id": "$app", "build": {"$max": "$build"}}},
        ],
        50,
    )
    return {row["_id"]: row["build"] for row in rows}


async def sync() -> dict[str, Any]:
    """
    Bring the stored reports up to date, at most once every two minutes.

    A tracker that is down never hides what is already stored: the answer says
    which projects failed and how old the oldest copy is.
    """
    global _last_sync, _last_failed
    if not configured():
        return {"configured": False, "synced_at": None, "failed": []}
    async with _lock:
        projects = (APP_PROJECT, *SERVER_PROJECTS)
        if _last_sync is None or time.monotonic() - _last_sync > SYNC_EVERY_S:
            failed: list[str] = []
            async with _client() as client:
                results = await asyncio.gather(
                    *(
                        asyncio.wait_for(_sync_project(client, p), SYNC_LIMIT_S)
                        for p in projects
                    ),
                    return_exceptions=True,
                )
            for project, result in zip(projects, results, strict=True):
                if isinstance(result, BaseException):
                    failed.append(project)
                    logger.warning(
                        "backoffice.problems sync failed project=%s error=%s",
                        project,
                        type(result).__name__,
                    )
            # A failure waits its turn too: a dead tracker must not slow every read.
            _last_sync, _last_failed = time.monotonic(), failed
            logger.info(
                "backoffice.problems synced rows=%d failed=%d",
                sum(r for r in results if isinstance(r, int)),
                len(failed),
            )
        states = await collection(SYNC).find({}).to_list(length=50)
    times = [t for s in states if (t := utc(s.get("synced_at")))]
    return {
        "configured": True,
        "synced_at": min(times) if times else None,
        "failed": _last_failed,
    }


# Steps of the phone system that say nothing about what the person did.
_NOISE = frozenset({"ui.lifecycle", "device.event", "device.orientation"})
MAX_STEPS = 100  # the app keeps no more


def parse_steps(event: dict[str, Any]) -> list[dict[str, Any]]:
    """Return what happened just before the error, oldest first."""
    crumbs = next(
        (
            e["data"].get("values") or []
            for e in event.get("entries") or []
            if e.get("type") == "breadcrumbs"
        ),
        [],
    )
    steps = []
    for crumb in crumbs:
        category = crumb.get("category") or "log"
        data = crumb.get("data") or {}
        text = crumb.get("message") or data.get("action") or data.get("state")
        if category in _NOISE or not text:
            continue
        if category == "network.event" and data.get("network_type"):
            text = f"{text} {data['network_type']} vpn={bool(data.get('vpn_active'))}"
        steps.append({
            "at": utc(crumb.get("timestamp")),
            "category": category,
            "text": short_error(text),
        })
    return steps[-MAX_STEPS:]


async def read_steps(issue_id: str, event_id: str) -> list[dict[str, Any]] | None:
    """Read the steps before one report; None when the tracker dropped it."""
    url = f"{Settings.glitchtip_api_url}/issues/{issue_id}/events/{event_id}/"
    async with _client() as client:
        response = await client.get(url)
    if response.status_code == httpx.codes.NOT_FOUND:
        return None
    response.raise_for_status()
    return parse_steps(response.json())
