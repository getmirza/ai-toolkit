"""Write, find and print request events."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Iterable, Mapping
from typing import Any

from pydantic import ValidationError

from utils.prom import REGISTRY, Counter
from utils.tracing import get_trace_id, sanitize_trace_id

from .models import RequestEvent
from .schemas import RequestEventCreate

logger = logging.getLogger(__name__)
SERVICE = "ai-toolkit"
MAX_EVENTS = 2000
MAX_CHILD_DEPTH = 3
_REF8 = re.compile(r"^[0-9a-f]{8}$")
_NAME = re.compile(r"[a-z0-9][a-z0-9_.:-]{0,63}")
_BARE_KINDS = ("task", "purchase", "case", "usage")

EVENTS_TOTAL = REGISTRY.register(
    Counter(
        "mirza_toolkit_trace_events_total",
        "Request events written or dropped (a drop never fails the request).",
        {"outcome": ("written", "dropped")},
    )
)
_pending: set[asyncio.Task[None]] = set()


async def record(events: Iterable[RequestEventCreate | Mapping[str, Any]]) -> int:
    """Validate and insert events; return how many were written."""
    rows = [
        RequestEvent(**(e.model_dump() if isinstance(e, RequestEventCreate) else e))
        for e in events
    ]
    if rows:
        await RequestEvent.insert_many(rows)
        EVENTS_TOTAL.inc(len(rows), outcome="written")
    return len(rows)


async def _write(event: RequestEventCreate) -> None:
    try:
        await record([event])
    except Exception:
        EVENTS_TOTAL.inc(outcome="dropped")
        logger.warning("trace event dropped step=%s", event.step, exc_info=True)


def emit(step: str, *, trace_id: str | None = None, **fields: object) -> None:
    """
    Record one ai-toolkit step in the background; never raises, never waits.

    Uses the active trace when ``trace_id`` is not given; without either the
    step is not recorded (there is no request to attach it to).
    """
    try:
        trace = sanitize_trace_id(trace_id) or get_trace_id()
        if not trace:
            return
        clean = {k: v for k, v in fields.items() if v is not None}
        if not _NAME.fullmatch(str(clean.get("client", "-"))):
            clean.pop("client", None)  # caller-supplied label; keep the event
        for key, limit in (("detail", 300), ("model", 128)):
            if key in clean:
                clean[key] = str(clean[key])[:limit]
        event = RequestEventCreate(trace_id=trace, service=SERVICE, step=step, **clean)
        task = asyncio.get_running_loop().create_task(_write(event))
    except (ValidationError, RuntimeError, ValueError):
        EVENTS_TOTAL.inc(outcome="dropped")
        logger.warning("trace event invalid step=%s", step, exc_info=True)
        return
    _pending.add(task)
    task.add_done_callback(_pending.discard)


async def drain() -> None:
    """Wait for background writes (tests and graceful shutdown)."""
    while _pending:
        await asyncio.gather(*list(_pending), return_exceptions=True)


async def resolve(handle: str) -> list[str]:
    """
    Return trace ids for any handle, oldest first.

    A trace id, the 8-character code users see, ``kind:value`` (task, msg,
    purchase, case, usage, user), or a bare task/purchase uid or case number.
    """
    handle = handle.strip()
    if trace := sanitize_trace_id(handle):
        return [trace]
    lowered = handle.lower()
    if _REF8.fullmatch(lowered):
        query: dict[str, Any] = {"trace_id": {"$regex": f"{lowered}$"}}
    elif ":" in handle:
        query = {"refs": handle}
    else:
        query = {"refs": {"$in": [f"{kind}:{handle}" for kind in _BARE_KINDS]}}
    rows = (
        await RequestEvent
        .get_pymongo_collection()
        .find(query, {"trace_id": 1, "ts": 1})
        .sort("ts", 1)
        .to_list(length=500)
    )
    seen: dict[str, None] = {}
    for row in rows:
        seen.setdefault(row["trace_id"], None)
    return list(seen)[:20]


async def events_for(trace_id: str) -> list[dict[str, Any]]:
    """Events of a trace and of the traces it started (buttons, chains)."""
    collection = RequestEvent.get_pymongo_collection()
    found: list[dict[str, Any]] = []
    level, seen = [trace_id], {trace_id}
    for _ in range(MAX_CHILD_DEPTH + 1):
        if not level or len(found) >= MAX_EVENTS:
            break
        rows = await collection.find({"trace_id": {"$in": level}}, {"_id": 0}).to_list(
            length=MAX_EVENTS
        )
        found.extend(rows)
        children = await collection.distinct(
            "trace_id", {"parent_trace_id": {"$in": level}}
        )
        level = [c for c in children if c not in seen]
        seen.update(level)
    found.sort(key=lambda e: e["ts"])
    return found[:MAX_EVENTS]


def _field(value: object) -> str:
    return "-" if value is None or value == "" else str(value)


def render(events: list[dict[str, Any]]) -> str:
    """
    One event per line, whitespace separated, ``-`` for empty fields.

    Columns: time  trace(8)  +offset_s  service  step  status  duration_ms
    model  tokens(in/out)  cost  refs(,)  detail. ``detail`` is last because
    it may contain spaces; ``cut``/``awk`` can rely on the rest.
    """
    if not events:
        return ""
    start = events[0]["ts"]
    lines = []
    for e in events:
        tokens = (
            f"{_field(e.get('tokens_in'))}/{_field(e.get('tokens_out'))}"
            if e.get("tokens_in") is not None or e.get("tokens_out") is not None
            else "-"
        )
        cost = e.get("cost")
        lines.append(
            " ".join([
                e["ts"].strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
                e["trace_id"].replace("-", "")[-8:],
                f"+{(e['ts'] - start).total_seconds():.3f}s",
                e["service"],
                e["step"],
                e["status"],
                _field(e.get("duration_ms")),
                _field(e.get("model")),
                tokens,
                "-" if cost is None else f"{cost:g}",
                ",".join(e.get("refs") or []) or "-",
                _field(e.get("detail")),
            ])
        )
    return "\n".join(lines) + "\n"
