"""What the apps report about a dictation, kept per account for the journey page."""

from __future__ import annotations

import asyncio
import logging
import math
import re
from datetime import UTC, datetime, timedelta
from typing import Any

from pymongo.errors import DuplicateKeyError

from utils.prom import REGISTRY, Counter

from .sources import collection

logger = logging.getLogger(__name__)
EVENTS = "backoffice_journey_events"
SAVE_LIMIT_S = 2.0  # the phone waits for this answer
CLOCK_SLACK = timedelta(days=7)  # a kept report can arrive days later
SAVED = REGISTRY.register(
    Counter(
        "mirza_toolkit_journey_events_total",
        "App reports kept for the back-office journey page.",
        {"outcome": ("stored", "failed")},
    )
)

# Closed list: a field that is not here is never stored. Counts, times and
# fixed words only; no text, no key, no app name.
FIELDS: dict[str, frozenset[str]] = {
    "dictation_timing": frozenset({
        "accepted_by_enter",
        "accepted_during",
        "audio_s",
        "cancel_undone",
        "cancelled",
        "cancelled_during",
        "cleanup_ms",
        "cleanup_ok",
        "failure_reason",
        "handed_on",
        "heard_s",
        "live_text_final",
        "network_type",
        "path",
        "recorded_s",
        "release_to_end_ms",
        "release_to_first_text_ms",
        "release_to_text_ms",
        "restart_after_silence_end_ms",
        "route",
        "status",
        "taken_by_app",
        "task_uid",
        "text_length",
        "transport",
        "unsent_s",
        "vpn_active",
    }),
    "dictation_route_poor": frozenset({
        "failure_reason",
        "next_route",
        "next_transport",
        "route",
        "transport",
    }),
    "voice_to_keys": frozenset({"state"}),
    "voice_to_keys_next": frozenset({"kind", "ms"}),
    "myket_purchase_start": frozenset({"sku"}),
    "myket_purchase_failed": frozenset({"response", "sku"}),
}
_WORD = re.compile(r"^[\w$.:+\- ]{1,64}$", re.ASCII)


def _safe(value: object) -> object | None:
    """Return a number, a yes/no or a short fixed word; None for anything else."""
    if isinstance(value, bool | int):
        return value if abs(value) < 2**53 else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value if isinstance(value, str) and _WORD.match(value) else None


def _moment(value: object, received: datetime) -> datetime:
    """Phone time of the event; the arrival time when the phone's is impossible."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return received
    try:
        at = datetime.fromtimestamp(value / 1000, UTC)
    except (OverflowError, OSError, ValueError):
        return received
    return at if received - CLOCK_SLACK <= at <= received else received


def shape(
    user_id: str, data: dict[str, Any], received: datetime
) -> dict[str, Any] | None:
    """Row to keep of one app report; None when it is not one of ``FIELDS``."""
    event = data.get("event")
    fields = FIELDS.get(event) if isinstance(event, str) else None
    if fields is None:
        return None
    event_id = _safe(data.get("event_id"))
    return {
        "user_id": user_id,
        "event": event,
        # Absent, not null: the unique index is sparse.
        **({"event_id": event_id} if isinstance(event_id, str) else {}),
        "at": _moment(data.get("timestamp"), received),
        "received_at": received,
        "version": _safe(data.get("app_version")),
        "data": {
            name: value
            for name in sorted(fields)
            if (value := _safe(data.get(name))) is not None
        },
    }


async def save(user_id: str, data: dict[str, Any]) -> None:
    """Keep one report. A failure is counted and never reaches the phone."""
    row = shape(user_id, data, datetime.now(UTC))
    if row is None:
        return
    try:
        async with asyncio.timeout(SAVE_LIMIT_S):
            if "event_id" in row:  # the phone repeats a report it is not sure of
                await collection(EVENTS).update_one(
                    {"user_id": user_id, "event_id": row["event_id"]},
                    {"$setOnInsert": row},
                    upsert=True,
                )
            else:
                await collection(EVENTS).insert_one(row)
    except DuplicateKeyError:  # the same report arrived twice in one moment
        pass
    except Exception as exc:
        SAVED.inc(outcome="failed")
        logger.warning("backoffice.journey not stored error=%s", type(exc).__name__)
        return
    SAVED.inc(outcome="stored")
