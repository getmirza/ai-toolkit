"""Where back-office data lives: task collections, channels, costs, clipping."""

from __future__ import annotations

import inspect
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, cast
from urllib.parse import urlsplit

from pymongo.asynchronous.collection import AsyncCollection

from apps.transcribe.models import TranscribeTask

TASK_TYPES = ("transcribe", "ocr", "promptic", "webpage", "youtube")
# Longest text returned in one field (result, input, log message).
TEXT_LIMIT = 20_000
ERROR_LIMIT = 200
_URL = re.compile(r"https?://\S+")


@dataclass(frozen=True)
class Source:
    """One collection that holds tasks of one type."""

    type: str
    collection: str
    extra: dict[str, Any] = field(default_factory=dict)


# promptic rows (summarize, cleanup, structure, ...) sit in three collections:
# the PrompticTask collection is empty in production; the older rows are in
# the TenantUserEntity and UserOwnedEntity collections (checked 2026-11-12).
SOURCES: tuple[Source, ...] = (
    Source("transcribe", "TranscribeTask"),
    Source("ocr", "OcrTask"),
    Source("promptic", "promptic"),
    Source("promptic", "TenantUserEntity", {"prompt_name": {"$exists": True}}),
    Source("promptic", "UserOwnedEntity", {"prompt_name": {"$exists": True}}),
    Source("webpage", "WebpageTask"),
    Source("youtube", "YoutubeTranscriptTask"),
)

# Channel vocabulary. Platform wins (bot tasks carry it); otherwise the client
# name from X-Mirza-Client (see utils/auth.py). ``keyboard`` and ``connector``
# have no producer in ai-toolkit yet, so no row carries them.
MESSENGERS = ("telegram", "bale")
CLIENT_CHANNELS = {
    "app": ("qalam",),
    "extension": ("extension",),
    # "user" = signed-in session with no client name: an approximation.
    "web": ("web", "dashboard", "user"),
    "api": ("service", "api_key"),
}
CHANNELS = (*MESSENGERS, *CLIENT_CHANNELS)


def sources_for(task_type: str | None) -> list[Source]:
    """Return the collections to read for one task type (all when None)."""
    return [s for s in SOURCES if task_type is None or s.type == task_type]


# Tasks stopped because the user had too little credit. They stay stored as
# task_status "error" (mirza-bot reads that status to send its top-up
# message), but the back-office shows them as their own state, "unfunded", so
# they never mix with operational failures. ``free_choice_declined`` = the
# user had too little credit and declined the free option.
UNFUNDED = "unfunded"
_UNFUNDED_TEXT = re.compile(r"^(insufficient_quota|free_choice_declined$)")
# The reason shown in a row is ``error`` first, then ``task_report`` (see
# tasks._row); the Mongo form below reads them in the same order.
_UNFUNDED_REASON = [
    {"error": {"$regex": _UNFUNDED_TEXT.pattern}},
    {"error": {"$in": [None, ""]}, "task_report": {"$regex": _UNFUNDED_TEXT.pattern}},
]


def is_unfunded(doc: dict[str, Any]) -> bool:
    """Tell whether an error task stopped for lack of credit."""
    if doc.get("task_status") != "error":
        return False
    reason = doc.get("error") or doc.get("task_report")
    return isinstance(reason, str) and _UNFUNDED_TEXT.match(reason) is not None


def shown_status(doc: dict[str, Any]) -> str | None:
    """Status shown in the back-office: ``unfunded`` split out of ``error``."""
    return UNFUNDED if is_unfunded(doc) else doc.get("task_status")


def status_query(status: str) -> dict[str, Any]:
    """Mongo filter that matches exactly the rows ``shown_status`` gives."""
    if status == UNFUNDED:
        return {"task_status": "error", "$and": [{"$or": _UNFUNDED_REASON}]}
    if status == "error":
        return {"task_status": "error", "$nor": _UNFUNDED_REASON}
    return {"task_status": status}


def collection(name: str) -> AsyncCollection[dict[str, Any]]:
    """Return a raw async collection by name, bypassing Beanie query helpers."""
    database = TranscribeTask.get_pymongo_collection().database
    return cast(AsyncCollection[dict[str, Any]], database[name])


async def aggregate(
    coll: AsyncCollection[dict[str, Any]], pipeline: list[dict[str, Any]], length: int
) -> list[dict[str, Any]]:
    """
    Run an aggregation and return its rows.

    PyMongo's async ``aggregate`` is a coroutine that returns a cursor; some
    drivers and fakes return the cursor directly. Accept both.
    """
    cursor = coll.aggregate(pipeline)
    if inspect.isawaitable(cursor):
        cursor = await cursor
    return await cursor.to_list(length=length)


def channel_of(meta: dict[str, Any] | None) -> str | None:
    """Channel of a task from its ``meta_data`` (platform, then client)."""
    meta = meta or {}
    platform = meta.get("platform")
    if platform in MESSENGERS:
        return str(platform)
    client = meta.get("client")
    for channel, clients in CLIENT_CHANNELS.items():
        if client in clients:
            return channel
    return None


def is_dictation(task_type: str, doc: dict[str, Any]) -> bool:
    """Tell whether a task is a dictation or its tidy, not work of its own."""
    meta = doc.get("meta_data") or {}
    if task_type == "transcribe":
        return bool(meta.get("realtime")) or meta.get("source") == "mirza-keyboard"
    return meta.get("source") == "dictation" and str(doc.get("prompt_name")).startswith(
        "cleanup"
    )


def channel_query(channel: str) -> dict[str, Any]:
    """Mongo filter on ``meta_data`` that matches exactly ``channel_of``."""
    if channel in MESSENGERS:
        return {"meta_data.platform": channel}
    return {
        "meta_data.platform": {"$nin": list(MESSENGERS)},
        "meta_data.client": {"$in": list(CLIENT_CHANNELS[channel])},
    }


def utc(value: object) -> datetime | None:
    """Timezone-aware UTC datetime from a Mongo value or ISO text."""
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def clip(text: object, limit: int = TEXT_LIMIT) -> str | None:
    """Text cut to ``limit`` characters; None for empty values."""
    if text is None or text == "":
        return None
    return str(text)[:limit]


def short_error(text: object) -> str | None:
    """Error text for a list row: short, and URLs keep only host and path."""
    if not text:
        return None
    cleaned = _URL.sub(lambda m: _url_without_query(m.group(0)), str(text))
    return cleaned[:ERROR_LIMIT]


def _url_without_query(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}{parts.path}"


def public_url(url: object) -> str | None:
    """Return a URL safe to show: no query string, and no inline data."""
    if not url or not isinstance(url, str):
        return None
    if url.startswith("data:"):
        return "(inline data, not shown)"
    if url.startswith(("http://", "https://")):
        return _url_without_query(url)
    return url  # internal media references carry no credentials
