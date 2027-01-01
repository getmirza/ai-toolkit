"""
Keyboard word reports: POST /dictation/words/events, /misses and /delete.

Contract: keyboard/WORD_REPORTING.md. Correction events only (one word each),
no account, no IP, no body in logs. Stored in their own database, apart from
accounts, payments and usage events; deleted after RETENTION_DAYS.

Misses (owner, 1 Jan 2027) are the places the keyboard did not serve the person:
a word never offered, a swipe read wrong, a dictation changed by keys. They carry
more than one word, so they are kept for MISS_RETENTION_DAYS only, and the app
sends them only after its new notice was shown.
"""

import logging
import os
import re
import unicodedata
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    field_validator,
)
from pymongo import ASCENDING, AsyncMongoClient
from pymongo.asynchronous.collection import AsyncCollection

from apps.dictation.quality import NoEchoRoute, RateLimiter
from server.config import Settings
from utils.prom import REGISTRY, Counter

logger = logging.getLogger(__name__)

MAX_EVENTS = 20
MAX_BODY_BYTES = 64 * 1024
MAX_WORD = 32
RETENTION_DAYS = 365
DATABASE = "keyboard_words"
# A trial server keeps its misses apart from the real ones.
MISS_DATABASE = os.getenv("KEYBOARD_MISSES_DATABASE", DATABASE)
MISS_RETENTION_DAYS = 90
MAX_TEXT = 1000
_HEX = "[0-9a-fA-F]"
_UUID = rf"^{_HEX}{{8}}-{_HEX}{{4}}-{_HEX}{{4}}-{_HEX}{{4}}-{_HEX}{{12}}$"
_CONTACT = re.compile(r"@|://|www\.", re.IGNORECASE)
_ALLOWED_PUNCT = {"'", "-", "\u200c"}

BATCHES = REGISTRY.register(
    Counter(
        "mirza_toolkit_keyboard_words_batches_total",
        "Keyboard word report batches by outcome.",
        {
            "outcome": (
                "accepted",
                "refused",
                "rate_limited",
                "too_large",
                "error",
                "after_delete",
            )
        },
    )
)
DELETES = REGISTRY.register(
    Counter(
        "mirza_toolkit_keyboard_words_deletes_total",
        "Keyboard word report delete requests by outcome.",
        {"outcome": ("done", "error", "refused")},
    )
)
RATE_LIMITER = RateLimiter(limit=60, window=3600)
# A client can rotate report ids, so the whole endpoint has its own ceiling too.
GLOBAL_LIMITER = RateLimiter(limit=600, window=60)
TOMBSTONE_DAYS = 400


def _is_word(value: str) -> bool:
    """Letters, combining marks, half-space, ' or - only; 1..MAX_WORD characters."""
    if not 1 <= len(value) <= MAX_WORD:
        return False
    return all(
        unicodedata.category(c)[0] in {"L", "M"} or c in _ALLOWED_PUNCT for c in value
    )


def _checked_word(value: str) -> str:
    if not _is_word(value):
        raise ValueError
    return value


def _no_secret(value: str) -> str:
    """Refuse a text with a digit, an e-mail or a link: the app masks or drops them."""
    if any(unicodedata.category(c) == "Nd" for c in value) or _CONTACT.search(value):
        raise ValueError
    return value


class WordEvent(BaseModel):
    """One correction event."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["auto_correct", "pick", "restore"]
    typed: str
    suggested: str
    chosen: str
    at: Annotated[StrictInt, Field(ge=0, le=2**53)]

    @field_validator("typed", "suggested", "chosen")
    @classmethod
    def _one_word(cls, value: str) -> str:
        if not _is_word(value):
            raise ValueError
        return value


class WordBatch(BaseModel):
    """A batch of events from one installation."""

    model_config = ConfigDict(extra="forbid")

    report_id: Annotated[str, Field(pattern=_UUID)]
    events: Annotated[list[WordEvent], Field(min_length=1, max_length=MAX_EVENTS)]


Word = Annotated[str, AfterValidator(_checked_word)]
Words = Annotated[list[Word], Field(max_length=10)]
Unit = Annotated[StrictInt, Field(ge=0, le=1000)]
Millis = Annotated[StrictInt, Field(ge=0, le=3_600_000)]
Letters = Annotated[StrictInt, Field(ge=1, le=MAX_WORD)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Miss(_Strict):
    id: Annotated[str, Field(pattern=_UUID)]
    at: Annotated[StrictInt, Field(ge=0, le=2**53)]
    lang: Literal["fa", "en", "ar", "other"]


class Strip(_Strict):
    """What the suggestion bar showed after this many letters."""

    letters: Letters
    words: Words


class NoOffer(_Miss):
    """A word the bar did not offer, or offered only after the fifth letter."""

    kind: Literal["no_offer"]
    word: Word
    letters: Letters
    offered_at: Letters | None
    strips: Annotated[list[Strip], Field(max_length=12)]


class SwipeFix(_Miss):
    """A swipe read wrong: its shape, the guesses and the word written instead."""

    kind: Literal["swipe_fix"]
    written: Word
    guesses: Words
    chosen: Word
    via: Literal["pick", "swipe", "typed"]
    path: Annotated[list[tuple[Unit, Unit, Millis]], Field(min_length=2, max_length=64)]
    keys: Annotated[
        list[tuple[Annotated[str, Field(min_length=1, max_length=4)], Unit, Unit]],
        Field(max_length=60),
    ]


class VoiceFix(_Miss):
    """A dictation the person changed with the keys (empty: voice gave nothing)."""

    kind: Literal["voice_fix"]
    before: Annotated[str, Field(max_length=MAX_TEXT), AfterValidator(_no_secret)]
    after: Annotated[str, Field(max_length=MAX_TEXT), AfterValidator(_no_secret)]
    ms: Millis


Miss = Annotated[NoOffer | SwipeFix | VoiceFix, Field(discriminator="kind")]


class MissBatch(_Strict):
    """A batch of misses from one installation."""

    report_id: Annotated[str, Field(pattern=_UUID)]
    app_version: Annotated[str, Field(pattern=r"^[0-9A-Za-z.\-]{1,32}$")]
    events: Annotated[list[Miss], Field(min_length=1, max_length=MAX_EVENTS)]


class DeleteRequest(BaseModel):
    """Delete everything kept under one report id."""

    model_config = ConfigDict(extra="forbid")

    report_id: Annotated[str, Field(pattern=_UUID)]


_client: AsyncMongoClient | None = None
_ready = False
_misses_ready = False


async def misses() -> AsyncCollection[dict]:
    """Return the misses collection, making its indexes once."""
    global _misses_ready
    await collection()  # opens the client and the deleted ids
    coll = _client[MISS_DATABASE]["misses"]
    if not _misses_ready:
        await coll.create_index(
            [("report_id", ASCENDING), ("id", ASCENDING)], unique=True
        )
        await coll.create_index(
            "created_at", expireAfterSeconds=MISS_RETENTION_DAYS * 24 * 3600
        )
        _misses_ready = True
    return coll


async def collection() -> AsyncCollection[dict]:
    """Return the events collection, making its indexes once."""
    global _client, _ready
    if _client is None:
        _client = AsyncMongoClient(Settings.mongo_uri, serverSelectionTimeoutMS=3000)
    coll = _client[DATABASE]["events"]
    if not _ready:
        await _client[DATABASE]["deleted_ids"].create_index(
            "created_at", expireAfterSeconds=TOMBSTONE_DAYS * 24 * 3600
        )
        await coll.create_index(
            [
                ("report_id", ASCENDING),
                ("at", ASCENDING),
                ("typed", ASCENDING),
                ("chosen", ASCENDING),
            ],
            unique=True,
        )
        await coll.create_index(
            "created_at", expireAfterSeconds=RETENTION_DAYS * 24 * 3600
        )
        _ready = True
    return coll


async def _read_body(request: Request) -> bytes | None:
    """Return the body, or None when over MAX_BODY_BYTES (never buffers more)."""
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_BODY_BYTES:
        return None
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_BODY_BYTES:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


async def _store[Batch: (WordBatch, MissBatch)](
    request: Request,
    model: type[Batch],
    shape: Callable[[Batch], list[dict]],
    target: Callable[[], Awaitable],
) -> None:
    """Check a batch and keep it; the same batch twice is harmless."""
    body = await _read_body(request)
    if body is None:
        BATCHES.inc(outcome="too_large")
        raise HTTPException(status_code=413, detail="too large")
    try:
        batch = model.model_validate_json(body)
    except ValueError:
        BATCHES.inc(outcome="refused")
        raise HTTPException(status_code=422, detail="invalid word batch") from None
    if not GLOBAL_LIMITER.allow("all") or not RATE_LIMITER.allow(batch.report_id):
        BATCHES.inc(outcome="rate_limited")
        raise HTTPException(status_code=429, detail="rate limited")
    now = datetime.now(UTC)
    docs = [
        {"report_id": batch.report_id, **doc, "created_at": now} for doc in shape(batch)
    ]
    try:
        coll = await target()
        # A batch retried after a delete request must not bring the words back.
        if await _client[DATABASE]["deleted_ids"].find_one({"_id": batch.report_id}):
            BATCHES.inc(outcome="after_delete")
            return
        await coll.insert_many(docs, ordered=False)
    except Exception as exc:
        # A duplicate key is a repeated batch: fine. Else the app tries again.
        if type(exc).__name__ != "BulkWriteError" or any(
            err.get("code") != 11000
            for err in getattr(exc, "details", {}).get("writeErrors", [])
        ):
            BATCHES.inc(outcome="error")
            logger.warning("Keyboard word batch failed: %s", type(exc).__name__)
            raise HTTPException(status_code=503, detail="try later") from None
    BATCHES.inc(outcome="accepted")
    logger.info("Keyboard word batch: accepted=%d", len(docs))


async def submit_events(request: Request) -> None:
    """Keep a batch of correction events."""
    await _store(
        request, WordBatch, lambda b: [e.model_dump() for e in b.events], collection
    )


async def submit_misses(request: Request) -> None:
    """Keep a batch of places where the keyboard did not serve the person."""
    await _store(
        request,
        MissBatch,
        lambda b: [
            {**e.model_dump(mode="json"), "app_version": b.app_version}
            for e in b.events
        ],
        misses,
    )


async def delete_report(request: Request) -> None:
    """Delete every event kept under the report id; a repeated request is success."""
    raw = await _read_body(request)
    try:
        body = DeleteRequest.model_validate_json(raw or b"")
    except ValueError:
        DELETES.inc(outcome="refused")
        raise HTTPException(status_code=422, detail="invalid delete request") from None
    try:
        coll = await collection()
        kept = await misses()
        await _client[DATABASE]["deleted_ids"].update_one(
            {"_id": body.report_id},
            {"$setOnInsert": {"created_at": datetime.now(UTC)}},
            upsert=True,
        )
        # After the id is marked, so a batch on its way cannot slip in between.
        result = await coll.delete_many({"report_id": body.report_id})
        gone = await kept.delete_many({"report_id": body.report_id})
    except Exception as exc:
        DELETES.inc(outcome="error")
        logger.warning("Keyboard word delete failed: %s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="try later") from None
    DELETES.inc(outcome="done")
    logger.info(
        "Keyboard word delete done: id=%s removed=%d at=%s",
        body.report_id,
        result.deleted_count + gone.deleted_count,
        datetime.now(UTC).isoformat(timespec="seconds"),
    )


class _DropAccessLine(logging.Filter):
    """The access log keeps no client address for word report calls."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "/dictation/words/" not in record.getMessage()


logging.getLogger("uvicorn.access").addFilter(_DropAccessLine())

router = APIRouter()
router.add_api_route(
    "/words/events",
    submit_events,
    methods=["POST"],
    status_code=204,
    route_class_override=NoEchoRoute,
)
router.add_api_route(
    "/words/misses",
    submit_misses,
    methods=["POST"],
    status_code=204,
    route_class_override=NoEchoRoute,
)
router.add_api_route(
    "/words/delete",
    delete_report,
    methods=["POST"],
    status_code=204,
    route_class_override=NoEchoRoute,
)
