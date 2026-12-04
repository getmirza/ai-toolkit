"""
One transcription attempt is charged once (owner rule, 2026-11-12).

Before: a keyboard dictation that got no text from the live (realtime) link
sent the same audio again as a batch task, and the live session and the batch
task were charged separately: one attempt, two charges.

Now: the client sends one ``attempt_id`` with every request of one attempt
(the live session config and the batch task's ``meta_data``). Every charge
that names an attempt goes through ``reserve``:

- the attempt keeps the sum already charged for it (``charged``);
- a new part is charged only what it costs above that sum,
  ``max(0, price - charged)``; so the attempt costs its most expensive part,
  once, whatever the order of the parts;
- each part is stored under its charge key (the saas idempotency key), so a
  retried charge gets the same amount and saas returns the same usage;
- a compare-and-set on ``version`` makes concurrent parts safe.

The Qalam app (owner, 2026-11-13) also sends ``attempt_mode: "segments"``
with its live text: a reconnect sends only new audio, so its live links add
up and together count as one part. A recording then costs the larger of its
live links' sum and its file transcription, once.

Requests without an attempt id are charged exactly as before.

Record (collection ``attempt_charges``, one document per user and attempt)::

    {_id: "<user_id>:<attempt_id>", user_id, attempt_id, charged, version,
     created_at, updated_at,
     parts: [{key, source: "realtime"|"batch", mode: "segments"|None,
              requested, charged, task_uid,
              trace_id, usage_id, at, released_at, refunded_at}]}

Support finds every part of an attempt here; ``task_charges`` rows and the
saas usage ``meta_data`` carry the same ``attempt_id``.
"""

from __future__ import annotations

import contextlib
import logging
import re
from datetime import UTC, datetime, timedelta
from typing import Any, cast

from pymongo.asynchronous.collection import AsyncCollection
from pymongo.errors import DuplicateKeyError

from utils.tracing import get_trace_id

logger = logging.getLogger(__name__)

COLLECTION = "attempt_charges"
# Client ids are UUIDs or similar; anything else is ignored (charged as before).
_ATTEMPT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,99}")
# Compare-and-set retries; contention is a handful of parts at most.
_MAX_TRIES = 20
# Amounts below this are rounding noise, not a charge.
_EPSILON = 1e-9
# An attempt is one dictation. The keyboard keeps unsent audio for 7 days and
# then retries it under the same id; after that window a new request is
# charged on its own, as before.
WINDOW = timedelta(days=7, hours=1)
# Most active parts one dictation can make: the keyboard opens at most 3 live
# links; one batch fallback plus one later recovery of the kept audio. More
# parts than this are not one dictation, so they are charged on their own.
MAX_PARTS = {"realtime": 4, "batch": 2}
# The Qalam app sends ``attempt_mode: "segments"`` with its live text: a
# reconnect sends only new audio, so the live links of one recording add up
# (owner, 2026-11-13). Each link is paid at least what it adds; only a file
# transcription of the same recording is covered by them, and they by it.
SEGMENTS = "segments"
# A long meeting on a weak network reconnects many times; none of those links
# may fall out of the attempt (it would then be paid again by the file).
MAX_SEGMENT_PARTS = 200
# The Qalam app makes a new file task from the same upload after a failed or
# lost task and after an empty text. A covered task (charge 0) has nothing to
# refund, so it stays counted; more room keeps such retries in the attempt.
MAX_SEGMENT_BATCH_PARTS = 5

Ledger = AsyncCollection[dict[str, Any]]


class AttemptBusyError(RuntimeError):
    """Too many parts of one attempt changed it at the same time."""

    def __init__(self, attempt_id: str) -> None:
        """Name the attempt in the message."""
        super().__init__(f"attempt {attempt_id}: too many concurrent charges")


def _now() -> datetime:
    return datetime.now(UTC)


def _ledger() -> Ledger:
    from apps.transcribe.models import TranscribeTask

    model = cast("Any", TranscribeTask)
    return model.get_pymongo_collection().database[COLLECTION]


def clean_attempt_mode(raw: object) -> str | None:
    """Return ``"segments"`` when the client says so, else None (a replay)."""
    if raw == SEGMENTS:
        return SEGMENTS
    if raw is not None:
        logger.warning("billing.attempt_mode_ignored")
    return None


def clean_attempt_id(raw: object) -> str | None:
    """Return the attempt id when it is valid, else None (charged as before)."""
    if isinstance(raw, str) and _ATTEMPT_ID.fullmatch(raw):
        return raw
    if raw is not None:
        logger.warning("billing.attempt_id_ignored length=%s", len(str(raw)))
    return None


def attempt_meta(task: object) -> dict[str, str]:
    """Return the ``attempt_id`` of a task's ``meta_data`` for its charge."""
    meta = getattr(task, "meta_data", None)
    attempt_id = (
        clean_attempt_id(meta.get("attempt_id")) if isinstance(meta, dict) else None
    )
    return {"attempt_id": attempt_id} if attempt_id else {}


def source_of(meta_data: dict[str, Any]) -> str:
    """``realtime`` for a live session, else ``batch``."""
    return "realtime" if meta_data.get("realtime") else "batch"


def _doc_id(user_id: str, attempt_id: str) -> str:
    # Scoped by user: an attempt id from one account never touches another.
    return f"{user_id}:{attempt_id}"


async def find(user_id: str, attempt_id: str) -> dict[str, Any] | None:
    """Return the attempt record (for support and tests)."""
    return await _ledger().find_one({"_id": _doc_id(user_id, attempt_id)})


def _active(part: dict[str, Any]) -> bool:
    return not part.get("released_at")


def _aware(value: object) -> datetime | None:
    """Mongo returns naive UTC datetimes; compare them as UTC."""
    if not isinstance(value, datetime):
        return None
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def mode_of(meta_data: dict[str, Any]) -> str | None:
    """``segments`` for a Qalam live link that carries new audio, else None."""
    if source_of(meta_data) == "realtime" and meta_data.get("attempt_mode") == SEGMENTS:
        return SEGMENTS
    return None


def _segments(doc: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        p for p in doc.get("parts") or [] if _active(p) and p.get("mode") == SEGMENTS
    ]


def _closed(doc: dict[str, Any], source: str, mode: str | None) -> str | None:
    """Return why the attempt takes no more parts of ``source``, else None."""
    created = _aware(doc.get("created_at"))
    if created is not None and _now() - created > WINDOW:
        return "window"
    if mode == SEGMENTS:
        if len(_segments(doc)) >= MAX_SEGMENT_PARTS:
            return "too_many_parts"
        return None
    active = [
        p
        for p in doc.get("parts") or []
        if _active(p) and p.get("source") == source and p.get("mode") != SEGMENTS
    ]
    limit = MAX_PARTS.get(source, 1)
    if source == "batch" and _segments(doc):
        limit = MAX_SEGMENT_BATCH_PARTS
    if len(active) >= limit:
        return "too_many_parts"
    return None


def _price(doc: dict[str, Any], amount: float, mode: str | None) -> float:
    """
    Return what the attempt costs with this part (the difference rule).

    A replay (keyboard live link, any batch task) costs its own price. The
    live links of a Qalam recording carry different audio, so together they
    are one part: their sum.
    """
    if mode != SEGMENTS:
        return float(amount)
    earlier = sum(float(p.get("requested") or 0.0) for p in _segments(doc))
    return earlier + float(amount)


async def _ensure(user_id: str, attempt_id: str) -> None:
    now = _now()
    with contextlib.suppress(DuplicateKeyError):  # a concurrent part made it
        await _ledger().update_one(
            {"_id": _doc_id(user_id, attempt_id)},
            {
                "$setOnInsert": {
                    "user_id": user_id,
                    "attempt_id": attempt_id,
                    "charged": 0.0,
                    "version": 0,
                    "parts": [],
                    "created_at": now,
                }
            },
            upsert=True,
        )


async def reserve(
    *,
    user_id: str,
    attempt_id: str,
    key: str,
    amount: float,
    meta_data: dict[str, Any],
) -> float | None:
    """
    Reserve this part of the attempt; return what it may charge now.

    A part already reserved under ``key`` (a retry) gets its first amount
    again, so the retry asks saas for the same usage. A retry of a refunded
    part charges nothing (saas would return the cancelled usage).

    None: the attempt is closed (too old, or more parts than one dictation
    makes); the caller charges this request on its own, as before.
    """
    await _ensure(user_id, attempt_id)
    ledger = _ledger()
    doc_id = _doc_id(user_id, attempt_id)
    for _ in range(_MAX_TRIES):
        doc = await ledger.find_one({"_id": doc_id})
        if doc is None:  # pragma: no cover - created just above
            await _ensure(user_id, attempt_id)
            continue
        for part in doc.get("parts") or []:
            if part.get("key") != key:
                continue
            if part.get("refunded_at"):
                return 0.0
            if _active(part):
                return float(part.get("charged") or 0.0)
        source = source_of(meta_data)
        mode = mode_of(meta_data)
        reason = _closed(doc, source, mode)
        if reason:
            logger.warning(
                "billing.attempt_closed attempt=%s source=%s reason=%s task=%s "
                "(charged on its own)",
                attempt_id,
                source,
                reason,
                meta_data.get("task_uid"),
            )
            return None
        already = float(doc.get("charged") or 0.0)
        # Rounded like a coin amount, so saas gets a short decimal.
        delta = round(max(0.0, _price(doc, amount, mode) - already), 6)
        if delta < _EPSILON:
            delta = 0.0
        part = {
            "key": key,
            "source": source,
            "mode": mode,
            "requested": float(amount),
            "charged": delta,
            "task_uid": meta_data.get("task_uid"),
            "trace_id": get_trace_id(),
            "usage_id": None,
            "at": _now(),
            "released_at": None,
            "refunded_at": None,
        }
        result = await ledger.update_one(
            {"_id": doc_id, "version": doc.get("version", 0)},
            {
                "$inc": {"version": 1, "charged": delta},
                "$push": {"parts": part},
                "$set": {"updated_at": _now()},
            },
        )
        if result.modified_count:
            logger.info(
                "billing.attempt_part attempt=%s source=%s mode=%s requested=%s "
                "charged_before=%s charge_now=%s task=%s",
                attempt_id,
                part["source"],
                mode or "replay",
                amount,
                already,
                delta,
                part["task_uid"],
            )
            return delta
    raise AttemptBusyError(attempt_id)


async def _change_part(
    user_id: str, attempt_id: str, key: str, field: str
) -> float | None:
    """Mark the active part ``key`` with ``field`` and give its amount back."""
    ledger = _ledger()
    doc_id = _doc_id(user_id, attempt_id)
    for _ in range(_MAX_TRIES):
        doc = await ledger.find_one({"_id": doc_id})
        if doc is None:
            return None
        parts = doc.get("parts") or []
        index = next(
            (
                i
                for i, part in enumerate(parts)
                if part.get("key") == key and _active(part) and not part.get(field)
            ),
            None,
        )
        if index is None:
            return None
        amount = float(parts[index].get("charged") or 0.0)
        now = _now()
        updates: dict[str, Any] = {f"parts.{index}.{field}": now, "updated_at": now}
        if field == "refunded_at":
            # A refunded part no longer counts; a retry of it (same key) is
            # recognised by ``refunded_at`` in ``reserve`` and charges nothing.
            updates[f"parts.{index}.released_at"] = now
        result = await ledger.update_one(
            {"_id": doc_id, "version": doc.get("version", 0)},
            {"$inc": {"version": 1, "charged": -amount}, "$set": updates},
        )
        if result.modified_count:
            return amount
    logger.error("billing.attempt_update_failed attempt=%s key=%s", attempt_id, key)
    msg = "attempt ledger kept changing"
    raise RuntimeError(msg)


async def _lower_part(user_id: str, attempt_id: str, key: str, returned: float) -> None:
    """
    Lower the part ``key`` to what is still charged after ``returned`` coins came back.

    Idempotent per charge: the part remembers how much it already gave back
    (``returned``), so a repeat only lowers it by the difference (none).
    """
    ledger = _ledger()
    doc_id = _doc_id(user_id, attempt_id)
    for _ in range(_MAX_TRIES):
        doc = await ledger.find_one({"_id": doc_id})
        if doc is None:
            return
        parts = doc.get("parts") or []
        index = next(
            (i for i, p in enumerate(parts) if p.get("key") == key and _active(p)),
            None,
        )
        if index is None:
            return
        part = parts[index]
        already = float(part.get("returned") or 0.0)
        delta = min(returned - already, float(part.get("charged") or 0.0))
        if delta <= 1e-9:
            return
        result = await ledger.update_one(
            {"_id": doc_id, "version": doc.get("version", 0)},
            {
                "$inc": {
                    "version": 1,
                    "charged": -delta,
                    f"parts.{index}.charged": -delta,
                },
                "$set": {
                    f"parts.{index}.returned": already + delta,
                    "updated_at": _now(),
                },
            },
        )
        if result.modified_count:
            return
    logger.error("billing.attempt_update_failed attempt=%s key=%s", attempt_id, key)
    msg = "attempt ledger kept changing"
    raise RuntimeError(msg)


async def partly_refunded(row: dict[str, Any], returned: object) -> bool:
    """
    Count only the coins that really came back. Never raises.

    Used when saas gave part of a charge back and left the rest for a person:
    the attempt stays charged for that rest. Safe to repeat. Returns False only
    when the ledger could not be written; the caller then keeps the refund
    pending and calls this again.
    """
    attempt_id, user_id, key = (
        row.get("attempt_id"),
        row.get("user_id"),
        row.get("charge_key"),
    )
    try:
        amount = float(str(returned))
    except ValueError:
        amount = 0.0
    if not (attempt_id and user_id and key) or amount <= 0:
        return True
    try:
        await _lower_part(str(user_id), str(attempt_id), str(key), amount)
    except Exception:
        logger.exception(
            "billing.attempt_partial_refund_not_saved attempt=%s", attempt_id
        )
        return False
    return True


async def release(user_id: str, attempt_id: str, key: str) -> None:
    """Give a part back that saas surely did not record. Never raises."""
    try:
        await _change_part(user_id, attempt_id, key, "released_at")
    except Exception:
        logger.exception("billing.attempt_release_failed attempt=%s", attempt_id)


async def remember_usage(
    user_id: str, attempt_id: str, key: str, usage_id: str
) -> None:
    """Store the saas usage id on its part. Never raises."""
    try:
        ledger = _ledger()
        doc = await ledger.find_one({"_id": _doc_id(user_id, attempt_id)})
        parts = (doc or {}).get("parts") or []
        for index, part in enumerate(parts):
            # Parts are only appended, so an index stays valid.
            if part.get("key") == key and _active(part):
                await ledger.update_one(
                    {"_id": _doc_id(user_id, attempt_id)},
                    {"$set": {f"parts.{index}.usage_id": usage_id}},
                )
                return
    except Exception:
        logger.exception("billing.attempt_usage_not_saved attempt=%s", attempt_id)


async def refunded(row: dict[str, Any]) -> bool:
    """
    Stop counting a refunded charge of an attempt. Never raises.

    Safe to repeat: a part already marked refunded is left alone, so it is
    never given back twice. Returns False only when the ledger could not be
    written; the caller then keeps the charge open and calls this again.
    """
    attempt_id, user_id, key = (
        row.get("attempt_id"),
        row.get("user_id"),
        row.get("charge_key"),
    )
    if not (attempt_id and user_id and key):
        return True
    try:
        await _change_part(str(user_id), str(attempt_id), str(key), "refunded_at")
    except Exception:
        logger.exception("billing.attempt_refund_not_saved attempt=%s", attempt_id)
        return False
    return True


async def init_indexes() -> None:
    """Support looks attempts up by user and time."""
    ledger = _ledger()
    await ledger.create_index([("user_id", 1), ("created_at", -1)])
