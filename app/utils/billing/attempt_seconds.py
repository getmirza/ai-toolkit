"""
Subscription seconds drawn for one attempt (owner rule: one attempt, one charge).

The keyboard sends one ``attempt_id`` with every live link and with the batch
fallback of one dictation. A retry replays the whole audio. The coin ledger
(``attempts.py``) makes the coins of an attempt cost its most expensive part.
This record does the same for the seconds a subscription session draws from
``dictation_seconds``, and lets a coin part know what the seconds already paid:

- a live part draws only the audio no earlier part of the attempt has claimed:
  ``max(0, its duration - the longest earlier part)``;
- a coin part (the overflow of a subscription session, a live coin session, a
  batch fallback) is priced only on the audio the seconds do not cover, and
  then goes through the coin ledger as before.

Record (collection ``attempt_seconds``, one document per user and attempt,
removed by a TTL index after the coin ledger's window)::

    {_id: "<user_id>:<attempt_id>", user_id, attempt_id, created_at,
     expires_at,
     standalone, due_at,
     claims: [{key, upto, at, open, due_at, replay, asked, asked_at, drawn,
               drawn_at, tries, gave_up_at}]}

``claims`` is in arrival order; a part is added with one atomic ``$push``.
A part's claim is the audio from the longest earlier ``upto`` to its own, so
two parts that end at the same moment can never both claim the same audio.
``key`` is the saas idempotency key of the part's seconds usage: a repeated
metering of one part finds its claim again and draws nothing more.

``drawn`` is what saas recorded for the claim. While it is missing (the draw
is running, or its outcome is not known) the claim is ``open``:

- for other *live* parts the whole claim counts as covered, so the same
  audio is never drawn twice;
- for *coin* parts it counts as nothing (``confirmed_only``): a coin part
  never gets cheaper for seconds that were not drawn;
- ``dictation_sub.reconcile_claims`` meters the part again from ``replay``
  (under the same saas idempotency key) until it has an outcome.

``asked`` is the amount sent to saas for the claim, stored before the usage
is sent. Any later metering of the part (a retry, the reconcile pass) sends
exactly that amount again under the same key, whatever the balance is then:
saas may have recorded the first request although its answer was lost, and a
balance of 0 does not say which. Only a 402 means nothing was drawn.

A session that is no part of an attempt (no ``attempt_id``, or an attempt
that takes no more parts) gets a record of its own with one claim
(``standalone``, ``_id: "<user_id>::<key>"``), so its draw is settled the
same way.

An attempt takes at most ``MAX_CLAIMS`` parts, like the coin ledger's live
links; a part above that, or after the window, is drawn on its own.

Audio that coins of the attempt paid first (an earlier live link that ran on
coins) is not drawn in seconds either: the caller reads the coin ledger's sum
as seconds of audio at its own price (``dictation_sub.draw_seconds``).

An attempt without a record is charged exactly as before.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, cast

from pymongo.asynchronous.collection import AsyncCollection
from pymongo.errors import DuplicateKeyError

from .attempts import MAX_PARTS, WINDOW

logger = logging.getLogger(__name__)

COLLECTION = "attempt_seconds"
# A claim without an outcome is looked at again after this long (its
# metering may still be running before that).
SETTLE_AFTER = timedelta(minutes=5)
# Most subscription live parts one dictation makes: the coin ledger's limit
# for live links. A part above it is drawn on its own.
MAX_CLAIMS = MAX_PARTS["realtime"]

Records = AsyncCollection[dict[str, Any]]


@dataclass(frozen=True)
class Claim:
    """
    The audio one part may draw from the subscription.

    ``seconds`` is the size of the claim. ``drawn`` is set when this part was
    metered before: what it drew then (nothing more is drawn now).
    """

    seconds: float
    drawn: float | None
    asked: float | None = None


def _now() -> datetime:
    return datetime.now(UTC)


def _records() -> Records:
    from apps.transcribe.models import TranscribeTask

    model = cast("Any", TranscribeTask)
    return model.get_pymongo_collection().database[COLLECTION]


def _doc_id(user_id: str, attempt_id: str) -> str:
    # Scoped by user, like the coin ledger.
    return f"{user_id}:{attempt_id}"


def _sized(doc: dict[str, Any] | None) -> list[tuple[dict[str, Any], float]]:
    """Return each claim with its size: the audio above every earlier claim."""
    sized: list[tuple[dict[str, Any], float]] = []
    longest = 0.0
    for claim in (doc or {}).get("claims") or []:
        upto = float(claim.get("upto") or 0.0)
        sized.append((claim, max(0.0, upto - longest)))
        longest = max(longest, upto)
    return sized


def _covered(
    doc: dict[str, Any] | None,
    except_key: str | None = None,
    *,
    confirmed_only: bool = False,
) -> float:
    total = 0.0
    for claim, size in _sized(doc):
        if except_key is not None and claim.get("key") == except_key:
            continue
        drawn = claim.get("drawn")
        if drawn is None:
            total += 0.0 if confirmed_only else size
        else:
            total += min(size, float(drawn))
    return total


async def claim(
    user_id: str,
    attempt_id: str,
    key: str,
    upto: float,
    *,
    replay: dict[str, Any] | None = None,
    due_at: datetime | None = None,
    standalone: bool = False,
) -> Claim | None:
    """
    Claim the audio of a part up to ``upto`` seconds; return what is its own.

    Safe to repeat: a part that already has a claim under ``key`` gets the
    same claim again. ``replay`` is what a later pass needs to meter the part
    again when its draw got no outcome (``stale``).

    None: the attempt takes no more parts (it has ``MAX_CLAIMS`` already, or
    its window is over). Such a part is not this dictation; the caller draws
    it on its own, so an attempt id used again and again is never free.
    """
    records = _records()
    doc_id = _doc_id(user_id, attempt_id)
    now = _now()
    absent = {
        "_id": doc_id,
        "claims.key": {"$ne": key},
        # Fewer than MAX_CLAIMS parts, checked in the same atomic write.
        f"claims.{MAX_CLAIMS - 1}": {"$exists": False},
        "expires_at": {"$gt": now},
    }
    due_at = due_at or now + SETTLE_AFTER
    part: dict[str, Any] = {
        "key": key,
        "upto": float(upto),
        "at": now,
        "open": True,
        "due_at": due_at,
    }
    if replay is not None:
        part["replay"] = replay
    # The record's ``due_at`` orders the reconcile pass (oldest first).
    add = {"$push": {"claims": part}, "$min": {"due_at": due_at}}
    try:
        await records.update_one(
            absent,
            {
                **add,
                "$setOnInsert": {
                    "user_id": user_id,
                    "attempt_id": attempt_id,
                    "created_at": now,
                    "expires_at": now + WINDOW,
                    "standalone": standalone,
                },
            },
            upsert=True,
        )
    except DuplicateKeyError:
        # The record exists: this part is in it already, or another part made
        # the record at this moment, or it takes no more parts. Add this part
        # if it is absent and there is room.
        await records.update_one(absent, add)
    doc = await records.find_one({"_id": doc_id})
    for item, size in _sized(doc):
        if item.get("key") == key:
            drawn, asked = item.get("drawn"), item.get("asked")
            return Claim(
                seconds=size,
                drawn=None if drawn is None else float(drawn),
                asked=None if asked is None else float(asked),
            )
    logger.warning(
        "billing.attempt_seconds_closed attempt=%s user=%s parts=%d (drawn on its own)",
        attempt_id,
        user_id,
        len((doc or {}).get("claims") or []),
    )
    return None


async def set_drawn(user_id: str, attempt_id: str, key: str, seconds: float) -> None:
    """Store what saas recorded for the claim ``key``; the claim is settled."""
    await _records().update_one(
        {"_id": _doc_id(user_id, attempt_id), "claims.key": key},
        {
            "$set": {"claims.$.drawn": float(seconds), "claims.$.drawn_at": _now()},
            "$unset": {
                "claims.$.open": "",
                "claims.$.replay": "",
                "claims.$.due_at": "",
            },
        },
    )


async def set_asked(user_id: str, attempt_id: str, key: str, seconds: float) -> None:
    """
    Store the amount that is about to be asked from saas for the claim.

    It is written BEFORE the usage is sent. A later metering of the same part
    then asks saas for exactly this amount under the same key, whatever the
    balance is by then: saas may have recorded the first request although its
    answer never arrived, and only saas knows.
    """
    await _records().update_one(
        {"_id": _doc_id(user_id, attempt_id), "claims.key": key},
        {"$set": {"claims.$.asked": float(seconds), "claims.$.asked_at": _now()}},
    )


async def stale(now: datetime, limit: int = 50) -> list[dict[str, Any]]:
    """
    Return the claims without an outcome that are due at ``now``, oldest first.

    Only due claims are read, so claims that wait for their next try (a long
    saas outage leaves many) cannot keep newer ones from being looked at.
    Each item is the claim with its record's ``user_id`` and ``attempt_id``.
    """
    found: list[dict[str, Any]] = []
    cursor = (
        _records()
        .find({"claims": {"$elemMatch": {"open": True, "due_at": {"$lte": now}}}})
        .sort("due_at", 1)
        .limit(limit)
    )
    async for doc in cursor:
        for item in doc.get("claims") or []:
            due = item.get("due_at")
            if isinstance(due, datetime) and due.tzinfo is None:
                due = due.replace(tzinfo=UTC)
            if item.get("open") and due is not None and due <= now:
                found.append({
                    **item,
                    "user_id": doc.get("user_id"),
                    "attempt_id": doc.get("attempt_id"),
                })
    return found


def standalone_id(key: str) -> str:
    """
    Return the record name of a session that is no part of an attempt.

    It starts with ``:``, which no client attempt id does, so it can never be
    another session's or attempt's record.
    """
    return f":{key}"


async def note_try(
    user_id: str,
    attempt_id: str,
    key: str,
    *,
    retry_at: datetime | None,
) -> None:
    """Count a failed settle of the claim; ``retry_at`` None gives it up."""
    update: dict[str, Any] = {"$inc": {"claims.$.tries": 1}}
    if retry_at is None:
        # No longer looked at; the claim keeps counting as covered for live
        # parts, so nothing is drawn twice.
        update["$unset"] = {"claims.$.open": "", "claims.$.due_at": ""}
        update["$set"] = {"claims.$.gave_up_at": _now()}
    else:
        update["$set"] = {"claims.$.due_at": retry_at, "due_at": retry_at}
    await _records().update_one(
        {"_id": _doc_id(user_id, attempt_id), "claims.key": key}, update
    )


async def covered(
    user_id: str,
    attempt_id: str,
    *,
    except_key: str | None = None,
    confirmed_only: bool = False,
) -> float | None:
    """
    Return the seconds of the attempt's audio the subscription pays for.

    ``except_key`` leaves one part out (what the *other* parts cover).
    ``confirmed_only`` counts only what saas recorded: a coin part must not
    get cheaper for seconds that were never drawn.

    None: the attempt has no record (no part of it was a subscription
    session), so it is charged exactly as before.
    """
    doc = await _records().find_one({"_id": _doc_id(user_id, attempt_id)})
    if doc is None:
        return None
    return _covered(doc, except_key, confirmed_only=confirmed_only)


async def find(user_id: str, attempt_id: str) -> dict[str, Any] | None:
    """Return the record (for support and tests)."""
    return await _records().find_one({"_id": _doc_id(user_id, attempt_id)})


async def init_indexes() -> None:
    """Remove a record when its window is over; find claims without an outcome."""
    records = _records()
    await records.create_index("expires_at", expireAfterSeconds=0)
    await records.create_index("claims.due_at", sparse=True)
