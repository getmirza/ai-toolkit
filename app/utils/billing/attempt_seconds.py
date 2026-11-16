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
     claims: [{key, upto, at, drawn, drawn_at}]}

``claims`` is in arrival order; a part is added with one atomic ``$push``.
A part's claim is the audio from the longest earlier ``upto`` to its own, so
two parts that end at the same moment can never both claim the same audio.
``key`` is the saas idempotency key of the part's seconds usage: a repeated
metering of one part finds its claim again and draws nothing more.

``drawn`` is what saas recorded for the claim. While it is missing (the draw
is running, or its outcome is not known) the whole claim counts as covered:
an attempt may then be charged too little, never twice.

Audio that coins of the attempt paid first (an earlier live link that ran on
coins) is not drawn in seconds either: the caller reads the coin ledger's sum
as seconds of audio at its own price (``dictation_sub.draw_seconds``).

An attempt without a record is charged exactly as before.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, cast

from pymongo.asynchronous.collection import AsyncCollection
from pymongo.errors import DuplicateKeyError

from .attempts import WINDOW

logger = logging.getLogger(__name__)

COLLECTION = "attempt_seconds"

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


def _covered(doc: dict[str, Any] | None, except_key: str | None = None) -> float:
    total = 0.0
    for claim, size in _sized(doc):
        if except_key is not None and claim.get("key") == except_key:
            continue
        drawn = claim.get("drawn")
        total += size if drawn is None else min(size, float(drawn))
    return total


async def claim(user_id: str, attempt_id: str, key: str, upto: float) -> Claim:
    """
    Claim the audio of a part up to ``upto`` seconds; return what is its own.

    Safe to repeat: a part that already has a claim under ``key`` gets the
    same claim again.
    """
    records = _records()
    doc_id = _doc_id(user_id, attempt_id)
    now = _now()
    absent = {"_id": doc_id, "claims.key": {"$ne": key}}
    add = {"$push": {"claims": {"key": key, "upto": float(upto), "at": now}}}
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
                },
            },
            upsert=True,
        )
    except DuplicateKeyError:
        # The record exists: either this part is in it already, or another
        # part made the record at this moment. Add this part if it is absent.
        await records.update_one(absent, add)
    doc = await records.find_one({"_id": doc_id})
    for item, size in _sized(doc):
        if item.get("key") == key:
            drawn = item.get("drawn")
            return Claim(seconds=size, drawn=None if drawn is None else float(drawn))
    # Not reachable while the record exists; claim nothing rather than twice.
    logger.error("billing.attempt_seconds_claim_lost attempt=%s", attempt_id)
    return Claim(seconds=0.0, drawn=0.0)


async def set_drawn(user_id: str, attempt_id: str, key: str, seconds: float) -> None:
    """Store what saas recorded for the claim ``key``."""
    await _records().update_one(
        {"_id": _doc_id(user_id, attempt_id), "claims.key": key},
        {"$set": {"claims.$.drawn": float(seconds), "claims.$.drawn_at": _now()}},
    )


async def covered(
    user_id: str, attempt_id: str, *, except_key: str | None = None
) -> float | None:
    """
    Return the seconds of the attempt's audio the subscription pays for.

    ``except_key`` leaves one part out (what the *other* parts cover).

    None: the attempt has no record (no part of it was a subscription
    session), so it is charged exactly as before.
    """
    doc = await _records().find_one({"_id": _doc_id(user_id, attempt_id)})
    return None if doc is None else _covered(doc, except_key)


async def find(user_id: str, attempt_id: str) -> dict[str, Any] | None:
    """Return the record (for support and tests)."""
    return await _records().find_one({"_id": _doc_id(user_id, attempt_id)})


async def init_indexes() -> None:
    """Remove a record when its attempt's window is over."""
    await _records().create_index("expires_at", expireAfterSeconds=0)
