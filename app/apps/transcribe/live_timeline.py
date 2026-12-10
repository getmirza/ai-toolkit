"""
What each live link of a meeting covered, kept for the meeting's file task.

The Qalam app names every live link of a recording (``attempt_id`` and
``link_id`` in the session config). When the link ends, however it ends, one
row is stored here: how much audio Soniox made final and the timed words. The
file task then finds the rows by attempt id (``compose_run``): a dropped link
never gets its ``finished`` message, so the app cannot name a task uid.

Row (collection ``live_timeline``, kept 30 days)::

    {_id: "<user_id>:<attempt_id>:<link_id>:<session_id>", user_id,
     attempt_id, link_id, session_id, task_uid, created_at,
     from_ms, to_ms,      # link time Soniox made final; null without Soniox
     received_ms, clean,  # clean: ended by the client, Soniox only, no failure
     end_reason, providers,
     words: [{t, s, e, p}]}  # text, start ms, end ms (link time), provider
"""

from __future__ import annotations

import logging
import re
from datetime import UTC, datetime, timedelta
from typing import Any, cast

from pymongo.asynchronous.collection import AsyncCollection

logger = logging.getLogger(__name__)

COLLECTION = "live_timeline"
KEEP = timedelta(days=30)
_LINK_ID = re.compile(r"[A-Za-z0-9_.:-]{1,100}")


def _rows() -> AsyncCollection[dict[str, Any]]:
    from .models import TranscribeTask

    model = cast("Any", TranscribeTask)
    return model.get_pymongo_collection().database[COLLECTION]


def clean_link_id(raw: object) -> str | None:
    """Return the link id when it is valid, else None (the link is not stored)."""
    if isinstance(raw, str) and _LINK_ID.fullmatch(raw):
        return raw
    return None


async def save(
    *,
    user_id: str,
    attempt_id: str,
    link_id: str,
    session_id: str,
    task_uid: str | None,
    span: tuple[float, float] | None,
    received_ms: float | None,
    clean: bool,
    end_reason: str,
    providers: list[str],
    words: list[Any],
) -> None:
    """Store one ended link. Never raises: it must not fail the live session."""
    try:
        await _rows().insert_one({
            "_id": f"{user_id}:{attempt_id}:{link_id}:{session_id}",
            "user_id": user_id,
            "attempt_id": attempt_id,
            "link_id": link_id,
            "session_id": session_id,
            "task_uid": task_uid,
            "created_at": datetime.now(UTC),
            "from_ms": span[0] if span else None,
            "to_ms": span[1] if span else None,
            "received_ms": received_ms,
            "clean": clean,
            "end_reason": end_reason,
            "providers": providers,
            "words": [
                {"t": w.text, "s": w.start_ms, "e": w.end_ms, "p": "soniox"}
                for w in words
            ],
        })
    except Exception:
        logger.exception(
            "live_timeline.save_failed attempt=%s link=%s session=%s",
            attempt_id,
            link_id,
            session_id,
        )
        return
    logger.info(
        "live_timeline.saved user=%s attempt=%s link=%s session=%s to_ms=%s "
        "clean=%s end_reason=%s words=%d",
        user_id,
        attempt_id,
        link_id,
        session_id,
        round(span[1]) if span else None,
        clean,
        end_reason,
        len(words),
    )


async def find(user_id: str, attempt_id: str) -> list[dict[str, Any]]:
    """Return the stored links of one recording."""
    cursor = _rows().find({"user_id": user_id, "attempt_id": attempt_id})
    return await cursor.to_list(length=None)


async def init_indexes() -> None:
    """Find rows by recording; drop them after ``KEEP``."""
    rows = _rows()
    await rows.create_index([("user_id", 1), ("attempt_id", 1)])
    await rows.create_index("created_at", expireAfterSeconds=int(KEEP.total_seconds()))
