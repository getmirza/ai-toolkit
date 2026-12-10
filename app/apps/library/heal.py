"""
Finish what the library hooks could not: states left behind, and missing titles.

Run by the transcription reconciler loop.

* A source still ``text_pending`` after its job ended (a job answered from the
  content cache or the slow lane never reached the hook) is settled from the
  job, so no app shows «extracting» forever.
* A new source with a text and no title (a link or file sent to the bot) gets
  one, made like the app's own (``/dictation/title``, same small charge to the
  workspace of the job). Tried once per source; never for older sources.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any

from . import hooks
from .models import Source

logger = logging.getLogger(__name__)

SETTLE_AFTER = timedelta(minutes=10)
TITLE_NEW_WITHIN = timedelta(hours=24)
_SETTLE_BATCH = 100
# A title is a model call: a few per pass keep the loop short.
_TITLE_BATCH = 3


def _models() -> dict[str, Any]:
    from apps.ocr.models import OcrTask
    from apps.transcribe.models import TranscribeTask
    from apps.webpage.models import WebpageTask
    from apps.youtube.models import YoutubeTranscriptTask

    return {
        "transcribe": TranscribeTask,
        "ocr": OcrTask,
        "youtube": YoutubeTranscriptTask,
        "webpage": WebpageTask,
    }


async def _jobs(source: dict[str, Any], status: str) -> list[tuple[str, str]]:
    """Return (kind, uid) of the source's jobs that are in ``status``."""
    found = []
    for ref in source.get("task_refs") or []:
        model = _models().get(ref.get("kind"))
        if model is None:
            continue
        row = await model.get_pymongo_collection().find_one(
            {"uid": ref["uid"], "user_id": source["user_id"], "task_status": status},
            {"uid": 1},
        )
        if row is not None:
            found.append((ref["kind"], ref["uid"]))
    return found


async def settle_finished(*, now: datetime | None = None) -> int:
    """Settle sources whose job ended without telling them; return how many."""
    now = now or datetime.now(UTC)
    rows = await (
        Source.get_pymongo_collection()
        .find(
            {
                "state": "text_pending",
                "is_deleted": False,
                "updated_at": {"$lt": now - SETTLE_AFTER},
            },
            {"user_id": 1, "task_refs": 1},
        )
        # Newest first: rows that can never be settled do not starve new ones.
        .sort("updated_at", -1)
        .to_list(length=_SETTLE_BATCH)
    )
    settled = 0
    for row in rows:
        done = await _jobs(row, "completed")
        ok = bool(done)
        if not ok:
            jobs = await _jobs(row, "error")
            # Failed only when every job of the source failed.
            if not jobs or len(jobs) != len(row.get("task_refs") or []):
                continue
            done = jobs
        kind, uid = done[-1]
        task = await _models()[kind].find_one({"uid": uid})
        if task is None:
            continue
        await hooks.settle_task(kind, task, ok=ok, reason=None if ok else "error")
        settled += 1
        logger.warning("library.healed task=%s ok=%s", uid, ok)
    return settled


async def title_new(*, now: datetime | None = None) -> int:
    """Give new untitled sources a title from their text; return how many."""
    from apps.dictation.services import file_title

    now = now or datetime.now(UTC)
    collection = Source.get_pymongo_collection()
    untitled = {
        "state": "text_ready",
        "is_deleted": False,
        "title": "",
        # The app names its own files; only what the bots bring has nobody to.
        "origin": {"$in": ["telegram", "bale"]},
        "created_at": {"$gt": now - TITLE_NEW_WITHIN},
        # Imported history is never charged for; a source is tried once.
        "backfill_run": None,
        "title_tried": {"$ne": True},
    }
    titled = 0
    for row in await collection.find(untitled).to_list(length=_TITLE_BATCH):
        claimed = await collection.find_one_and_update(
            {**untitled, "uid": row["uid"]}, {"$set": {"title_tried": True}}
        )
        done = await _jobs(row, "completed") if claimed is not None else []
        if not done:
            continue
        kind, uid = done[-1]
        job = await _models()[kind].get_pymongo_collection().find_one({"uid": uid})
        text = (job or {}).get("result")
        if not isinstance(text, str) or not text.strip():
            continue
        title = await file_title(
            text=text,
            tenant_id=row["tenant_id"],
            user_id=row["user_id"],
            workspace_id=job.get("workspace_id"),
        )
        if not title:
            continue
        await collection.update_one(
            {"uid": row["uid"], "title": ""},
            {"$set": {"title": title, "updated_at": datetime.now(UTC)}},
        )
        titled += 1
        logger.info("library.titled source=%s", row["uid"])
    return titled


async def run_once() -> None:
    """Do both passes; never raises."""
    for step in (settle_finished, title_new):
        try:
            await step()
        except Exception:
            logger.exception("library.heal_failed step=%s", step.__name__)
