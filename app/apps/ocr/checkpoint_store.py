"""
Redis-backed per-page checkpoint store for resumable OCR jobs.

OCR tasks run as in-process FastAPI background tasks, not a separate
worker queue -- if the process crashes or restarts mid-document, all
in-memory progress is normally lost and the job has to restart from page
1. Persisting each page's result to Redis as soon as it's done lets a
resumed run skip pages it already finished.

Degrades to "no resumability" (not an error) when Redis isn't configured:
every function is a safe no-op/empty-result in that case, matching how
this whole feature is optional infra layered on top of an already-working
pipeline, not a hard dependency.
"""

from __future__ import annotations

import json
import logging
from typing import Protocol

from utils.redis_client import get_redis

logger = logging.getLogger(__name__)

_TTL_SECONDS = 24 * 3600


def _key(task_uid: str) -> str:
    return f"ocr:pages:{task_uid}"


# How the pages were cut (engine mode, page count). Kept in the same hash;
# not a page.
_LAYOUT_FIELD = "_layout"


def _content_id(content_key: str) -> str:
    return f"content:{content_key}"


class _Task(Protocol):
    uid: str


def _shared_key(task: _Task) -> str | None:
    """Return the content key whose pages this task may share, if any."""
    if getattr(task, "cache_refresh", False):
        return None
    return getattr(task, "content_cache_key", None)


async def pages_id(task: _Task, layout: str) -> str:
    """
    Return the id a run saves its pages under.

    Pages belong to the content (file hash, owner, options: the content cache
    key), not to one task. A resend of a failed document picks up the pages
    an earlier attempt paid for instead of paying the provider for them again
    (2026-10-31: one manhwa PDF was started over seven times). A run asked to
    start fresh (refresh), or a file with no content key, keeps its own pages.

    ``layout`` says how the pages were cut. If it differs from the saved one
    (e.g. a deploy changed how tall pages are split), the old pages do not
    fit and are dropped.
    """
    key = _shared_key(task)
    if not key:
        return task.uid
    run = _content_id(key)
    redis = get_redis()
    if redis is None:
        return run
    try:
        if not await redis.exists(_key(run)) and await redis.exists(_key(task.uid)):
            # A task resumed after this change keeps the pages it saved before.
            await redis.rename(_key(task.uid), _key(run))
        saved = await redis.hget(_key(run), _LAYOUT_FIELD)
        if saved is not None and saved != layout:
            logger.info("OCR pages of %s were cut differently; starting over", run)
            await redis.delete(_key(run))
        async with redis.pipeline(transaction=True) as pipe:
            pipe.hset(_key(run), _LAYOUT_FIELD, layout)
            pipe.expire(_key(run), _TTL_SECONDS)
            await pipe.execute()
    except Exception:
        logger.exception("Failed to prepare saved pages for task %s", task.uid)
    return run


async def clear_finished(task: _Task) -> None:
    """Drop the pages of a completed task; its result is now cached whole."""
    await clear(task.uid)
    key = _shared_key(task)
    if key:
        await clear(_content_id(key))


async def save_page(task_uid: str, page_number: int, data: dict) -> None:
    """Persist one page's completed result so a crashed job can resume past it."""
    redis = get_redis()
    if redis is None:
        return
    try:
        async with redis.pipeline(transaction=True) as pipe:
            pipe.hset(_key(task_uid), str(page_number), json.dumps(data))
            pipe.expire(_key(task_uid), _TTL_SECONDS)
            await pipe.execute()
    except Exception:
        logger.exception(
            "Failed to checkpoint page %d for task %s", page_number, task_uid
        )


async def load_pages(task_uid: str) -> dict[int, dict]:
    """Load any previously-checkpointed pages for a task (empty if none/unavailable)."""
    redis = get_redis()
    if redis is None:
        return {}
    try:
        raw = await redis.hgetall(_key(task_uid))
    except Exception:
        logger.exception("Failed to load checkpoints for task %s", task_uid)
        return {}

    pages: dict[int, dict] = {}
    for page_str, data_str in raw.items():
        if page_str == _LAYOUT_FIELD:
            continue
        try:
            pages[int(page_str)] = json.loads(data_str)
        except (ValueError, json.JSONDecodeError):
            logger.warning(
                "Skipping malformed checkpoint page=%s for task %s",
                page_str,
                task_uid,
            )
    return pages


async def clear(task_uid: str) -> None:
    """Drop checkpoints once a task reaches a terminal state (completed or error)."""
    redis = get_redis()
    if redis is None:
        return
    try:
        await redis.delete(_key(task_uid))
    except Exception:
        logger.exception("Failed to clear checkpoints for task %s", task_uid)
