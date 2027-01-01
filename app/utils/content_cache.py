"""
Persist scoped extraction reuse and single-flight followers in MongoDB.

Every request owns its task, metadata and callback. A small registry elects one
producer using Mongo's unique _id; followers are settled from durable task rows.
Only extraction tasks participate, never chat/completion or user instructions.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import parse_qsl, urlsplit

import httpx
from fastapi_mongo_base.models import BaseEntity
from fastapi_mongo_base.tasks import TaskStatusEnum
from pydantic import BaseModel
from pymongo import ReturnDocument
from pymongo.asynchronous.collection import AsyncCollection
from pymongo.errors import DuplicateKeyError

from apps.transcribe.model_names import MIRZA_STT_TINY
from server.config import Settings
from utils.free_fallback.policy import PARKED_FALLBACK_STATES
from utils.prom import REGISTRY, Counter

if TYPE_CHECKING:
    from apps.ocr.models import OcrTask
    from apps.transcribe.models import TranscribeTask
    from apps.webpage.models import WebpageTask
    from apps.youtube.models import YoutubeTranscriptTask

    type ExtractionTask = OcrTask | TranscribeTask | WebpageTask | YoutubeTranscriptTask

logger = logging.getLogger(__name__)


def _ocr_refine_models() -> tuple[str, ...]:
    """Return the OCR refine model list, so changing it changes the cache key."""
    from apps.ocr.refine import refine_model_chain

    return refine_model_chain().models


REVISION = 1
WAIT_LIMIT = timedelta(hours=2)
FREE_FALLBACK_FIELDS = (
    "is_free_fallback",
    "fallback_tier",
    "fallback_state",
    "fallback_notice",
)
# Speaker data of a transcription (apps/transcribe/speakers.py). A reused
# result must come with the same speakers as the original, or none.
SPEAKER_FIELDS = ("segments", "speakers", "diarization")
KINDS = {
    "TranscribeTask": "file_url",
    "OcrTask": "file_url",
    "WebpageTask": "url",
    "YoutubeTranscriptTask": "video_id",
}
EVENTS = REGISTRY.register(
    Counter(
        "mirza_toolkit_content_cache_total",
        "Extraction cache decisions and follower outcomes.",
        {"outcome": ("miss", "hit", "waiting", "completed", "failed", "refresh")},
    )
)
_X_HOSTS = {
    "x.com",
    "www.x.com",
    "twitter.com",
    "www.twitter.com",
    "mobile.twitter.com",
}
_SHARE_KEYS = {
    "s",
    "t",
    "ref_src",
    "ref_url",
    "utm_source",
    "utm_medium",
    "utm_campaign",
}


def canonical_source(url: str) -> str:
    """Collapse known X share links; preserve signed URLs and content selectors."""
    try:
        parsed = urlsplit(url)
        match = re.fullmatch(r"/[^/]+/status/(\d+)/?", parsed.path)
        if (
            parsed.scheme in {"http", "https"}
            and parsed.netloc.lower() in _X_HOSTS
            and match
            and not parsed.fragment
            and all(key in _SHARE_KEYS for key, _ in parse_qsl(parsed.query))
        ):
            return f"x:{match[1]}"
    except ValueError:
        pass
    return url


def _scope(task: ExtractionTask) -> dict[str, object]:
    return {
        key: getattr(task, key, None)
        for key in ("tenant_id", "user_id", "workspace_id")
    }


async def _media_content_hash(source: str) -> str | None:
    """Read Media's authenticated SHA256 ETag without downloading the file."""
    base = (Settings.media_base_url or "").rstrip("/")
    if not base or not Settings.media_api_key:
        return None
    configured, submitted = urlsplit(base), urlsplit(source)
    prefix = f"{configured.path.rstrip('/')}/f/"
    if (
        configured.scheme != submitted.scheme
        or configured.netloc.lower() != submitted.netloc.lower()
        or not submitted.path.startswith(prefix)
    ):
        return None
    file_uid = submitted.path[len(prefix) :].split("/", 1)[0]
    if not file_uid or not re.fullmatch(r"[0-9a-fA-F-]{16,64}", file_uid):
        return None
    try:
        async with httpx.AsyncClient(
            base_url=f"{base}/",
            headers={"x-api-key": Settings.media_api_key},
            timeout=5,
        ) as client:
            response = await client.head(f"f/{file_uid}", params={"details": "true"})
        if response.status_code != 200:
            return None
        etag = response.headers.get("etag", "").strip().removeprefix("W/").strip('"')
        return (
            f"media-sha256:{etag.lower()}"
            if re.fullmatch(r"[0-9a-f]{64}", etag)
            else None
        )
    except httpx.HTTPError:
        logger.info("content_cache.media_hash_unavailable")
        return None


async def cache_key(task: ExtractionTask) -> str | None:
    """Hash the content identity, owner and effective processing options."""
    field = KINDS.get(type(task).__name__)
    if field is None:
        return None
    source = getattr(task, "content_source", None) or getattr(task, field)
    # Inline uploads are intentionally outside the first URL-cache contract.
    if field != "video_id" and not source.startswith(("https://", "http://")):
        return None
    options = {
        key: getattr(task, key, None)
        for key in ("provider", "model", "ocr_engine", "ocr_refine", "ocr_instruction")
    }
    if type(task).__name__ == "TranscribeTask":
        options.update({
            # A fixed label, not the model in use: a Soniox model upgrade must
            # keep returning saved results for repeated files (no second charge).
            "soniox_model": "stt-async-preview",
            "language_hints": ("fa", "en"),
            "language_identification": True,
            "speaker_diarization": True,
            "chunking": Settings.transcribe_enable_chunking,
            "chunk_min_minutes": Settings.transcribe_chunk_min_minutes,
            "chunk_max_minutes": Settings.transcribe_chunk_max_minutes,
            "chunk_min_silence_ms": Settings.transcribe_chunk_min_silence_ms,
            "chunk_silence_threshold": Settings.transcribe_chunk_silence_threshold,
            "chunk_format": Settings.transcribe_chunk_format,
            "chunking_fallback_single": Settings.transcribe_chunking_fallback_single,
        })
        if options.get("provider") == "shenava":
            # Economy results from before the language check (0.1.115) may be
            # Persian-model text for English audio: never reuse them. Only
            # economy keys change; Soniox results keep their keys.
            options["economy_engine"] = 2
        if getattr(task, "mirza_model", None) == MIRZA_STT_TINY:
            # Same provider as economy, another model per language.
            options["tiny_language"] = (task.language or "auto").strip().lower()
    if type(task).__name__ == "OcrTask":
        ocr = cast("OcrTask", task)
        if ocr.max_pages:
            # Only when set: a new key for every file would forget saved results.
            options["max_pages"] = ocr.max_pages
        options.update({
            "ocr_engine": ocr.ocr_engine or Settings.ocr_engine,
            "ocr_refine": ocr.ocr_refine or ("on" if Settings.ocr_refine else "off"),
            "vlm_model": Settings.ocr_vlm_model,
            # The refine models live in ocr_refine.yaml, not in Settings.
            "refine_models": list(_ocr_refine_models()),
            "refine_briefing_max_chars": Settings.ocr_refine_briefing_max_chars,
            "refine_chunk_max_chars": Settings.ocr_refine_chunk_max_chars,
            "fast_lang_engine": Settings.ocr_fast_lang_engine,
            "pipeline_dpi": Settings.ocr_pipeline_dpi,
            "pipeline_enable_layout": Settings.ocr_pipeline_enable_layout,
            "pipeline_enable_preprocessing": Settings.ocr_pipeline_enable_preprocessing,
            "layout_confidence_threshold": Settings.ocr_layout_confidence_threshold,
            "di_crop_padding_ratio": Settings.ocr_di_crop_padding_ratio,
            "di_iou_threshold": Settings.ocr_di_iou_threshold,
            "di_output_debug": Settings.ocr_di_output_debug,
        })
    identity = await _media_content_hash(source)
    # Media URLs may name an owned upload that is unavailable to another
    # identity. Never key its hash outside the same owner/workspace scope.
    if identity is None:
        identity = canonical_source(source)
    payload = [REVISION, type(task).__name__, _scope(task), identity, options]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _lifetime(task: ExtractionTask) -> timedelta:
    return (
        timedelta(hours=1)
        if type(task).__name__ == "WebpageTask"
        else timedelta(days=30)
    )


def _hedged(source: ExtractionTask) -> bool:
    """Tell whether the hedge's backup engine produced this result."""
    return bool((getattr(source, "meta_data", None) or {}).get("hedged"))


def _usable(source: ExtractionTask, now: datetime) -> bool:
    if source.is_deleted:
        return False
    # A task parked for the user's free-tier answer never produces a result on
    # its own; a follower would wait for it for the whole wait limit.
    if getattr(source, "fallback_state", None) in PARKED_FALLBACK_STATES:
        return False
    # A free-tier result came from the weaker engine. Handing it out later
    # would give a user who has since topped up the weak text for free.
    if source.task_status == TaskStatusEnum.completed and getattr(
        source, "is_free_fallback", False
    ):
        return False
    # Same for a standard request that the Soniox hedge served from Shenava
    # (apps/transcribe/hedge.py): later requests get a fresh Soniox run.
    if source.task_status == TaskStatusEnum.completed and _hedged(source):
        return False
    # A meeting's file task run from its live text (apps/transcribe/compose.py)
    # is not a transcription of the file: it is never handed to another task.
    if (getattr(source, "meta_data", None) or {}).get("compose_report"):
        return False
    age = now - _utc(source.created_at)
    if source.task_status == TaskStatusEnum.completed:
        return bool(source.result and source.result.strip()) and age < _lifetime(source)
    return (
        source.task_status
        in {
            TaskStatusEnum.draft,
            TaskStatusEnum.init,
            TaskStatusEnum.processing,
        }
        and age < WAIT_LIMIT
    )


def _composed(task: ExtractionTask) -> bool:
    """
    Tell whether the task's text comes from its own live links.

    Such a task (apps/transcribe/compose.py) never takes another task's text.
    """
    from apps.transcribe import compose

    return type(task).__name__ == "TranscribeTask" and compose.enabled_for(task)


def _registry(task: ExtractionTask) -> AsyncCollection[dict[str, Any]]:
    return type(task).get_pymongo_collection().database["content_cache_sources"]


async def _legacy_source(
    task: ExtractionTask, key: str, now: datetime
) -> ExtractionTask | None:
    """Reuse pre-cache successes only when their original URL is still known."""
    field = KINDS[type(task).__name__]
    # Old OCR rows do not record effective server defaults; their compatibility
    # cannot be proven after an engine/configuration change.
    if type(task).__name__ == "OcrTask":
        return None
    source = getattr(task, "content_source", None) or getattr(task, field)
    identity = canonical_source(source)
    lookup: object = source
    if identity.startswith("x:"):
        post_id = identity.split(":", 1)[1]
        lookup = {
            "$regex": rf"^https?://(?:www\.|mobile\.)?(?:x|twitter)\.com/[^/]+/status/{post_id}/?(?:\?.*)?$"
        }
    candidates = (
        await type(task)
        .find({
            **_scope(task),
            "is_deleted": False,
            "uid": {"$ne": task.uid},
            "cache_source_uid": None,
            "task_status": "completed",
            "created_at": {"$gt": now - _lifetime(task)},
            field: lookup,
        })
        .sort("-created_at")
        .limit(20)
        .to_list()
    )
    for candidate in candidates:
        # A row that already went through the cache keeps the key it was made
        # with. Recomputing it would use today's settings and wrongly match a
        # result made with older ones (e.g. another Soniox model); the caller
        # then rejects that row by its stored key and asks again, forever.
        stored_key = getattr(candidate, "content_cache_key", None)
        if stored_key is not None and stored_key != key:
            continue
        if await cache_key(candidate) == key and _usable(candidate, now):
            return candidate
    return None


async def reuse_or_register(
    item: BaseEntity, *, refresh: bool = False, now: datetime | None = None
) -> bool:
    """Elect a producer, or persist a follower and skip billable processing."""
    if type(item).__name__ not in KINDS:
        return False
    task = cast("ExtractionTask", item)
    key = None if _composed(task) else await cache_key(task)
    if key is None:
        return False
    now = now or datetime.now(UTC)
    task.content_cache_key = key
    task.content_source = getattr(task, KINDS[type(task).__name__])
    task.cache_refresh = refresh
    await task.save()
    registry = _registry(task)
    if refresh:
        await registry.update_one(
            {"_id": key},
            {
                "$set": {
                    "source_uid": task.uid,
                    "expires_at": now + max(WAIT_LIMIT, _lifetime(task)),
                }
            },
            upsert=True,
        )
        EVENTS.inc(outcome="refresh")
        return False
    while True:
        record = await registry.find_one({"_id": key})
        if record is None:
            legacy = await _legacy_source(task, key, now)
            source = legacy or task
            try:
                record = await registry.find_one_and_update(
                    {"_id": key},
                    {
                        "$setOnInsert": {
                            "source_uid": source.uid,
                            "expires_at": _utc(source.created_at)
                            + max(WAIT_LIMIT, _lifetime(source)),
                        }
                    },
                    upsert=True,
                    return_document=ReturnDocument.AFTER,
                )
            except DuplicateKeyError:
                continue
        if record is None:
            continue
        if record["source_uid"] == task.uid:
            EVENTS.inc(outcome="miss")
            return False
        source = await type(task).find_one({
            **_scope(task),
            "uid": record["source_uid"],
            "is_deleted": False,
        })
        source_key = getattr(source, "content_cache_key", None) or (
            await cache_key(source) if source else None
        )
        if source and source_key == key and _usable(source, now):
            task.cache_source_uid = source.uid
            task.task_status = TaskStatusEnum.init
            task.task_report = "Waiting for existing content processing"
            await task.save()
            outcome = (
                "hit" if source.task_status == TaskStatusEnum.completed else "waiting"
            )
            EVENTS.inc(outcome=outcome)
            logger.info(
                "content_cache.reuse task=%s source=%s outcome=%s",
                task.uid,
                source.uid,
                outcome,
            )
            return True
        await registry.delete_one({"_id": key, "source_uid": record["source_uid"]})


async def resolve_follower(
    task: ExtractionTask, *, now: datetime | None = None
) -> bool:
    """Atomically finish a follower from its source; one worker emits the result."""
    if not task.cache_source_uid or task.task_status != TaskStatusEnum.init:
        return False
    now = now or datetime.now(UTC)
    source = await type(task).find_one({
        **_scope(task),
        "uid": task.cache_source_uid,
        "is_deleted": False,
    })
    success = bool(
        source
        and source.task_status == TaskStatusEnum.completed
        and source.result
        and source.result.strip()
    )
    failed = source is None or (
        source.task_status in {TaskStatusEnum.error, TaskStatusEnum.completed}
        and not success
    )
    expired = now - _utc(task.created_at) >= WAIT_LIMIT
    if not success and not failed and not expired:
        return False
    fields = {
        "task_status": "completed" if success else "error",
        "task_report": "Reused previously processed content"
        if success
        else "Cached source processing failed; retry the request",
        "result": source.result if success else None,
        "usage_amount": 0.0,
        "usage_id": None,
        "provider_meta": source.provider_meta if success else None,
        "task_progress": 100 if success else -1,
        "task_end_at": now,
        "updated_at": now,
    }
    if success:
        fields.update({
            name: _plain(getattr(source, name, None))
            for name in SPEAKER_FIELDS
            if hasattr(source, name)
        })
        # A waiter that shared a free-tier run keeps its notice and top-up hint.
        fields.update({
            name: getattr(source, name)
            for name in FREE_FALLBACK_FIELDS
            if hasattr(source, name)
        })
        if _hedged(source):
            # A waiter that shared a hedged run gets the backup-engine note too
            # (the bot shows it when meta_data says hedged/served_by).
            fields["meta_data"] = {
                **(task.meta_data or {}),
                "hedged": True,
                "served_by": (source.meta_data or {}).get("served_by"),
            }
    doc = (
        await type(task)
        .get_pymongo_collection()
        .find_one_and_update(
            {
                "uid": task.uid,
                "task_status": "init",
                "cache_source_uid": task.cache_source_uid,
            },
            {"$set": fields},
            return_document=ReturnDocument.AFTER,
        )
    )
    if doc is None:
        return False
    finished = type(task).model_validate(doc)
    for name in fields:
        setattr(task, name, getattr(finished, name))
    # The result is durable before notification. Existing clients can still poll
    # if a callback is lost or this process stops after the atomic update.
    await finished.emit_signals(finished)
    outcome = "completed" if success else "failed"
    EVENTS.inc(outcome=outcome)
    logger.info("content_cache.settled task=%s outcome=%s", task.uid, outcome)
    return True


def _plain(value: object) -> object:
    """Pydantic models (or lists of them) as plain dicts, ready for Mongo $set."""
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if isinstance(value, BaseModel):
        return value.model_dump()
    return value


def _models() -> tuple[type[ExtractionTask], ...]:
    from apps.ocr.models import OcrTask
    from apps.transcribe.models import TranscribeTask
    from apps.webpage.models import WebpageTask
    from apps.youtube.models import YoutubeTranscriptTask

    return OcrTask, TranscribeTask, WebpageTask, YoutubeTranscriptTask


async def init_indexes() -> None:
    """Create bounded follower lookups and expire obsolete registry pointers."""
    for model in _models():
        collection = model.get_pymongo_collection()
        await collection.create_index([("task_status", 1), ("cache_source_uid", 1)])
        # file_url can be a large inline data URL; never put it in an index.
        await collection.create_index([
            ("tenant_id", 1),
            ("user_id", 1),
            ("created_at", -1),
        ])
        await collection.database["content_cache_sources"].create_index(
            "expires_at", expireAfterSeconds=0
        )


async def reconcile_once() -> None:
    """Resume followers from durable rows, including after process restarts."""
    for model in _models():
        tasks = (
            await model
            .find({
                "is_deleted": False,
                "task_status": "init",
                "cache_source_uid": {"$nin": [None, ""]},
            })
            .sort("updated_at")
            .limit(100)
            .to_list()
        )
        for task in tasks:
            try:
                await resolve_follower(task)
                # Rotate pending rows so long jobs cannot starve ready followers.
                await model.get_pymongo_collection().update_one(
                    {"uid": task.uid, "task_status": "init"},
                    {"$set": {"updated_at": datetime.now(UTC)}},
                )
            except Exception:
                logger.exception("content_cache.settle_failed task=%s", task.uid)


async def run_reconciler() -> None:
    """Settle duplicates without keeping an HTTP request or queue slot open."""
    while True:
        try:
            await reconcile_once()
        except Exception:
            logger.exception("content_cache.reconcile_failed")
        await asyncio.sleep(2)
