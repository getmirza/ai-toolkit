"""
Where the existing jobs meet the library.

Transcription and OCR call :func:`attach_task` when a job is made and
:func:`settle_task` when it ends. Both are protected: whatever goes wrong here is
logged and swallowed, because a library problem must never fail the user's job.

A job joins the library only when its ``meta_data`` carries a ``client_ref``
(the app's fixed id for the recording). ``meta_data.library_id`` picks the
library; ``meta_data.mode = "process_only"`` keeps it out of the library
altogether. Nothing is ever deleted here.
"""

from __future__ import annotations

import logging
from typing import Literal, Protocol
from urllib.parse import urlsplit

from fastapi_mongo_base.core.exceptions import BaseHTTPException
from pydantic import TypeAdapter, ValidationError

from . import services
from .models import Source
from .schemas import (
    LINK_URL_MAX_CHARS,
    ClientRef,
    ForwardFrom,
    Origin,
    SourceKind,
    SourceUpsert,
    TaskRef,
)

logger = logging.getLogger(__name__)

TaskKind = Literal["transcribe", "ocr", "youtube", "webpage"]
LinkTaskKind = Literal["youtube", "webpage"]


class Job(Protocol):
    """What the library needs to know about a transcription or OCR job."""

    uid: str
    tenant_id: str | None
    user_id: str | None
    meta_data: dict[str, object] | None


_CLIENT_REF = TypeAdapter(ClientRef)
_FORWARD_FROM = TypeAdapter(ForwardFrom)
_KIND_OF: dict[TaskKind, SourceKind] = {
    "transcribe": "recording",
    "ocr": "document",
    "youtube": "link",
    "webpage": "link",
}
_LINK_TASK_KIND: dict[str, LinkTaskKind] = {
    "YoutubeTranscriptTask": "youtube",
    "WebpageTask": "webpage",
}
# A media address is short; an inline payload never belongs in the library.
_MAX_MEDIA_REF = 500


def _meta(task: Job) -> dict[str, object]:
    meta = getattr(task, "meta_data", None)
    return meta if isinstance(meta, dict) else {}


def _text(task: Job, key: str) -> str | None:
    value = _meta(task).get(key)
    return value if isinstance(value, str) and value else None


def client_ref_of(task: Job) -> str | None:
    """Return the app's fixed id for this job, or None when it has none."""
    raw = _meta(task).get("client_ref")
    if not isinstance(raw, str):
        return None
    try:
        return _CLIENT_REF.validate_python(raw)
    except ValidationError:
        return None


def _media_ref(task: Job) -> str | None:
    url = getattr(task, "file_url", None)
    if not isinstance(url, str) or url.startswith("data:"):
        return None
    return url if len(url) <= _MAX_MEDIA_REF else None


def _duration_ms(task: Job) -> int | None:
    seconds = getattr(task, "audio_duration_seconds", None)
    if isinstance(seconds, int | float) and seconds >= 0:
        return round(seconds * 1000)
    return None


def _valid_url(value: object) -> str | None:
    if not isinstance(value, str) or len(value) > LINK_URL_MAX_CHARS:
        return None
    try:
        parsed = urlsplit(value)
    except ValueError:
        return None
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    return value


def _source_url(kind: TaskKind, task: Job) -> str | None:
    if source_url := _valid_url(_meta(task).get("source_url")):
        return source_url
    if kind == "youtube":
        video_id = getattr(task, "video_id", None)
        if isinstance(video_id, str) and video_id:
            return f"https://www.youtube.com/watch?v={video_id}"
    if kind == "webpage":
        return _valid_url(getattr(task, "url", None))
    return None


def _forward_from(task: Job) -> ForwardFrom | None:
    raw = _meta(task).get("forward_from")
    if raw is None:
        return None
    try:
        return _FORWARD_FROM.validate_python(raw)
    except ValidationError:
        return None


def _origin(task: Job) -> Origin | None:
    meta = _meta(task)
    platform = meta.get("platform")
    if meta.get("source") != "mirza-bot":
        return None
    if platform == "telegram":
        return "telegram"
    if platform == "bale":
        return "bale"
    return None


def _title(task: Job) -> str | None:
    meta = _meta(task)
    for key in ("title", "file_name_hint", "file_name", "name"):
        value = meta.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()[:200]
    provider_meta = getattr(task, "provider_meta", None)
    if isinstance(provider_meta, dict):
        value = provider_meta.get("title")
        if isinstance(value, str) and value.strip():
            return value.strip()[:200]
    return None


async def attach_task(kind: TaskKind, task: Job) -> None:
    """Join a new job to the library; never raises."""
    try:
        await _attach(kind, task)
    except Exception:
        logger.exception("library attach failed task=%s", getattr(task, "uid", "?"))


async def attach_link_task(task: Job) -> None:
    """Attach a supported link task at the shared task-creation boundary."""
    kind = _LINK_TASK_KIND.get(type(task).__name__)
    if kind is not None:
        await attach_task(kind, task)


async def _attach(kind: TaskKind, task: Job) -> None:
    meta = _meta(task)
    client_ref = client_ref_of(task)
    if (
        client_ref is None
        or meta.get("mode") == "process_only"
        or meta.get("realtime") is True
    ):
        return
    tenant_id = getattr(task, "tenant_id", None)
    user_id = getattr(task, "user_id", None)
    if not tenant_id or not user_id:
        return
    ref = TaskRef(kind=kind, uid=task.uid)
    existing = await Source.find_one({
        "tenant_id": tenant_id,
        "user_id": user_id,
        "client_ref": client_ref,
    })
    source_url = _source_url(kind, task)
    data = SourceUpsert(
        kind="link" if source_url else (None if existing else _KIND_OF[kind]),
        library_id=_text(task, "library_id"),
        title=_title(task),
        duration_ms=_duration_ms(task),
        media_ref=_media_ref(task),
        url=source_url,
        forward_from=_forward_from(task),
        state=None if existing and existing.state == "text_ready" else "text_pending",
    )
    try:
        source, _ = await services.upsert_by_ref(
            tenant_id,
            user_id,
            client_ref,
            data,
            trace_id=_text(task, "trace_id"),
            origin=_origin(task),
        )
    except BaseHTTPException as error:
        # An unknown or archived library: the recording still goes to the main one.
        if data.library_id is None:
            raise
        logger.warning(
            "library %s refused (%s); using the main one",
            data.library_id,
            error.status_code,
        )
        data.library_id = None
        source, _ = await services.upsert_by_ref(
            tenant_id,
            user_id,
            client_ref,
            data,
            trace_id=_text(task, "trace_id"),
            origin=_origin(task),
        )
    await Source.get_pymongo_collection().update_one(
        {"uid": source.uid},
        {"$addToSet": {"task_refs": ref.model_dump()}},
    )


async def settle_task(
    kind: TaskKind, task: Job, *, ok: bool, reason: str | None = None
) -> None:
    """Record that a job ended (text ready, or failed); never raises."""
    try:
        await _settle(kind, task, ok=ok, reason=reason)
    except Exception:
        logger.exception("library settle failed task=%s", getattr(task, "uid", "?"))


async def settle_link_task(task: Job) -> None:
    """Settle a supported terminal link task; never raises through its hook."""
    kind = _LINK_TASK_KIND.get(type(task).__name__)
    if kind is None:
        return
    status = getattr(task, "task_status", None)
    status_value = getattr(status, "value", status)
    ok = status_value == "completed"
    reason = None
    if not ok:
        for key in ("failure_code", "task_report", "result"):
            value = getattr(task, key, None)
            if isinstance(value, str) and value:
                reason = value
                break
    await settle_task(kind, task, ok=ok, reason=reason)


async def _settle(kind: TaskKind, task: Job, *, ok: bool, reason: str | None) -> None:
    source = await Source.find_one({
        "tenant_id": getattr(task, "tenant_id", None),
        "user_id": getattr(task, "user_id", None),
        "task_refs": {"$elemMatch": {"kind": kind, "uid": task.uid}},
    })
    if source is None:
        return
    wanted = "text_ready" if ok else "failed"
    title = _title(task)
    title_changed = bool(title and not source.title)
    if title_changed:
        source.title = title or ""
    if source.state == wanted and not title_changed:
        return
    # Another job of the same source may have given a text already: keep it.
    if not ok and source.state == "text_ready":
        if title_changed:
            await source.save()
        return
    source.state = wanted
    await source.save()
    await services.record_event(
        source,
        "text_ready" if ok else "text_failed",
        reason=None if ok else (reason or "")[:120] or None,
        trace_id=_text(task, "trace_id"),
    )
