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

from fastapi_mongo_base.core.exceptions import BaseHTTPException
from pydantic import TypeAdapter, ValidationError

from . import services
from .models import Source
from .schemas import ClientRef, SourceUpsert, TaskRef

logger = logging.getLogger(__name__)

TaskKind = Literal["transcribe", "ocr"]


class Job(Protocol):
    """What the library needs to know about a transcription or OCR job."""

    uid: str
    tenant_id: str | None
    user_id: str | None
    meta_data: dict[str, object] | None


_CLIENT_REF = TypeAdapter(ClientRef)
_KIND_OF: dict[str, Literal["recording", "document"]] = {
    "transcribe": "recording",
    "ocr": "document",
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


async def attach_task(kind: TaskKind, task: Job) -> None:
    """Join a new job to the library; never raises."""
    try:
        await _attach(kind, task)
    except Exception:
        logger.exception("library attach failed task=%s", getattr(task, "uid", "?"))


async def _attach(kind: TaskKind, task: Job) -> None:
    meta = _meta(task)
    client_ref = client_ref_of(task)
    if client_ref is None or meta.get("mode") == "process_only":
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
    # A resend of the same recording is one more job on the same source.
    refs = [*(existing.task_refs if existing else []), ref]
    refs = list({(r.kind, r.uid): r for r in refs}.values())
    data = SourceUpsert(
        kind=None if existing else _KIND_OF[kind],
        library_id=_text(task, "library_id"),
        duration_ms=_duration_ms(task),
        media_ref=_media_ref(task),
        state="text_pending",
        task_refs=refs,
    )
    try:
        await services.upsert_by_ref(
            tenant_id, user_id, client_ref, data, trace_id=_text(task, "trace_id")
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
        await services.upsert_by_ref(
            tenant_id, user_id, client_ref, data, trace_id=_text(task, "trace_id")
        )


async def settle_task(
    kind: TaskKind, task: Job, *, ok: bool, reason: str | None = None
) -> None:
    """Record that a job ended (text ready, or failed); never raises."""
    try:
        await _settle(kind, task, ok=ok, reason=reason)
    except Exception:
        logger.exception("library settle failed task=%s", getattr(task, "uid", "?"))


async def _settle(kind: TaskKind, task: Job, *, ok: bool, reason: str | None) -> None:
    source = await Source.find_one({
        "tenant_id": getattr(task, "tenant_id", None),
        "user_id": getattr(task, "user_id", None),
        "task_refs": {"$elemMatch": {"kind": kind, "uid": task.uid}},
    })
    if source is None:
        return
    wanted = "text_ready" if ok else "failed"
    if source.state == wanted:
        return
    # Another job of the same source may have given a text already: keep it.
    if not ok and source.state == "text_ready":
        return
    source.state = wanted
    await source.save()
    await services.record_event(
        source,
        "text_ready" if ok else "text_failed",
        reason=None if ok else (reason or "")[:120] or None,
        trace_id=_text(task, "trace_id"),
    )
