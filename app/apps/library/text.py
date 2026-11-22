"""
Read the text of a source from the job that made it.

The library never keeps the text. A source points at its transcription or OCR
job (``task_refs``); this module reads the newest finished job and returns one
page of it. Rows are read raw, so old rows with missing fields still work.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from fastapi_mongo_base.core.exceptions import BaseHTTPException

from apps.ocr.models import OcrTask
from apps.transcribe.models import TranscribeTask
from apps.webpage.models import WebpageTask
from apps.youtube.models import YoutubeTranscriptTask

from . import services
from .models import Source
from .schemas import (
    JobKind,
    SegmentView,
    SourceText,
    SpeakerView,
    TextJob,
    TextState,
)

logger = logging.getLogger(__name__)

SEGMENTS_DEFAULT_LIMIT = 200
SEGMENTS_MAX_LIMIT = 500
TEXT_DEFAULT_LIMIT = 20_000
TEXT_MAX_LIMIT = 100_000
_FINISHED = {"completed", "done"}
_FAILED = {"error"}
_MAX_REASON = 120
_EPOCH = datetime.min.replace(tzinfo=UTC)

# (kind in task_refs) -> the collection that holds that kind of job
_MODELS: dict[JobKind, Any] = {
    "transcribe": TranscribeTask,
    "ocr": OcrTask,
    "youtube": YoutubeTranscriptTask,
    "webpage": WebpageTask,
}


def _moment(row: dict[str, Any]) -> datetime:
    value = row.get("updated_at") or row.get("created_at")
    if not isinstance(value, datetime):
        return _EPOCH
    return value if value.tzinfo else value.replace(tzinfo=UTC)


async def _jobs(source: Source) -> list[tuple[JobKind, dict[str, Any]]]:
    """Load the live jobs of this user that the source points at."""
    found: list[tuple[JobKind, dict[str, Any]]] = []
    for ref in source.task_refs:
        if ref.kind == "link":
            continue
        model = _MODELS[ref.kind]
        row = await model.get_pymongo_collection().find_one({
            "uid": ref.uid,
            "tenant_id": source.tenant_id,
            "user_id": source.user_id,
            "is_deleted": {"$ne": True},
        })
        if row is not None:
            found.append((ref.kind, row))
    return found


def _has_text(row: dict[str, Any]) -> bool:
    return bool(row.get("segments")) or bool(row.get("result"))


def _segment(raw: object) -> SegmentView | None:
    if not isinstance(raw, dict) or not isinstance(raw.get("text"), str):
        return None
    return SegmentView(
        start=float(raw.get("start") or 0),
        end=float(raw.get("end") or raw.get("start") or 0),
        speaker=int(raw.get("speaker") or 1),
        text=raw["text"],
    )


def _speaker(raw: dict[str, Any]) -> SpeakerView:
    return SpeakerView(
        id=int(raw["id"]),
        label=str(raw.get("label") or f"گوینده {raw['id']}"),
        seconds=float(raw.get("seconds") or 0),
    )


def _speakers(row: dict[str, Any]) -> list[SpeakerView]:
    return [
        _speaker(raw)
        for raw in row.get("speakers") or []
        if isinstance(raw, dict) and raw.get("id") is not None
    ]


def _clamp(limit: int | None, default: int, cap: int) -> int:
    return default if limit is None else max(1, min(limit, cap))


def _base(source: Source, state: TextState) -> SourceText:
    return SourceText(
        id=source.uid,
        kind=source.kind,
        title=source.title,
        state=source.state,
        duration_ms=source.duration_ms,
        language=source.language,
        text_state=state,
    )


def _page(
    page: SourceText, kind: JobKind, row: dict[str, Any], offset: int, limit: int | None
) -> SourceText:
    page.job = TextJob(kind=kind, uid=str(row["uid"]))
    segments = [s for s in map(_segment, row.get("segments") or []) if s]
    if segments:
        size = _clamp(limit, SEGMENTS_DEFAULT_LIMIT, SEGMENTS_MAX_LIMIT)
        page.mode = "segments"
        page.total = len(segments)
        page.segments = segments[offset : offset + size]
        page.speakers = _speakers(row)
        end = offset + size
    else:
        body = str(row.get("result") or "")
        size = _clamp(limit, TEXT_DEFAULT_LIMIT, TEXT_MAX_LIMIT)
        page.mode = "text"
        page.total = len(body)
        page.text = body[offset : offset + size]
        end = offset + size
    page.offset = offset
    page.next_offset = end if end < page.total else None
    return page


async def read_text(
    tenant_id: str,
    user_id: str,
    source_id: str,
    *,
    offset: int = 0,
    limit: int | None = None,
    trace_id: str | None = None,
) -> SourceText:
    """Return one page of a source's text, or say why there is none."""
    source = await services.get_source(tenant_id, user_id, source_id)
    if source.is_deleted:
        raise BaseHTTPException(
            status_code=404,
            error_code="source_not_found",
            detail="Source not found",
            message={"en": "Source not found", "fa": "پرونده پیدا نشد"},
        )
    jobs = await _jobs(source)
    ready = sorted(
        (j for j in jobs if j[1].get("task_status") in _FINISHED and _has_text(j[1])),
        key=lambda j: _moment(j[1]),
        reverse=True,
    )
    if ready:
        kind, row = ready[0]
        page = _page(_base(source, "ready"), kind, row, offset, limit)
    else:
        page = _unfinished(source, jobs)
    logger.info(
        "library text source=%s state=%s mode=%s offset=%s trace=%s",
        source.uid,
        page.text_state,
        page.mode,
        offset,
        trace_id,
    )
    return page


def _unfinished(
    source: Source, jobs: list[tuple[JobKind, dict[str, Any]]]
) -> SourceText:
    """Say pending, failed or missing, from the newest job that exists."""
    if not jobs:
        return _base(source, "missing")
    kind, row = max(jobs, key=lambda j: _moment(j[1]))
    status = row.get("task_status")
    finished = status in _FINISHED
    failed = status in _FAILED or finished  # finished without text counts as failed
    page = _base(source, "failed" if failed else "pending")
    page.job = TextJob(kind=kind, uid=str(row["uid"]))
    if failed:
        code = row.get("failure_code")
        page.failure_reason = (str(code) if code else "failed")[:_MAX_REASON]
    return page
