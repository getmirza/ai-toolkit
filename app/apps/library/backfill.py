"""
Backfill: one library source for each existing transcription and OCR job.

Dry run by default. ``plan`` reads and writes nothing (it does not even make a
user's main library); ``run`` makes the missing sources. Safe to repeat: a job
that already has a source (``task_refs`` holds its kind and uid) is skipped.
``rollback`` removes exactly what this module made (``origin="backfill"``).

Jobs are only read, straight from their collections with a short projection, so
a legacy row that no longer fits the model cannot stop the run, and no job is
ever changed or deleted. Only an *address* of the audio or file is kept
(``media_ref``), never a ``data:`` URL, which is content.

Run inside the app container, same settings as the service::

    python -m apps.library.backfill --dry-run             # report only (default)
    python -m apps.library.backfill --run                 # the owner approves this
    python -m apps.library.backfill --run --user ID --limit 20
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from apps.ocr.models import OcrTask
from apps.transcribe.models import TranscribeTask

from . import services
from .models import Library, Source, SourceEvent
from .schemas import SourceKind, SourceState, TaskRef

TaskKind = Literal["transcribe", "ocr"]
# (model, the ``task_refs`` kind, the kind of source it becomes)
_JOBS: tuple[tuple[Any, TaskKind, SourceKind], ...] = (
    (TranscribeTask, "transcribe", "recording"),
    (OcrTask, "ocr", "document"),
)
_PROJECTION = {
    "uid": 1,
    "user_id": 1,
    "tenant_id": 1,
    "file_url": 1,
    "audio_duration_seconds": 1,
    "result": 1,
    "task_status": 1,
    "created_at": 1,
    "is_deleted": 1,
    "meta_data": 1,
}
_FINISHED = {"completed", "done"}
_TITLE_KEYS = ("title", "file_name", "name")
_MEDIA_REF_MAX = 500
_TITLE_MAX = 200
_ROLLBACK_CHUNK = 500
_SHORT_ID = 7


@dataclass
class BackfillReport:
    """
    What a backfill did, or would do.

    In a dry run ``sources_to_create`` and ``libraries_to_create`` are what
    *would* be made; after a run they are what *was* made.
    """

    dry_run: bool
    tasks_seen: int = 0
    sources_to_create: int = 0
    already_present: int = 0
    libraries_to_create: int = 0
    skipped_no_user: int = 0
    skipped_deleted: int = 0
    skipped_invalid: int = 0
    by_kind: Counter[str] = field(default_factory=Counter)
    by_state: Counter[str] = field(default_factory=Counter)
    per_user: Counter[str] = field(default_factory=Counter)


def _state(doc: dict[str, Any]) -> SourceState:
    status = str(doc.get("task_status") or "")
    if status == "error":
        return "failed"
    if status in _FINISHED and doc.get("result"):
        return "text_ready"
    return "text_pending"


def _title(doc: dict[str, Any]) -> str:
    meta = doc.get("meta_data")
    if isinstance(meta, dict):
        for key in _TITLE_KEYS:
            value = meta.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()[:_TITLE_MAX]
    return ""


def _media_ref(doc: dict[str, Any]) -> str | None:
    """Keep the address of the file; an inline ``data:`` URL is content, so no."""
    url = doc.get("file_url")
    if not isinstance(url, str) or not url or url.startswith("data:"):
        return None
    return url if len(url) <= _MEDIA_REF_MAX else None


def _duration_ms(doc: dict[str, Any]) -> int | None:
    seconds = doc.get("audio_duration_seconds")
    if isinstance(seconds, (int, float)) and seconds >= 0:
        return round(seconds * 1000)
    return None


def _created_at(doc: dict[str, Any]) -> datetime:
    moment = doc.get("created_at")
    if not isinstance(moment, datetime):
        return datetime.now(UTC)
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


async def _library_uid(
    key: tuple[str, str],
    cache: dict[tuple[str, str], str | None],
    report: BackfillReport,
    *,
    write: bool,
) -> str | None:
    """Return the user's main library id; made only when writing, else ``None``."""
    if key in cache:
        return cache[key]
    tenant_id, user_id = key
    found = await Library.find_one({
        "tenant_id": tenant_id,
        "user_id": user_id,
        "is_default": True,
    })
    if found is not None:
        cache[key] = found.uid
    else:
        report.libraries_to_create += 1
        made = (
            await services.ensure_default_library(tenant_id, user_id) if write else None
        )
        cache[key] = made.uid if made else None
    return cache[key]


async def _has_source(tenant_id: str, user_id: str, kind: TaskKind, uid: str) -> bool:
    found = await Source.find_one({
        "tenant_id": tenant_id,
        "user_id": user_id,
        "task_refs": {"$elemMatch": {"kind": kind, "uid": uid}},
    })
    return found is not None


async def _make(
    doc: dict[str, Any], kind: TaskKind, source_kind: SourceKind, library_id: str
) -> None:
    created = _created_at(doc)
    source = Source(
        tenant_id=doc["tenant_id"],
        user_id=doc["user_id"],
        library_id=library_id,
        kind=source_kind,
        origin="backfill",
        client_ref=None,
        title=_title(doc),
        state=_state(doc),
        duration_ms=_duration_ms(doc),
        media_ref=_media_ref(doc),
        task_refs=[TaskRef(kind=kind, uid=doc["uid"])],
        created_at=created,
    )
    await source.insert()
    await SourceEvent(
        tenant_id=source.tenant_id,
        user_id=source.user_id,
        source_id=source.uid,
        type="created",
        channel="backfill",
        reason="backfill",
        at=created,
    ).insert()


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value)


def _usable(doc: dict[str, Any], report: BackfillReport) -> bool:
    """Say whether a job can become a source; count the reason when it cannot."""
    if doc.get("is_deleted"):
        report.skipped_deleted += 1
    elif not all(_text(doc.get(key)) for key in ("tenant_id", "user_id")):
        report.skipped_no_user += 1
    elif not _text(doc.get("uid")):
        report.skipped_invalid += 1
    else:
        return True
    return False


async def _scan(
    *,
    write: bool,
    tenant_id: str | None,
    user_id: str | None,
    limit: int | None,
) -> BackfillReport:
    report = BackfillReport(dry_run=not write)
    libraries: dict[tuple[str, str], str | None] = {}
    query: dict[str, Any] = {}
    if tenant_id:
        query["tenant_id"] = tenant_id
    if user_id:
        query["user_id"] = user_id
    for model, kind, source_kind in _JOBS:
        cursor = (
            model
            .get_pymongo_collection()
            .find(query, _PROJECTION)
            .sort("created_at", 1)
        )
        async for doc in cursor:
            if limit is not None and report.sources_to_create >= limit:
                return report
            report.tasks_seen += 1
            if not _usable(doc, report):
                continue
            owner = (doc["tenant_id"], doc["user_id"])
            if await _has_source(owner[0], owner[1], kind, doc["uid"]):
                report.already_present += 1
                continue
            library_id = await _library_uid(owner, libraries, report, write=write)
            report.sources_to_create += 1
            report.by_kind[source_kind] += 1
            report.by_state[_state(doc)] += 1
            report.per_user[owner[1]] += 1
            if write and library_id is not None:
                await _make(doc, kind, source_kind, library_id)
    return report


async def plan(
    *,
    tenant_id: str | None = None,
    user_id: str | None = None,
    limit: int | None = None,
) -> BackfillReport:
    """Say what a run would do. Writes nothing, makes no library."""
    return await _scan(write=False, tenant_id=tenant_id, user_id=user_id, limit=limit)


async def run(
    *,
    tenant_id: str | None = None,
    user_id: str | None = None,
    limit: int | None = None,
) -> BackfillReport:
    """Make the missing sources (at most ``limit``). Safe to repeat."""
    return await _scan(write=True, tenant_id=tenant_id, user_id=user_id, limit=limit)


async def rollback() -> int:
    """Remove every source this module made, and their events; return how many."""
    removed = 0
    while True:
        rows = (
            await Source.find({"origin": "backfill"}).limit(_ROLLBACK_CHUNK).to_list()
        )
        if not rows:
            return removed
        uids = [row.uid for row in rows]
        await SourceEvent.find({"source_id": {"$in": uids}}).delete()
        await Source.find({"uid": {"$in": uids}}).delete()
        removed += len(uids)


def _counts(counter: Counter[str]) -> str:
    return (
        ", ".join(f"{name} {count}" for name, count in sorted(counter.items()))
        or "none"
    )


def render(report: BackfillReport) -> str:
    """Plain-text report. User ids are cut to their last 7 characters."""
    verb = "would be" if report.dry_run else "were"
    head = "DRY RUN: nothing was written" if report.dry_run else "RUN: written"
    lines = [
        head,
        f"tasks seen:           {report.tasks_seen}",
        f"sources {verb} made:  {report.sources_to_create}",
        f"libraries {verb} made: {report.libraries_to_create}",
        f"already present:      {report.already_present}",
        (
            f"skipped:              deleted {report.skipped_deleted}, "
            f"no user {report.skipped_no_user}, invalid {report.skipped_invalid}"
        ),
        f"by kind:              {_counts(report.by_kind)}",
        f"by state:             {_counts(report.by_state)}",
        f"users:                {len(report.per_user)}",
    ]
    for user, count in report.per_user.most_common():
        lines.append(f"  {user[-_SHORT_ID:]:>{_SHORT_ID}}  {count}")
    return "\n".join(lines)


async def _cli(args: argparse.Namespace) -> None:
    from fastapi_mongo_base.db.mongo import init_mongo_db

    from server.config import Settings

    await init_mongo_db(
        Settings(),  # ty: ignore[invalid-argument-type]
        document_models=[TranscribeTask, OcrTask, Library, Source, SourceEvent],
    )
    action = run if args.run else plan
    report = await action(user_id=args.user, limit=args.limit)
    print(render(report))  # ruff: ignore[print] - the report is this tool's output


def main(argv: list[str] | None = None) -> None:
    """Command line entry; dry run unless ``--run`` is given."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="report only (default)")
    mode.add_argument("--run", action="store_true", help="really make the sources")
    parser.add_argument("--user", help="only this user id")
    parser.add_argument("--limit", type=int, help="make at most this many sources")
    asyncio.run(_cli(parser.parse_args(argv)))


if __name__ == "__main__":  # pragma: no cover
    main()
