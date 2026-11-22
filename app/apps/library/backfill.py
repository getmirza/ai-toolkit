"""
Backfill: one library source for each existing transcription and OCR job.

Dry run by default. ``plan`` reads and writes nothing (it does not even make a
user's main library); ``run`` makes the missing sources. Safe to repeat: a job
that already has a source (``task_refs`` holds its kind and uid) is skipped.
``rollback`` removes exactly what one run made (rows stamped with its run id).
A row that a run only *upgraded* is never removed: rollback counts and reports
it and leaves it as it is.

Jobs are only read, straight from their collections with a short projection, so
a legacy row that no longer fits the model cannot stop the run, and no job is
ever changed or deleted. Only an *address* of the audio or file is kept
(``media_ref``), never a ``data:`` URL, which is content.

Run inside the app container, same settings as the service::

    python -m apps.library.backfill --dry-run             # report only (default)
    python -m apps.library.backfill --run                 # the owner approves this
    python -m apps.library.backfill --run --user ID --limit 20
    python -m apps.library.backfill --rollback RUN_ID [--user ID]        # report only
    python -m apps.library.backfill --rollback RUN_ID [--user ID] --run  # remove
"""

from __future__ import annotations

import argparse
import asyncio
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from apps.ocr.models import OcrTask
from apps.transcribe.models import TranscribeTask
from apps.webpage.models import WebpageTask
from apps.youtube.models import YoutubeTranscriptTask

from . import services
from .backfill_links import (
    BackfillLink,
    LinkInput,
    LinkKey,
    load_links,
    parse_links,
    task_link,
)
from .models import Library, Source, SourceEvent
from .schemas import ForwardFrom, SourceKind, SourceState, TaskRef

TaskKind = Literal["transcribe", "ocr", "youtube", "webpage"]
# (model, the ``task_refs`` kind, the kind of source it becomes)
_JOBS: tuple[tuple[Any, TaskKind, SourceKind], ...] = (
    (TranscribeTask, "transcribe", "recording"),
    (OcrTask, "ocr", "document"),
    (YoutubeTranscriptTask, "youtube", "link"),
    (WebpageTask, "webpage", "link"),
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
    "provider_meta": 1,
    "video_id": 1,
    "url": 1,
}
_FINISHED = {"completed", "done"}
_TITLE_KEYS = ("title", "file_name", "name")
_MEDIA_REF_MAX = 500
_TITLE_MAX = 200
_ROLLBACK_CHUNK = 500
_SHORT_ID = 7
_SHORT_BOT_VOICE_SECONDS = 120


@dataclass
class BackfillReport:
    """
    What a backfill did, or would do.

    In a dry run ``sources_to_create`` and ``libraries_to_create`` are what
    *would* be made; after a run they are what *was* made.
    """

    dry_run: bool
    run_id: str | None = None
    tasks_seen: int = 0
    sources_to_create: int = 0
    sources_to_update: int = 0
    already_present: int = 0
    libraries_to_create: int = 0
    skipped_no_user: int = 0
    skipped_deleted: int = 0
    skipped_invalid: int = 0
    skipped_process_only: int = 0
    skipped_conflict: int = 0
    links_seen: int = 0
    links_matched: int = 0
    links_unmatched: int = 0
    by_kind: Counter[str] = field(default_factory=Counter)
    by_action: Counter[str] = field(default_factory=Counter)
    by_state: Counter[str] = field(default_factory=Counter)
    per_user: Counter[str] = field(default_factory=Counter)


@dataclass
class RollbackReport:
    """What a rollback removed (or would), and the upgraded rows it left."""

    dry_run: bool
    run_id: str
    removed: int = 0
    upgraded_left: int = 0


@dataclass(frozen=True, slots=True)
class DesiredSource:
    """Fields that differ between media and link backfill sources."""

    kind: SourceKind
    url: str | None = None
    client_ref: str | None = None
    forward_from: ForwardFrom | None = None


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
    provider_meta = doc.get("provider_meta")
    if isinstance(provider_meta, dict):
        value = provider_meta.get("title")
        if isinstance(value, str) and value.strip():
            return value.strip()[:_TITLE_MAX]
    return ""


def _valid_url(value: object) -> str | None:
    if not isinstance(value, str) or not value or len(value) > 2_000:
        return None
    try:
        parsed = urlsplit(value)
    except ValueError:
        return None
    return value if parsed.scheme in {"http", "https"} and parsed.netloc else None


def _native_url(kind: TaskKind, doc: dict[str, Any]) -> str | None:
    meta = doc.get("meta_data")
    if isinstance(meta, dict) and (source_url := _valid_url(meta.get("source_url"))):
        return source_url
    if kind == "youtube":
        video_id = doc.get("video_id")
        if isinstance(video_id, str) and video_id:
            return _valid_url(video_id) or f"https://www.youtube.com/watch?v={video_id}"
    if kind == "webpage":
        return _valid_url(doc.get("url"))
    return None


def _desired(
    doc: dict[str, Any],
    kind: TaskKind,
    source_kind: SourceKind,
    link: BackfillLink | None,
) -> DesiredSource:
    url = link.url if link is not None else _native_url(kind, doc)
    return DesiredSource(
        kind="link" if url else source_kind,
        url=url,
        client_ref=link.client_ref if link is not None else None,
        forward_from=link.forward_from if link is not None else None,
    )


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


async def _source_for_task(
    tenant_id: str, user_id: str, kind: TaskKind, uid: str
) -> Source | None:
    return await Source.find_one({
        "tenant_id": tenant_id,
        "user_id": user_id,
        "task_refs": {"$elemMatch": {"kind": kind, "uid": uid}},
    })


async def _source_for_ref(
    tenant_id: str, user_id: str, client_ref: str
) -> Source | None:
    return await Source.find_one({
        "tenant_id": tenant_id,
        "user_id": user_id,
        "client_ref": client_ref,
    })


async def _make(
    doc: dict[str, Any],
    kind: TaskKind,
    desired: DesiredSource,
    library_id: str,
    run_id: str,
) -> None:
    created = _created_at(doc)
    source = Source(
        tenant_id=doc["tenant_id"],
        user_id=doc["user_id"],
        library_id=library_id,
        kind=desired.kind,
        origin="backfill",
        client_ref=desired.client_ref,
        title=_title(doc),
        state=_state(doc),
        duration_ms=_duration_ms(doc),
        media_ref=_media_ref(doc),
        url=desired.url,
        forward_from=desired.forward_from,
        task_refs=[TaskRef(kind=kind, uid=doc["uid"])],
        backfill_run=run_id,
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


def _is_short_bot_voice(doc: dict[str, Any]) -> bool:
    """Skip legacy short personal bot voices that predate ``mode=process_only``."""
    meta = doc.get("meta_data")
    if not isinstance(meta, dict) or meta.get("source") != "mirza-bot":
        return False
    if meta.get("content_type") not in {"voice", "audio"}:
        return False
    if meta.get("forward_from") or meta.get("forwarded"):
        return False
    duration = doc.get("audio_duration_seconds")
    if duration is None or isinstance(duration, bool):
        duration = meta.get("audio_duration_seconds")
    return (
        isinstance(duration, int | float)
        and not isinstance(duration, bool)
        and 0 <= duration < _SHORT_BOT_VOICE_SECONDS
    )


def _usable(doc: dict[str, Any], report: BackfillReport) -> bool:
    """Say whether a job can become a source; count the reason when it cannot."""
    if doc.get("is_deleted"):
        report.skipped_deleted += 1
    elif not all(_text(doc.get(key)) for key in ("tenant_id", "user_id")):
        report.skipped_no_user += 1
    elif not _text(doc.get("uid")):
        report.skipped_invalid += 1
    elif (
        isinstance(doc.get("meta_data"), dict)
        and (
            doc["meta_data"].get("mode") == "process_only"
            or doc["meta_data"].get("realtime") is True
        )
    ) or _is_short_bot_voice(doc):
        report.skipped_process_only += 1
    else:
        return True
    return False


def _has_task_ref(source: Source, kind: TaskKind, uid: str) -> bool:
    return any(ref.kind == kind and ref.uid == uid for ref in source.task_refs)


def _needs_upgrade(
    source: Source, desired: DesiredSource, kind: TaskKind, uid: str
) -> bool:
    return any((
        source.kind != desired.kind,
        desired.url is not None and source.url != desired.url,
        desired.client_ref is not None and source.client_ref != desired.client_ref,
        desired.forward_from is not None
        and source.forward_from != desired.forward_from,
        not _has_task_ref(source, kind, uid),
    ))


async def _upgrade(
    source: Source, desired: DesiredSource, kind: TaskKind, uid: str, run_id: str
) -> None:
    source.backfill_upgrade_run = run_id
    source.kind = desired.kind
    if desired.url is not None:
        source.url = desired.url
    if desired.client_ref is not None:
        source.client_ref = desired.client_ref
    if desired.forward_from is not None:
        source.forward_from = desired.forward_from
    await source.save()
    await Source.get_pymongo_collection().update_one(
        {"uid": source.uid},
        {"$addToSet": {"task_refs": TaskRef(kind=kind, uid=uid).model_dump()}},
    )


def _finish_link_counts(
    report: BackfillReport,
    links: Mapping[LinkKey, Sequence[BackfillLink]],
    matched: set[str],
) -> BackfillReport:
    report.links_seen = sum(len(bucket) for bucket in links.values())
    report.links_matched = len(matched)
    report.links_unmatched = report.links_seen - report.links_matched
    return report


def _count_update(
    report: BackfillReport, desired: DesiredSource, owner: tuple[str, str]
) -> None:
    report.sources_to_update += 1
    report.by_kind[desired.kind] += 1
    report.by_action["update_link"] += 1
    report.per_user[owner[1]] += 1


async def _ref_taken(
    owner: tuple[str, str],
    ref: str,
    existing: Source,
    planned: tuple[str, str, str],
    planned_refs: set[tuple[str, str, str]],
) -> bool:
    """Say whether a source other than ``existing`` holds ``ref`` (or will, in a dry run)."""
    holder = await _source_for_ref(owner[0], owner[1], ref)
    if holder is not None:
        return holder.uid != existing.uid
    return planned in planned_refs


async def _apply(
    doc: dict[str, Any],
    kind: TaskKind,
    source_kind: SourceKind,
    link: BackfillLink | None,
    report: BackfillReport,
    libraries: dict[tuple[str, str], str | None],
    planned_refs: set[tuple[str, str, str]],
    run_id: str,
    *,
    write: bool,
) -> None:
    """Make, update or leave the source of one usable job; count what happened."""
    owner = (doc["tenant_id"], doc["user_id"])
    desired = _desired(doc, kind, source_kind, link)
    ref = desired.client_ref
    planned = (owner[0], owner[1], ref or "")
    existing = await _source_for_task(owner[0], owner[1], kind, doc["uid"])
    if existing is None and ref is not None:
        existing = await _source_for_ref(owner[0], owner[1], ref)
    if existing is None and ref is not None and planned in planned_refs:
        # Dry run only: an earlier job of this run made the source of this ref.
        _count_update(report, desired, owner)
        return
    if existing is not None:
        if existing.origin != "backfill":
            report.already_present += 1
            if not _has_task_ref(existing, kind, doc["uid"]):
                report.skipped_conflict += 1
        elif not _needs_upgrade(existing, desired, kind, doc["uid"]):
            report.already_present += 1
        elif (
            ref is not None
            and existing.client_ref != ref
            and await _ref_taken(owner, ref, existing, planned, planned_refs)
        ):
            # Another source holds this ref (one message, two jobs): leave it.
            report.skipped_conflict += 1
        else:
            _count_update(report, desired, owner)
            if write:
                await _upgrade(existing, desired, kind, doc["uid"], run_id)
        return
    library_id = await _library_uid(owner, libraries, report, write=write)
    report.sources_to_create += 1
    report.by_kind[desired.kind] += 1
    report.by_action["create"] += 1
    report.by_state[_state(doc)] += 1
    report.per_user[owner[1]] += 1
    if write and library_id is not None:
        await _make(doc, kind, desired, library_id, run_id)
    elif not write and ref is not None:
        planned_refs.add(planned)


async def _scan(
    *,
    write: bool,
    tenant_id: str | None,
    user_id: str | None,
    limit: int | None,
    links: Sequence[LinkInput] | None,
) -> BackfillReport:
    run_id = uuid.uuid4().hex[:12]
    report = BackfillReport(dry_run=not write, run_id=run_id if write else None)
    planned_refs: set[tuple[str, str, str]] = set()
    libraries: dict[tuple[str, str], str | None] = {}
    indexed_links = parse_links(links)
    matched_links: set[str] = set()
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
            actions = report.sources_to_create + report.sources_to_update
            if limit is not None and actions >= limit:
                return _finish_link_counts(report, indexed_links, matched_links)
            report.tasks_seen += 1
            if not _usable(doc, report):
                continue
            link = (
                task_link(doc.get("meta_data"), indexed_links, doc.get("file_url"))
                if kind == "transcribe"
                else None
            )
            if link is not None:
                matched_links.add(link.client_ref)
            await _apply(
                doc,
                kind,
                source_kind,
                link,
                report,
                libraries,
                planned_refs,
                run_id,
                write=write,
            )
    return _finish_link_counts(report, indexed_links, matched_links)


async def plan(
    *,
    tenant_id: str | None = None,
    user_id: str | None = None,
    limit: int | None = None,
    links: Sequence[LinkInput] | None = None,
) -> BackfillReport:
    """Say what a run would do. Writes nothing, makes no library."""
    return await _scan(
        write=False,
        tenant_id=tenant_id,
        user_id=user_id,
        limit=limit,
        links=links,
    )


async def run(
    *,
    tenant_id: str | None = None,
    user_id: str | None = None,
    limit: int | None = None,
    links: Sequence[LinkInput] | None = None,
) -> BackfillReport:
    """Make the missing sources (at most ``limit``). Safe to repeat."""
    return await _scan(
        write=True,
        tenant_id=tenant_id,
        user_id=user_id,
        limit=limit,
        links=links,
    )


async def rollback(
    run_id: str, *, user_id: str | None = None, dry_run: bool = True
) -> RollbackReport:
    """
    Remove the sources one run made, and their events (report only by default).

    Rows the run only upgraded are left as they are and counted in
    ``upgraded_left``: their old values were not kept.
    """
    report = RollbackReport(dry_run=dry_run, run_id=run_id)
    owner = {"user_id": user_id} if user_id else {}
    made = {"backfill_run": run_id, "origin": "backfill", **owner}
    report.upgraded_left = await Source.find({
        "backfill_upgrade_run": run_id,
        "backfill_run": {"$ne": run_id},
        **owner,
    }).count()
    if dry_run:
        report.removed = await Source.find(made).count()
        return report
    while True:
        rows = await Source.find(made).limit(_ROLLBACK_CHUNK).to_list()
        if not rows:
            return report
        uids = [row.uid for row in rows]
        await SourceEvent.find({"source_id": {"$in": uids}}).delete()
        await Source.find({"uid": {"$in": uids}}).delete()
        report.removed += len(uids)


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
        *([f"run id:               {report.run_id}"] if report.run_id else []),
        f"tasks seen:           {report.tasks_seen}",
        f"sources {verb} made:  {report.sources_to_create}",
        f"sources {verb} updated: {report.sources_to_update}",
        f"libraries {verb} made: {report.libraries_to_create}",
        f"already present:      {report.already_present}",
        (
            f"skipped:              deleted {report.skipped_deleted}, "
            f"no user {report.skipped_no_user}, invalid {report.skipped_invalid}, "
            f"process-only {report.skipped_process_only}, "
            f"conflicts {report.skipped_conflict}"
        ),
        f"by kind:              {_counts(report.by_kind)}",
        f"by action:            {_counts(report.by_action)}",
        f"by state:             {_counts(report.by_state)}",
        (
            f"links:                seen {report.links_seen}, "
            f"matched {report.links_matched}, unmatched {report.links_unmatched}"
        ),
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
        document_models=[
            TranscribeTask,
            OcrTask,
            YoutubeTranscriptTask,
            WebpageTask,
            Library,
            Source,
            SourceEvent,
        ],
    )
    rollback_id = getattr(args, "rollback", None)
    if rollback_id:
        undone = await rollback(
            rollback_id, user_id=args.user, dry_run=not args.run
        )
        verb = "would be removed" if undone.dry_run else "removed"
        print(  # ruff: ignore[print] - the report is this tool's output
            f"{'DRY RUN' if undone.dry_run else 'ROLLBACK'} {undone.run_id}: "
            f"{undone.removed} sources {verb}; "
            f"{undone.upgraded_left} upgraded rows left unchanged"
        )
        return
    action = run if args.run else plan
    links_path = getattr(args, "links", None)
    links = load_links(links_path) if links_path is not None else None
    report = await action(user_id=args.user, limit=args.limit, links=links)
    print(render(report))  # ruff: ignore[print] - the report is this tool's output


def main(argv: list[str] | None = None) -> None:
    """Command line entry; dry run unless ``--run`` is given."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="report only (default)")
    mode.add_argument("--run", action="store_true", help="really make the sources")
    parser.add_argument("--user", help="only this user id")
    parser.add_argument("--limit", type=int, help="make at most this many sources")
    parser.add_argument(
        "--rollback",
        metavar="RUN_ID",
        help="remove what this run made (report only unless --run is given)",
    )
    parser.add_argument("--links", type=Path, help="mirza-bot inbound-link JSON export")
    asyncio.run(_cli(parser.parse_args(argv)))


if __name__ == "__main__":  # pragma: no cover
    main()
