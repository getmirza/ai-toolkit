"""The user's library: libraries, sources, the changes feed and events."""

from __future__ import annotations

import base64
import binascii
import logging
from datetime import UTC, datetime, timedelta

from fastapi_mongo_base.core.exceptions import BaseHTTPException
from pymongo.errors import DuplicateKeyError

from .models import (
    AskClaim,
    AskThread,
    AskThreadMessage,
    Library,
    Source,
    SourceEvent,
)
from .schemas import (
    CHANGES_DEFAULT_LIMIT,
    CHANGES_MAX_LIMIT,
    MAIN_LIBRARY_NAME,
    AskTurn,
    ChangesPage,
    EventCreate,
    EventType,
    EventView,
    LibraryView,
    MessagesPage,
    MessageUpsert,
    MessageView,
    Origin,
    SourceUpsert,
    SourceView,
    ThreadChangesPage,
    ThreadUpsert,
    ThreadView,
)

logger = logging.getLogger(__name__)


def _error(status: int, code: str, text: str) -> BaseHTTPException:
    return BaseHTTPException(
        status_code=status,
        error_code=code,
        detail=text,
        message={"en": text},
    )


def _utc(moment: datetime) -> datetime:
    """Mongo returns naive UTC datetimes; treat them as UTC."""
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


# ---- Libraries -------------------------------------------------------------


def library_view(library: Library) -> LibraryView:
    """Public shape of a library."""
    return LibraryView(
        id=library.uid,
        name=library.name,
        is_default=library.is_default,
        archived=library.archived_at is not None,
        created_at=library.created_at,
    )


async def ensure_default_library(tenant_id: str, user_id: str) -> Library:
    """Return the user's main library, making it on first use."""
    found = await Library.find_one({
        "tenant_id": tenant_id,
        "user_id": user_id,
        "is_default": True,
    })
    if found:
        return found
    library = Library(
        tenant_id=tenant_id,
        user_id=user_id,
        name=MAIN_LIBRARY_NAME,
        is_default=True,
    )
    await library.insert()
    # Two first requests at once may both insert; keep the oldest as the main one.
    mains = (
        await Library
        .find({"tenant_id": tenant_id, "user_id": user_id, "is_default": True})
        .sort("created_at", "uid")
        .to_list()
    )
    for extra in mains[1:]:
        extra.is_default = False
        await extra.save()
    return mains[0]


async def list_libraries(
    tenant_id: str, user_id: str, *, include_archived: bool = False
) -> list[Library]:
    """List the user's libraries, main one first."""
    await ensure_default_library(tenant_id, user_id)
    query: dict = {"tenant_id": tenant_id, "user_id": user_id, "is_deleted": False}
    if not include_archived:
        query["archived_at"] = None
    rows = await Library.find(query).sort("created_at", "uid").to_list()
    return sorted(rows, key=lambda row: not row.is_default)


async def create_library(tenant_id: str, user_id: str, name: str) -> Library:
    """Make another library."""
    await ensure_default_library(tenant_id, user_id)
    library = Library(tenant_id=tenant_id, user_id=user_id, name=name)
    await library.insert()
    return library


async def get_library(tenant_id: str, user_id: str, uid: str) -> Library:
    """One of the user's libraries, or 404."""
    library = await Library.find_one({
        "tenant_id": tenant_id,
        "user_id": user_id,
        "uid": uid,
        "is_deleted": False,
    })
    if library is None:
        raise _error(404, "library_not_found", "Library not found")
    return library


async def patch_library(
    tenant_id: str,
    user_id: str,
    uid: str,
    *,
    name: str | None,
    archived: bool | None,
) -> Library:
    """Rename or (un)archive a library; the main one stays active."""
    library = await get_library(tenant_id, user_id, uid)
    if name is not None:
        library.name = name
    if archived is not None:
        if archived and library.is_default:
            raise _error(409, "default_library", "The main library cannot be archived")
        library.archived_at = datetime.now(UTC) if archived else None
    await library.save()
    return library


# ---- Sources ---------------------------------------------------------------


def source_view(source: Source) -> SourceView:
    """Public shape of a source: addresses, never content."""
    return SourceView(
        id=source.uid,
        client_ref=source.client_ref,
        library_id=source.library_id,
        kind=source.kind,
        origin=source.origin,
        title=source.title,
        state=source.state,
        duration_ms=source.duration_ms,
        language=source.language,
        media_ref=source.media_ref,
        task_refs=source.task_refs,
        url=source.url,
        forward_from=source.forward_from,
        created_at=source.created_at,
        updated_at=source.updated_at,
        deleted=source.is_deleted,
    )


async def _target_library(
    tenant_id: str, user_id: str, library_id: str | None
) -> Library:
    if library_id is None:
        return await ensure_default_library(tenant_id, user_id)
    library = await get_library(tenant_id, user_id, library_id)
    if library.archived_at is not None:
        raise _error(409, "library_archived", "The library is archived")
    return library


async def record_event(
    source: Source,
    kind: EventType,
    *,
    trace_id: str | None,
    reason: str | None = None,
) -> None:
    """Append one event to a source's story (no content)."""
    event = SourceEvent(
        tenant_id=source.tenant_id,
        user_id=source.user_id,
        source_id=source.uid,
        type=kind,
        channel="app" if source.origin == "app" else source.origin,
        reason=reason,
        trace_id=trace_id,
    )
    await event.insert()


async def _create_source(
    tenant_id: str,
    user_id: str,
    client_ref: str,
    data: SourceUpsert,
    trace_id: str | None,
    origin: Origin | None,
) -> tuple[Source, bool]:
    library = await _target_library(tenant_id, user_id, data.library_id)
    source = Source(
        tenant_id=tenant_id,
        user_id=user_id,
        library_id=library.uid,
        kind=data.kind or "recording",
        origin=origin or data.origin or "app",
        client_ref=client_ref,
        title=data.title or "",
        state=data.state or "local_only",
        duration_ms=data.duration_ms,
        language=data.language,
        media_ref=data.media_ref,
        url=data.url,
        forward_from=data.forward_from,
        task_refs=data.task_refs or [],
        trace_id=trace_id,
    )
    if data.created_at is not None:
        source.created_at = _utc(data.created_at)
    try:
        await source.insert()
    except DuplicateKeyError:
        # The other of two simultaneous first requests won: change its row.
        return await upsert_by_ref(
            tenant_id,
            user_id,
            client_ref,
            data,
            trace_id=trace_id,
            origin=origin,
        )
    await record_event(source, "created", trace_id=trace_id)
    return source, True


_PLAIN_FIELDS = (
    "kind",
    "title",
    "state",
    "duration_ms",
    "language",
    "media_ref",
    "url",
    "forward_from",
)


async def _update_source(
    existing: Source, data: SourceUpsert, trace_id: str | None
) -> Source:
    moved = False
    if data.library_id is not None and data.library_id != existing.library_id:
        library = await _target_library(
            existing.tenant_id, existing.user_id, data.library_id
        )
        existing.library_id = library.uid
        moved = True
    changed = moved
    for field in _PLAIN_FIELDS:
        value = getattr(data, field)
        if value is not None and value != getattr(existing, field):
            setattr(existing, field, value)
            changed = True
    if data.task_refs is not None and data.task_refs != existing.task_refs:
        existing.task_refs = data.task_refs
        changed = True
    brought_back = existing.is_deleted
    if brought_back:
        # The app still has it: bring it back (the user kept it on the phone).
        existing.is_deleted = False
        existing.deleted_at = None
        changed = True
    if changed:
        await existing.save()
    if brought_back:
        await record_event(existing, "recovered", trace_id=trace_id)
    if moved:
        await record_event(existing, "moved", trace_id=trace_id)
    return existing


async def upsert_by_ref(
    tenant_id: str,
    user_id: str,
    client_ref: str,
    data: SourceUpsert,
    *,
    trace_id: str | None = None,
    origin: Origin | None = None,
) -> tuple[Source, bool]:
    """
    Make the source for ``client_ref``, or change it. Safe to repeat.

    Returns the source and whether it was just made.
    """
    existing = await Source.find_one({
        "tenant_id": tenant_id,
        "user_id": user_id,
        "client_ref": client_ref,
    })
    if existing is None:
        return await _create_source(
            tenant_id, user_id, client_ref, data, trace_id, origin
        )
    return await _update_source(existing, data, trace_id), False


async def get_source(tenant_id: str, user_id: str, uid: str) -> Source:
    """One of the user's sources, or 404."""
    source = await Source.find_one({
        "tenant_id": tenant_id,
        "user_id": user_id,
        "uid": uid,
    })
    if source is None:
        raise _error(404, "source_not_found", "Source not found")
    return source


async def rename_source(
    tenant_id: str, user_id: str, uid: str, title: str, *, trace_id: str | None = None
) -> Source:
    """Give a source another title; one taken out of the library is a 404."""
    source = await get_source(tenant_id, user_id, uid)
    if source.is_deleted:
        raise _error(404, "source_not_found", "Source not found")
    if source.title != title:
        source.title = title
        await source.save()
        await record_event(source, "edited", trace_id=trace_id)
    return source


async def delete_source(
    tenant_id: str, user_id: str, uid: str, *, trace_id: str | None = None
) -> None:
    """Take a source out of the library: a soft delete, no file is touched."""
    source = await get_source(tenant_id, user_id, uid)
    if source.is_deleted:
        return
    source.is_deleted = True
    source.deleted_at = datetime.now(UTC)
    await source.save()
    await record_event(source, "deleted", trace_id=trace_id)


# ---- Changes feed ----------------------------------------------------------


def encode_cursor(moment: datetime, uid: str) -> str:
    """Opaque cursor: update time in milliseconds, then the row's id."""
    millis = int(_utc(moment).timestamp() * 1000)
    return base64.urlsafe_b64encode(f"{millis}|{uid}".encode()).decode()


def decode_cursor(cursor: str) -> tuple[datetime, str]:
    """Read a cursor made by :func:`encode_cursor`, or 422."""
    try:
        millis, uid = base64.urlsafe_b64decode(cursor.encode()).decode().split("|", 1)
        return datetime.fromtimestamp(int(millis) / 1000, tz=UTC), uid
    except (binascii.Error, ValueError, UnicodeDecodeError) as exc:
        raise _error(422, "bad_cursor", "The cursor is not valid") from exc


async def changes(
    tenant_id: str,
    user_id: str,
    *,
    since: str | None = None,
    library_id: str | None = None,
    limit: int = CHANGES_DEFAULT_LIMIT,
) -> ChangesPage:
    """
    List sources changed after ``since``, oldest change first.

    Includes deleted sources (``deleted=true``) so every device hears about
    them. Repeat reads of the same page are harmless: apply by ``id``.
    """
    limit = max(1, min(limit, CHANGES_MAX_LIMIT))
    query: dict = {"tenant_id": tenant_id, "user_id": user_id}
    if library_id:
        query["library_id"] = library_id
    if since:
        moment, uid = decode_cursor(since)
        query["$or"] = [
            {"updated_at": {"$gt": moment}},
            {"updated_at": moment, "uid": {"$gt": uid}},
        ]
    rows = await Source.find(query).sort("updated_at", "uid").limit(limit + 1).to_list()
    has_more = len(rows) > limit
    rows = rows[:limit]
    # The cursor is milliseconds; a row changed in the same millisecond as the
    # last one is sent again next time (harmless), never skipped.
    next_cursor = encode_cursor(rows[-1].updated_at, rows[-1].uid) if rows else since
    return ChangesPage(
        items=[source_view(row) for row in rows],
        next_cursor=next_cursor,
        has_more=has_more,
    )


# ---- Ask threads -----------------------------------------------------------


def thread_view(thread: AskThread) -> ThreadView:
    """Public shape of one saved ask thread."""
    return ThreadView(
        client_ref=thread.client_ref,
        library_id=thread.library_id,
        title=thread.title,
        message_count=thread.message_count,
        last_message_at=thread.last_message_at,
        created_at=thread.created_at,
        updated_at=thread.updated_at,
        deleted=thread.deleted_at is not None,
    )


def message_view(message: AskThreadMessage) -> MessageView:
    """Public shape of one saved ask message."""
    return MessageView(
        client_ref=message.client_ref,
        thread_ref=message.thread_ref,
        role=message.role,
        text=message.text,
        found=message.found,
        failed=message.failed,
        citations=message.citations,
        skipped=message.skipped,
        skipped_count=message.skipped_count,
        at=message.at,
    )


async def find_thread(
    tenant_id: str, user_id: str, client_ref: str
) -> AskThread | None:
    """Find one of the user's threads, including a soft-deleted one."""
    return await AskThread.find_one({
        "tenant_id": tenant_id,
        "user_id": user_id,
        "client_ref": client_ref,
    })


async def get_thread(tenant_id: str, user_id: str, client_ref: str) -> AskThread:
    """Return a live thread, or 404 for missing and soft-deleted threads."""
    thread = await find_thread(tenant_id, user_id, client_ref)
    if thread is None or thread.deleted_at is not None:
        raise _error(404, "ask_thread_not_found", "Ask thread not found")
    return thread


async def _create_thread(
    tenant_id: str, user_id: str, client_ref: str, data: ThreadUpsert
) -> tuple[AskThread, bool]:
    thread = AskThread(
        tenant_id=tenant_id,
        user_id=user_id,
        client_ref=client_ref,
        library_id=data.library_id,
        title=data.title or "",
        deleted_at=datetime.now(UTC) if data.deleted else None,
    )
    if data.created_at is not None:
        thread.created_at = _utc(data.created_at)
    try:
        await thread.insert()
    except DuplicateKeyError:
        return await upsert_thread(tenant_id, user_id, client_ref, data)
    return thread, True


async def upsert_thread(
    tenant_id: str, user_id: str, client_ref: str, data: ThreadUpsert
) -> tuple[AskThread, bool]:
    """Make or update a saved ask thread. Safe to repeat and race-safe."""
    thread = await find_thread(tenant_id, user_id, client_ref)
    if thread is None:
        return await _create_thread(tenant_id, user_id, client_ref, data)
    # Only the fields that change, in one update: a message counted at the same
    # moment (another request) is not written over by this older copy.
    changes: dict = {}
    if "library_id" in data.model_fields_set and data.library_id != thread.library_id:
        changes["library_id"] = data.library_id
    if "title" in data.model_fields_set and (data.title or "") != thread.title:
        changes["title"] = data.title or ""
    if data.deleted is True and thread.deleted_at is None:
        changes["deleted_at"] = datetime.now(UTC)
    if changes:
        changes["updated_at"] = datetime.now(UTC)
        await AskThread.get_pymongo_collection().update_one(
            {"_id": thread.id}, {"$set": changes}
        )
        thread = await find_thread(tenant_id, user_id, client_ref) or thread
    return thread, False


async def thread_changes(
    tenant_id: str,
    user_id: str,
    *,
    since: str | None = None,
    library_id: str | None = None,
    limit: int = CHANGES_DEFAULT_LIMIT,
) -> ThreadChangesPage:
    """List saved thread changes after a cursor, oldest first."""
    limit = max(1, min(limit, CHANGES_MAX_LIMIT))
    query: dict = {"tenant_id": tenant_id, "user_id": user_id}
    if library_id:
        query["library_id"] = library_id
    if since:
        moment, uid = decode_cursor(since)
        query["$or"] = [
            {"updated_at": {"$gt": moment}},
            {"updated_at": moment, "uid": {"$gt": uid}},
        ]
    rows = (
        await AskThread.find(query).sort("updated_at", "uid").limit(limit + 1).to_list()
    )
    has_more = len(rows) > limit
    rows = rows[:limit]
    next_cursor = encode_cursor(rows[-1].updated_at, rows[-1].uid) if rows else since
    return ThreadChangesPage(
        items=[thread_view(row) for row in rows],
        next_cursor=next_cursor,
        has_more=has_more,
    )


async def find_thread_message(
    tenant_id: str, user_id: str, client_ref: str
) -> AskThreadMessage | None:
    """Find an idempotent message by the phone's stable id."""
    return await AskThreadMessage.find_one({
        "tenant_id": tenant_id,
        "user_id": user_id,
        "client_ref": client_ref,
    })


async def upsert_thread_message(
    tenant_id: str,
    user_id: str,
    thread_ref: str,
    client_ref: str,
    data: MessageUpsert,
    *,
    library_id: str | None = None,
) -> tuple[AskThreadMessage, bool]:
    """Create one immutable message and update its thread exactly once."""
    thread = await find_thread(tenant_id, user_id, thread_ref)
    if thread is None:
        thread, _ = await upsert_thread(
            tenant_id,
            user_id,
            thread_ref,
            ThreadUpsert(library_id=library_id),
        )
    if thread.deleted_at is not None:
        raise _error(404, "ask_thread_not_found", "Ask thread not found")
    existing = await find_thread_message(tenant_id, user_id, client_ref)
    if existing is not None:
        return existing, False
    message = AskThreadMessage(
        tenant_id=tenant_id,
        user_id=user_id,
        thread_ref=thread_ref,
        client_ref=client_ref,
        role=data.role,
        text=data.text,
        found=data.found,
        failed=data.failed,
        citations=data.citations,
        skipped=data.skipped,
        skipped_count=data.skipped_count,
        at=_utc(data.at),
    )
    try:
        await message.insert()
    except DuplicateKeyError:
        winner = await find_thread_message(tenant_id, user_id, client_ref)
        if winner is None:
            raise
        return winner, False
    # One atomic update, so a rename or delete from another phone at the same
    # moment is not written over by this thread's older copy.
    threads = AskThread.get_pymongo_collection()
    at = _utc(message.at)
    await threads.update_one(
        {
            "_id": thread.id,
            "$or": [{"last_message_at": None}, {"last_message_at": {"$lt": at}}],
        },
        {"$set": {"last_message_at": at}},
    )
    if message.role == "user":
        await threads.update_one(
            {"_id": thread.id, "title": ""},
            {"$set": {"title": " ".join(message.text.split())[:80]}},
        )
    # Last, so a sync that sees the new time also sees the time and title above.
    await threads.update_one(
        {"_id": thread.id},
        {"$inc": {"message_count": 1}, "$set": {"updated_at": datetime.now(UTC)}},
    )
    thread = await find_thread(tenant_id, user_id, thread_ref) or thread
    logger.info(
        "library_ask_message_saved thread=%s message=%s count=%s",
        thread_ref,
        client_ref,
        thread.message_count,
    )
    return message, True


async def thread_messages(
    tenant_id: str,
    user_id: str,
    thread_ref: str,
    *,
    before: str | None = None,
    limit: int = 30,
) -> MessagesPage:
    """Return the latest message page, with items inside it oldest first."""
    await get_thread(tenant_id, user_id, thread_ref)
    limit = max(1, min(limit, 100))
    query: dict = {
        "tenant_id": tenant_id,
        "user_id": user_id,
        "thread_ref": thread_ref,
    }
    if before:
        moment, uid = decode_cursor(before)
        query["$or"] = [
            {"at": {"$lt": moment}},
            {"at": moment, "uid": {"$lt": uid}},
        ]
    rows = (
        await AskThreadMessage
        .find(query)
        .sort("-at", "-uid")
        .limit(limit + 1)
        .to_list()
    )
    has_more = len(rows) > limit
    rows = rows[:limit]
    next_cursor = encode_cursor(rows[-1].at, rows[-1].uid) if rows else before
    rows.reverse()
    return MessagesPage(
        items=[message_view(row) for row in rows],
        next_cursor=next_cursor,
        has_more=has_more,
    )


async def thread_history(
    tenant_id: str, user_id: str, thread_ref: str, *, limit: int
) -> list[AskTurn]:
    """Return the most recent successful thread messages chronologically."""
    rows = (
        await AskThreadMessage
        .find({
            "tenant_id": tenant_id,
            "user_id": user_id,
            "thread_ref": thread_ref,
            "failed": False,
        })
        .sort("-at", "-uid")
        .limit(limit)
        .to_list()
    )
    rows.reverse()
    return [AskTurn(role=row.role, text=row.text) for row in rows]


# ---- Events ----------------------------------------------------------------


async def add_event(
    tenant_id: str,
    user_id: str,
    uid: str,
    data: EventCreate,
    *,
    trace_id: str | None = None,
) -> SourceEvent:
    """Append one event a client reports about a source."""
    source = await get_source(tenant_id, user_id, uid)
    event = SourceEvent(
        tenant_id=tenant_id,
        user_id=user_id,
        source_id=source.uid,
        type=data.type,
        channel=data.channel,
        result=data.result,
        reason=data.reason,
        trace_id=trace_id,
    )
    if data.at is not None:
        event.at = _utc(data.at)
    await event.insert()
    return event


async def list_events(
    tenant_id: str, user_id: str, uid: str, *, limit: int = 100
) -> list[EventView]:
    """Read a source's story, oldest first."""
    source = await get_source(tenant_id, user_id, uid)
    rows = (
        await SourceEvent
        .find({"tenant_id": tenant_id, "user_id": user_id, "source_id": source.uid})
        .sort("at", "uid")
        .limit(max(1, min(limit, 500)))
        .to_list()
    )
    return [
        EventView(
            id=row.uid,
            source_id=row.source_id,
            type=row.type,
            channel=row.channel,
            result=row.result,
            reason=row.reason,
            at=row.at,
            trace_id=row.trace_id,
        )
        for row in rows
    ]


ASK_CLAIM_SECONDS = 300


async def claim_answer(tenant_id: str, user_id: str, answer_ref: str) -> datetime:
    """
    Take the right to ask the model for ``answer_ref``, or 409.

    409 means another request is asking it now. A claim older than
    ``ASK_CLAIM_SECONDS`` is taken over: its request died without storing an
    answer.
    """
    # Milliseconds, as MongoDB keeps them, so the release matches it exactly.
    now = datetime.now(UTC)
    now = now.replace(microsecond=now.microsecond // 1000 * 1000)
    claim = AskClaim(
        tenant_id=tenant_id, user_id=user_id, answer_ref=answer_ref, claimed_at=now
    )
    try:
        await claim.insert()
    except DuplicateKeyError:
        pass
    else:
        return now
    stale = now - timedelta(seconds=ASK_CLAIM_SECONDS)
    taken = await AskClaim.get_pymongo_collection().update_one(
        {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "answer_ref": answer_ref,
            "claimed_at": {"$lt": stale},
        },
        {"$set": {"claimed_at": now}},
    )
    if taken.modified_count != 1:
        raise _error(409, "ask_in_progress", "This question is being answered")
    return now


async def release_answer(
    tenant_id: str, user_id: str, answer_ref: str, claimed_at: datetime
) -> None:
    """
    Let the next request ask: the answer is stored, or asking failed.

    Only the claim this request made (``claimed_at``) is removed: one taken
    over by a later request stays with it.
    """
    await AskClaim.get_pymongo_collection().delete_one({
        "tenant_id": tenant_id,
        "user_id": user_id,
        "answer_ref": answer_ref,
        "claimed_at": claimed_at,
    })
