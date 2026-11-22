"""MongoDB store for the user's library (libraries, sources, events)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import ClassVar

from fastapi_mongo_base.models import TenantUserEntity
from pydantic import Field
from pymongo import ASCENDING, IndexModel

from .schemas import (
    EventType,
    ForwardFrom,
    Origin,
    SourceKind,
    SourceState,
    TaskRef,
)


class Library(TenantUserEntity):
    """A group of a user's sources. Every user has a default one."""

    name: str
    is_default: bool = False
    archived_at: datetime | None = None

    class Settings:
        """Lookup by owner."""

        name = "library_libraries"
        indexes: ClassVar[list[IndexModel]] = [
            *TenantUserEntity.Settings.indexes,
            IndexModel([("tenant_id", ASCENDING), ("user_id", ASCENDING)]),
        ]


class Source(TenantUserEntity):
    """
    One piece of content: a recording, file, document, link or text.

    Holds addresses only. The audio and the text stay in media and in the
    transcription and OCR jobs (``task_refs``). ``is_deleted`` is a soft
    delete: the row stays so other devices hear about it in the changes feed.
    """

    library_id: str
    kind: SourceKind
    origin: Origin
    client_ref: str | None = None
    title: str = ""
    state: SourceState = "synced"
    duration_ms: int | None = None
    language: str | None = None
    media_ref: str | None = None
    url: str | None = None
    forward_from: ForwardFrom | None = None
    task_refs: list[TaskRef] = Field(default_factory=list)
    trace_id: str | None = None
    # Backfill markers: the run that made this row, and the run that last
    # changed it. Rollback of a run removes only rows that run made.
    backfill_run: str | None = None
    backfill_upgrade_run: str | None = None
    deleted_at: datetime | None = None

    class Settings:
        """One source per (user, client_ref); the changes feed by update time."""

        name = "library_sources"
        indexes: ClassVar[list[IndexModel]] = [
            *TenantUserEntity.Settings.indexes,
            IndexModel(
                [
                    ("tenant_id", ASCENDING),
                    ("user_id", ASCENDING),
                    ("client_ref", ASCENDING),
                ],
                unique=True,
                partialFilterExpression={"client_ref": {"$type": "string"}},
                name="source_client_ref",
            ),
            IndexModel(
                [
                    ("tenant_id", ASCENDING),
                    ("user_id", ASCENDING),
                    ("updated_at", ASCENDING),
                    ("uid", ASCENDING),
                ],
                name="source_changes",
            ),
            IndexModel([("task_refs.uid", ASCENDING)], name="source_task_uid"),
        ]


class SourceEvent(TenantUserEntity):
    """What happened to a source, when and where. Append-only, no content."""

    source_id: str
    type: EventType
    channel: str = "app"
    result: str = "ok"
    reason: str | None = None
    at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    trace_id: str | None = None

    class Settings:
        """Read a source's story in time order."""

        name = "library_source_events"
        indexes: ClassVar[list[IndexModel]] = [
            *TenantUserEntity.Settings.indexes,
            IndexModel([("source_id", ASCENDING), ("at", ASCENDING)]),
        ]
