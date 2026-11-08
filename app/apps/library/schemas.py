"""Shapes of the user's library: libraries, sources and their events."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

SourceKind = Literal["recording", "file", "document", "link", "text", "voice"]
Origin = Literal["app", "telegram", "bale", "web", "api", "backfill"]
SourceState = Literal[
    "local_only",  # only on the phone
    "uploading",
    "synced",
    "text_pending",
    "text_ready",
    "failed",
    "server_only",  # no longer on the phone
]
EventType = Literal[
    "created",
    "uploaded",
    "text_requested",
    "text_ready",
    "text_failed",
    "edited",
    "moved",
    "deleted",
    "recovered",
    "opened",
]
# The app's fixed id for a recording (library.db); the server keeps one source per id.
ClientRef = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9._:-]{8,80}$")]
Title = Annotated[str, StringConstraints(strip_whitespace=True, max_length=200)]
LibraryName = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)
]

MAIN_LIBRARY_NAME = "کتابخانهٔ اصلی"
CHANGES_DEFAULT_LIMIT = 100
CHANGES_MAX_LIMIT = 500


class TaskRef(BaseModel):
    """A transcription or OCR job that made (part of) a source's text."""

    kind: Literal["transcribe", "ocr", "link"]
    uid: str = Field(max_length=64)


class LibraryCreate(BaseModel):
    """A new library."""

    name: LibraryName


class LibraryPatch(BaseModel):
    """Rename or archive a library (the main one cannot be archived)."""

    name: LibraryName | None = None
    archived: bool | None = None


class LibraryView(BaseModel):
    """What a client sees of a library."""

    id: str
    name: str
    is_default: bool
    archived: bool
    created_at: datetime


class SourceUpsert(BaseModel):
    """
    Create or update a source by its ``client_ref``.

    Sending the same ``client_ref`` again changes the same source; it never
    makes a second one. Fields left out are left as they are.
    """

    kind: SourceKind | None = None
    library_id: str | None = None
    title: Title | None = None
    created_at: datetime | None = None
    duration_ms: int | None = Field(default=None, ge=0)
    language: str | None = Field(default=None, max_length=16)
    state: SourceState | None = None
    media_ref: str | None = Field(default=None, max_length=500)
    task_refs: list[TaskRef] | None = Field(default=None, max_length=20)


class SourceView(BaseModel):
    """One row of the library, with addresses (never the content itself)."""

    id: str
    client_ref: str | None
    library_id: str
    kind: SourceKind
    origin: Origin
    title: str
    state: SourceState
    duration_ms: int | None
    language: str | None
    media_ref: str | None
    task_refs: list[TaskRef]
    created_at: datetime
    updated_at: datetime
    deleted: bool


class ChangesPage(BaseModel):
    """A page of changes since a cursor, oldest first."""

    items: list[SourceView]
    next_cursor: str | None
    has_more: bool


class EventCreate(BaseModel):
    """
    One thing that happened to a source, reported by a client.

    ``reason`` is a short operational note; it never holds user text.
    """

    type: EventType
    channel: Annotated[str, StringConstraints(pattern=r"^[a-z0-9_-]{1,24}$")] = "app"
    result: Literal["ok", "fail", "skip"] = "ok"
    reason: str | None = Field(default=None, max_length=120)
    at: datetime | None = None


class EventView(BaseModel):
    """A stored event."""

    id: str
    source_id: str
    type: EventType
    channel: str
    result: str
    reason: str | None
    at: datetime
    trace_id: str | None


TextState = Literal["ready", "pending", "failed", "missing"]


class SegmentView(BaseModel):
    """One sentence of a recording: seconds from the start, who spoke."""

    start: float
    end: float
    speaker: int
    text: str


class SpeakerView(BaseModel):
    """How much one speaker talked."""

    id: int
    label: str
    seconds: float


JobKind = Literal["transcribe", "ocr"]


class TextJob(BaseModel):
    """The job the text was read from."""

    kind: JobKind
    uid: str


class SourceText(BaseModel):
    """One page of a source's text, or the reason there is none yet."""

    id: str
    kind: SourceKind
    title: str
    state: SourceState
    duration_ms: int | None = None
    language: str | None = None
    text_state: TextState
    failure_reason: str | None = None
    job: TextJob | None = None
    mode: Literal["segments", "text"] | None = None
    segments: list[SegmentView] | None = None
    speakers: list[SpeakerView] | None = None
    text: str | None = None
    total: int = 0
    offset: int = 0
    next_offset: int | None = None
