"""Shapes of the user's library: libraries, sources and their events."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

SourceKind = Literal["recording", "file", "document", "link", "text", "voice"]
Origin = Literal["app", "telegram", "bale", "web", "api", "backfill", "metafeed"]
# What a client may claim on create; backfill, telegram and bale stay server-only.
ClientOrigin = Literal["app", "web", "api", "metafeed"]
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

LINK_URL_MAX_CHARS = 2000

MAIN_LIBRARY_NAME = "کتابخانهٔ اصلی"
CHANGES_DEFAULT_LIMIT = 100
CHANGES_MAX_LIMIT = 500


class TaskRef(BaseModel):
    """A job that made (part of) a source's text."""

    kind: Literal["transcribe", "ocr", "youtube", "webpage", "link"]
    uid: str = Field(max_length=64)


class ForwardFrom(BaseModel):
    """Original channel or sender identity for forwarded messenger content."""

    kind: Literal["channel", "user", "hidden"]
    id: str | None = Field(default=None, max_length=128)
    username: str | None = Field(default=None, max_length=128)
    title: str | None = Field(default=None, max_length=300)

    @model_validator(mode="after")
    def _no_third_person_identity(self) -> ForwardFrom:
        """Keep nothing about a person who forwarded-from: only that it was one."""
        if self.kind in {"user", "hidden"}:
            self.id = self.username = self.title = None
        return self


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
    url: str | None = Field(default=None, max_length=LINK_URL_MAX_CHARS)
    forward_from: ForwardFrom | None = None
    # Used only when the source is made; an update never changes the origin.
    origin: ClientOrigin | None = None

    @field_validator("url")
    @classmethod
    def _http_url_only(cls, value: str | None) -> str | None:
        if value is None:
            return value
        parts = urlsplit(value)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            msg = "url must be an http or https address"
            raise ValueError(msg)
        return value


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
    url: str | None = None
    forward_from: ForwardFrom | None = None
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


JobKind = Literal["transcribe", "ocr", "youtube", "webpage"]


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


# ---- Asking (stage C) --------------------------------------------------------

QUESTION_MAX_CHARS = 2_000
CLIENT_TEXT_MAX_CHARS = 400_000


class AskTurn(BaseModel):
    """One earlier turn of the conversation, so a follow-up question makes sense."""

    role: Literal["user", "assistant"]
    text: str = Field(max_length=8_000)


class AskSentence(BaseModel):
    """A sentence sent from the phone; ``start_ms`` when the recording has times."""

    start_ms: int | None = None
    text: str = Field(max_length=8_000)


class AskRequest(BaseModel):
    """
    A question about one file or a whole library.

    One file: ``source_id`` (in the account), or ``title`` with ``sentences``
    (a file whose text is only on the phone). Neither: the whole library
    (``library_id``, or every library).
    """

    question: str = Field(min_length=1, max_length=QUESTION_MAX_CHARS)
    source_id: str | None = Field(default=None, max_length=64)
    library_id: str | None = Field(default=None, max_length=64)
    title: str | None = Field(default=None, max_length=300)
    sentences: list[AskSentence] | None = Field(default=None, max_length=20_000)
    history: list[AskTurn] = Field(default_factory=list, max_length=20)


class AskCitation(BaseModel):
    """A piece of a file the answer used: [n] in the answer points here."""

    n: int
    source_id: str | None
    title: str
    start_ms: int | None = None
    quote: str


class AskSkipped(BaseModel):
    """A file the question could not use, and why: pending, failed or missing."""

    source_id: str
    title: str
    reason: str


class AskResponse(BaseModel):
    """The answer, what it cites, and what was left out."""

    answer: str
    found: bool
    citations: list[AskCitation]
    files_used: int
    skipped: list[AskSkipped]
    skipped_count: int = 0
    uid: str | None = None


ProfileSourceType = Literal[
    "youtube_channel", "x_account", "domain", "telegram_channel", "bale_channel"
]


class ProfileSource(BaseModel):
    """One real origin of the user's content: a channel, an account or a site."""

    type: ProfileSourceType
    handle: str | None = Field(default=None, max_length=200)
    name: str | None = Field(default=None, max_length=300)
    count: int = 0
    last_seen_at: datetime | None = None
    evidence: list[str] = Field(default_factory=list)


class ProfileTopic(BaseModel):
    """One topic of interest: a short Persian label, its weight and its evidence."""

    label: str = Field(max_length=80)
    weight: float = Field(ge=0, le=1)
    evidence: list[str] = Field(default_factory=list)


class ProfileLlm(BaseModel):
    """The model call that made the topics (no text, only the bill)."""

    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
