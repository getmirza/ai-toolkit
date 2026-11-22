"""Request and response shapes of the back-office API."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, StringConstraints, model_validator

Channel = Literal["telegram", "bale", "web", "app", "extension", "api"]
TaskType = Literal["transcribe", "ocr", "promptic", "webpage", "youtube"]
UserSort = Literal["coins_used", "task_count", "last_active"]
Rating = Literal[-1, 0, 1]
Tag = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=32)
]
NoteText = (
    Annotated[str, StringConstraints(strip_whitespace=True, max_length=2000)] | None
)


class NoteEmptyError(ValueError):
    """A note with no rating, text or tags."""

    def __init__(self) -> None:
        """Carry the fixed validation message."""
        super().__init__("send a rating, a note or at least one tag")


class NoteIn(BaseModel):
    """An admin's feedback on one task. At least one of rating, note or tags."""

    rating: Rating | None = None
    note: NoteText = None
    tags: list[Tag] = Field(default_factory=list, max_length=10)

    @model_validator(mode="after")
    def _needs_content(self) -> NoteIn:
        if self.rating is None and not self.note and not self.tags:
            raise NoteEmptyError
        return self


class NoteOut(BaseModel):
    """A stored admin note."""

    id: str
    admin_user_id: str
    rating: int | None
    note: str | None
    tags: list[str]
    created_at: datetime | None


class TaskRow(BaseModel):
    """One task in the unified list. No contact data, no secrets."""

    type: TaskType
    uid: str
    user_id: str | None
    channel: str | None
    status: str | None
    created_at: datetime | None
    finished_at: datetime | None
    duration_s: float | None
    provider: str | None
    model: str | None
    prompt_name: str | None
    cost: float
    refunded: bool
    # "needs_review" / "pending" (refund not accepted by saas yet) / "refunded".
    refund_state: str | None = None
    refund_error: str | None = None
    error: str | None


class TaskPage(BaseModel):
    """One page of tasks. ``next_before`` + ``next_before_uid`` is the cursor."""

    items: list[TaskRow]
    next_before: datetime | None
    next_before_uid: str | None = None


class UserRow(BaseModel):
    """One user in the list. Phone and Telegram id are only in the reveal."""

    user_id: str
    display_name: str | None
    workspace_id: str | None = None
    channels: list[str]
    task_count: int
    failed_count: int
    last_active: datetime
    coins_used: float | None
    finance: dict[str, Any] | None = None
    finance_error: str | None = None


class UserPage(BaseModel):
    """One page of users with the total that matches the filters."""

    items: list[UserRow]
    total: int
    limit: int
    offset: int
    # True when a bound cut the data (see users.MAX_ACTIVITY_GROUPS and
    # COINS_CANDIDATES): the page is correct for what was read, not complete.
    truncated: bool = False


class AuditRow(BaseModel):
    """One audit entry."""

    ts: datetime
    admin_user_id: str
    action: str
    target: str
    trace_id: str | None


class AuditPage(BaseModel):
    """One page of audit entries, newest first."""

    items: list[AuditRow]
    total: int
    limit: int
    offset: int


Score = Annotated[int, Field(strict=True, ge=1, le=5)] | None


class ListeningRatingIn(BaseModel):
    """Scores of one listening sample; each save replaces the previous one."""

    naturalness: Score = None
    intelligibility: Score = None
    note: (
        Annotated[str, StringConstraints(strip_whitespace=True, max_length=500)] | None
    ) = None
    verdict: Literal["good", "ok", "reject"] | None = None
    best: bool = False
