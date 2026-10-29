"""Shape of one request event."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, field_validator

from utils.tracing import sanitize_trace_id

RETENTION_DAYS = 14
Status = Literal["start", "ok", "fail", "skip", "info"]
# "kind:value", e.g. task:<uid>, msg:mirza://telegram/<bot>/<chat>/<msg>,
# purchase:<uid>, case:<n>, usage:<uid>, user:<id>. No spaces, no content.
Ref = Annotated[
    str,
    StringConstraints(pattern=r"^[a-z_]{1,16}:\S{1,200}$", max_length=217),
]
Name = Annotated[
    str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_.:-]{0,63}$")
]


def _now() -> datetime:
    return datetime.now(UTC)


class InvalidTraceIdError(ValueError):
    """A trace id that is not a UUID."""

    def __init__(self) -> None:
        """Carry the fixed validation message."""
        super().__init__("trace_id must be a UUID")


class RequestEventCreate(BaseModel):
    """
    One step of one request, written by a trusted Mirza service.

    ``detail`` is a short operational note (error category, status code,
    "served_by=x skipped=y"). It must never hold user text, prompts,
    transcripts or file contents; ``refs`` point at those instead.
    """

    trace_id: str
    parent_trace_id: str | None = None
    ts: datetime = Field(default_factory=_now)
    service: Annotated[str, StringConstraints(pattern=r"^[a-z0-9-]{1,32}$")]
    step: Name
    status: Status = "info"
    duration_ms: int | None = Field(default=None, ge=0)
    refs: list[Ref] = Field(default_factory=list, max_length=8)
    client: Name | None = None
    model: str | None = Field(default=None, max_length=128)
    tokens_in: int | None = Field(default=None, ge=0)
    tokens_out: int | None = Field(default=None, ge=0)
    cost: float | None = None
    detail: str | None = Field(default=None, max_length=300)

    @field_validator("trace_id")
    @classmethod
    def _trace(cls, value: str) -> str:
        clean = sanitize_trace_id(value)
        if clean is None:
            raise InvalidTraceIdError
        return clean

    @field_validator("parent_trace_id")
    @classmethod
    def _parent(cls, value: str | None) -> str | None:
        return sanitize_trace_id(value) if value else None

    @field_validator("ts")
    @classmethod
    def _utc(cls, value: datetime) -> datetime:
        return value if value.tzinfo else value.replace(tzinfo=UTC)


class RequestEventSchema(RequestEventCreate):
    """Persisted event (same fields; the store adds ids)."""
