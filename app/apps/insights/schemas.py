"""Schemas for the Mirza operational event stream."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from fastapi_mongo_base.schemas import TenantUserEntitySchema
from pydantic import BaseModel, Field

EventType = Literal[
    "job_received",
    "job_delivered",
    "job_failed",
    "feedback_requested",
    "feedback_received",
    "support_message",
    "support_draft_created",
    "support_escalated",
]


class InsightEventCreate(BaseModel):
    """
    One operational event, emitted by a trusted Mirza service.

    ``attributes`` deliberately contains metadata only. Raw source files,
    transcripts, prompts, and generated documents stay in their source of
    record and are referenced by identifiers instead.
    """

    event_type: EventType
    user_id: str
    tenant_id: str
    workspace_id: str | None = None
    # Readable identity snapshot for the internal control room. Canonical ids
    # remain for joins and authorization; these fields make operations usable.
    phone_number: str | None = None
    telegram_user_id: str | None = None
    workspace_name: str | None = None
    job_id: str | None = None
    source_type: str | None = None
    channel: str | None = None
    occurred_at: datetime
    attributes: dict[str, str | int | float | bool | None] = Field(
        default_factory=dict,
    )


class InsightEventSchema(InsightEventCreate, TenantUserEntitySchema):
    """Persisted operational event."""
