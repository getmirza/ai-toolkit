"""Back-office audit trail and admin notes (the only data this API writes)."""

from __future__ import annotations

from datetime import datetime
from typing import ClassVar

from fastapi_mongo_base.models import BaseEntity
from pydantic import Field
from pymongo import ASCENDING, DESCENDING, IndexModel


class BackofficeAudit(BaseEntity):
    """Who viewed or revealed what. Never holds the revealed value itself."""

    ts: datetime
    admin_user_id: str
    action: str
    target: str
    trace_id: str | None = None

    class Settings:
        """Newest first, per admin and per action."""

        name = "backoffice_audit"
        indexes: ClassVar[list[IndexModel]] = [
            *BaseEntity.Settings.indexes,
            IndexModel([("ts", DESCENDING)]),
            IndexModel([("admin_user_id", ASCENDING), ("ts", DESCENDING)]),
        ]


class BackofficeTaskNote(BaseEntity):
    """An admin's rating, note and tags on one task (feedback for quality review)."""

    task_type: str
    task_uid: str
    admin_user_id: str
    rating: int | None = None
    note: str | None = None
    tags: list[str] = Field(default_factory=list)

    class Settings:
        """Notes of one task, newest first."""

        name = "backoffice_task_notes"
        indexes: ClassVar[list[IndexModel]] = [
            *BaseEntity.Settings.indexes,
            IndexModel([("task_type", ASCENDING), ("task_uid", ASCENDING)]),
        ]
