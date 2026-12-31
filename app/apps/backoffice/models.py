"""What the back-office itself stores: audit, notes, ratings, problem reports."""

from __future__ import annotations

from datetime import datetime
from typing import ClassVar, Literal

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


class BackofficeListeningRating(BaseEntity):
    """One admin's blind-listening scores for one sample (replaced on each save)."""

    run_id: str
    sample_id: str
    admin_user_id: str
    naturalness: int | None = None
    intelligibility: int | None = None
    note: str | None = None
    # One-click comparison verdict (good / ok / reject) and «best of this sentence».
    verdict: str | None = None
    best: bool = False

    class Settings:
        """One row per admin, run and sample."""

        name = "backoffice_listening_ratings"
        indexes: ClassVar[list[IndexModel]] = [
            *BaseEntity.Settings.indexes,
            IndexModel(
                [
                    ("admin_user_id", ASCENDING),
                    ("run_id", ASCENDING),
                    ("sample_id", ASCENDING),
                ],
                unique=True,
            ),
        ]


class BackofficeProblemEvent(BaseEntity):
    """
    One error report of the error tracker, reduced to what the list needs.

    Rows are written and read through the raw collection (problem_source.sync);
    this class declares the indexes. The steps before the error stay in the
    tracker and are read from there on demand.
    """

    event_id: str
    received_at: datetime

    class Settings:
        """One row per tracker event; rows leave after 90 days."""

        name = "backoffice_problem_events"
        indexes: ClassVar[list[IndexModel]] = [
            IndexModel([("event_id", ASCENDING)], unique=True),
            IndexModel([("key", ASCENDING), ("at", DESCENDING)]),
            IndexModel([("user_id", ASCENDING), ("at", DESCENDING)]),
            IndexModel([("at", DESCENDING)]),
            IndexModel([("received_at", ASCENDING)], expireAfterSeconds=90 * 86_400),
        ]


class BackofficeJourneyEvent(BaseEntity):
    """
    One app report of one person: counts, times and fixed words, never text.

    Rows are written and read through the raw collection (journey_store.save);
    this class declares the indexes.
    """

    user_id: str
    at: datetime
    received_at: datetime

    class Settings:
        """One person by time; rows leave after 30 days."""

        name = "backoffice_journey_events"
        indexes: ClassVar[list[IndexModel]] = [
            IndexModel([("user_id", ASCENDING), ("at", DESCENDING)]),
            # Only reports that carry an id have the field.
            IndexModel([("event_id", ASCENDING)], unique=True, sparse=True),
            IndexModel([("received_at", ASCENDING)], expireAfterSeconds=30 * 86_400),
        ]


class BackofficeProblemDecision(BaseEntity):
    """What the team decided about one problem. The audit trail has the history."""

    key: str
    state: Literal["fix", "later", "ignore", "fixed"]
    note: str | None = None
    admin_user_id: str
    decided_at: datetime
    # Newest build of each app when it was decided; a "fixed" problem has come
    # back when a newer build shows it.
    builds: dict[str, int] = Field(default_factory=dict)

    class Settings:
        """One current decision per problem."""

        name = "backoffice_problem_decisions"
        indexes: ClassVar[list[IndexModel]] = [
            *BaseEntity.Settings.indexes,
            IndexModel([("key", ASCENDING)], unique=True),
        ]
