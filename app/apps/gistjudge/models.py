"""
Beanie models for blind gist judging.

System names are stored on pairs and judgments so results can be unblinded
later; the routes strip them from every payload until then.
"""

from datetime import datetime
from typing import ClassVar

from fastapi_mongo_base.models import BaseEntity
from pydantic import Field
from pymongo import ASCENDING, IndexModel

from .schemas import PairScores


class GistBatch(BaseEntity):
    """A judged batch: the key's systems and the unblinding state."""

    batch: str
    kind: str = "gist"  # "gist" or "ocr"; batches stored before this field are gist
    created: str = ""
    systems: dict[str, str] = Field(default_factory=dict)
    imported_by: str = ""
    revealed_at: datetime | None = None
    revealed_by: str | None = None
    system_info: dict[str, dict[str, str]] = Field(default_factory=dict)
    machine_judge: str = ""

    class Settings:
        """One document per batch."""

        name = "gist_batches"
        indexes: ClassVar[list[IndexModel]] = [
            *BaseEntity.Settings.indexes,
            IndexModel([("batch", ASCENDING)], unique=True),
        ]


class GistSource(BaseEntity):
    """A source text of a batch."""

    batch: str
    sid: str
    family: str = "?"
    lang: str = "?"
    words: int = 0
    text: str = ""
    images: list[str] = Field(default_factory=list)
    reference_summaries: list[str] = Field(default_factory=list)
    # system -> draft machine score (MachineScore fields)
    machine_scores: dict[str, dict] = Field(default_factory=dict)

    class Settings:
        """One document per batch and text."""

        name = "gist_sources"
        indexes: ClassVar[list[IndexModel]] = [
            *BaseEntity.Settings.indexes,
            IndexModel([("batch", ASCENDING), ("sid", ASCENDING)], unique=True),
        ]


class GistPair(BaseEntity):
    """A blinded pair: which system is A and B, and their texts (cleaned for gist)."""

    batch: str
    pair: str
    sid: str
    a_system: str
    b_system: str
    a_text: str
    b_text: str
    a_images: list[str] = Field(default_factory=list)
    b_images: list[str] = Field(default_factory=list)

    class Settings:
        """One document per batch and pair id."""

        name = "gist_pairs"
        indexes: ClassVar[list[IndexModel]] = [
            *BaseEntity.Settings.indexes,
            IndexModel([("batch", ASCENDING), ("pair", ASCENDING)], unique=True),
            IndexModel([("batch", ASCENDING), ("sid", ASCENDING)]),
        ]


class GistJudgment(BaseEntity):
    """A judge's verdict on one pair, with the systems as they were shown."""

    batch: str
    pair: str
    sid: str
    judge_user_id: str
    a_system: str
    b_system: str
    verdict: str
    dimension: str | None = None
    reason: str = ""
    scores: PairScores | None = None

    class Settings:
        """One document per batch, pair and judge."""

        name = "gist_judgments"
        indexes: ClassVar[list[IndexModel]] = [
            *BaseEntity.Settings.indexes,
            IndexModel(
                [
                    ("batch", ASCENDING),
                    ("pair", ASCENDING),
                    ("judge_user_id", ASCENDING),
                ],
                unique=True,
            ),
            IndexModel([("batch", ASCENDING), ("judge_user_id", ASCENDING)]),
        ]


class GistRanking(BaseEntity):
    """One atomic ranking per judge and source."""

    batch: str
    sid: str
    judge_user_id: str
    candidate_set: str
    ranks: dict[str, int]
    none_acceptable: bool = False

    class Settings:
        """Unique ranking per judge and sample."""

        name = "gist_rankings"
        indexes: ClassVar[list[IndexModel]] = [
            *BaseEntity.Settings.indexes,
            IndexModel(
                [
                    ("judge_user_id", ASCENDING),
                    ("batch", ASCENDING),
                    ("sid", ASCENDING),
                ],
                unique=True,
            ),
        ]


class GistFeedback(BaseEntity):
    """A judge's edited summary and note for one system's output on one text."""

    batch: str
    sid: str
    system: str
    judge_user_id: str
    edited_text: str = ""
    note: str = ""

    class Settings:
        """One document per judge, text and system."""

        name = "gist_feedback"
        indexes: ClassVar[list[IndexModel]] = [
            *BaseEntity.Settings.indexes,
            IndexModel(
                [
                    ("batch", ASCENDING),
                    ("sid", ASCENDING),
                    ("system", ASCENDING),
                    ("judge_user_id", ASCENDING),
                ],
                unique=True,
            ),
        ]
