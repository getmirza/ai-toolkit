"""
Schemas for the blind gist judging back-office.

The browser payloads never carry system names: ``PairView`` and
``JudgmentView`` are the only shapes returned before a batch is unblinded.
"""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

Verdict = Literal["A", "B", "tie", "both_bad", "insufficient"]
Dimension = Literal["faithfulness", "coverage", "coherence", "concision"]
Side = Literal["A", "B"]

VERDICTS: tuple[str, ...] = ("A", "B", "tie", "both_bad", "insufficient")
DIMENSIONS: tuple[str, ...] = ("faithfulness", "coverage", "coherence", "concision")
MAX_TEXT_CHARS = 400_000
MAX_REASON_CHARS = 4000


class SideScores(BaseModel):
    """Optional 1-5 scores for one side of a pair."""

    faithfulness: int | None = Field(default=None, ge=1, le=5)
    coverage: int | None = Field(default=None, ge=1, le=5)
    concision: int | None = Field(default=None, ge=1, le=5)


class PairScores(BaseModel):
    """Optional per-side scores."""

    A: SideScores = Field(default_factory=SideScores)
    B: SideScores = Field(default_factory=SideScores)


class JudgmentIn(BaseModel):
    """A judge's verdict on one blinded pair."""

    verdict: Verdict
    dimension: Dimension | None = None
    reason: str = Field(default="", max_length=MAX_REASON_CHARS)
    scores: PairScores | None = None

    @field_validator("reason")
    @classmethod
    def _strip(cls, value: str) -> str:
        return value.strip()


class JudgmentView(JudgmentIn):
    """Judgment as returned to the browser (no system names)."""

    pair: str
    sid: str
    updated_at: str


class PairView(BaseModel):
    """One blinded pair: texts only, systems withheld."""

    pair: str
    sid: str
    A: str
    B: str
    judgment: JudgmentView | None = None


class TextProgress(BaseModel):
    """Per-source progress inside a batch."""

    sid: str
    family: str
    lang: str
    words: int
    pairs: list[str]
    judged: list[str]


class BatchSummary(BaseModel):
    """Row of the batch list."""

    batch: str
    created: str
    n_texts: int
    n_pairs: int
    judged: int
    revealed: bool
    complete: bool


class BatchDetail(BaseModel):
    """Batch with per-text progress."""

    batch: str
    created: str
    revealed: bool
    complete: bool
    texts: list[TextProgress]


class SourceView(BaseModel):
    """Source text and optional reference summaries."""

    sid: str
    family: str
    lang: str
    words: int
    text: str
    reference_summaries: list[str]


class BundleSource(BaseModel):
    """A source text in the lab bundle format (data/sources/<id>.json)."""

    id: str
    family: str = "?"
    lang: str = "?"
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)
    reference_summaries: list[str] = Field(default_factory=list)
    words: int | None = None


class BundlePair(BaseModel):
    """A pair in the lab key format (.key.json)."""

    pair: str
    sid: str
    A: str
    B: str


class BatchBundle(BaseModel):
    """
    Everything needed to serve a batch: sources, candidates and the key.

    Produced by ``lab/summarization/src/lab/export_batch.py``.
    """

    batch: str = Field(..., min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    created: str = ""
    systems: dict[str, str]
    sources: list[BundleSource]
    candidates: dict[str, dict[str, str]]
    pairs: list[BundlePair]


class ImportResult(BaseModel):
    """What an import did."""

    batch: str
    n_sources: int
    n_pairs: int
    replaced: bool


class MeView(BaseModel):
    """Who the caller is and whether they may judge."""

    user_id: str
    allowed: bool
