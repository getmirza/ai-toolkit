"""
Schemas for the blind gist judging back-office.

The browser payloads never carry system names: ``PairView`` and
``JudgmentView`` are the only shapes returned before a batch is unblinded.
"""

import re
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, Field, field_validator

BatchKind = Literal["gist", "ocr"]
Verdict = Literal["A", "B", "tie", "both_bad", "insufficient"]
Dimension = Literal[
    "faithfulness",
    "coverage",
    "coherence",
    "concision",
    "text_accuracy",
    "tables",
    "structure",
    "completeness",
]
Side = Literal["A", "B"]

VERDICTS: tuple[str, ...] = ("A", "B", "tie", "both_bad", "insufficient")
# Main-difference axes per batch kind. "gist" is the original set.
DIMENSIONS_BY_KIND: dict[str, tuple[str, ...]] = {
    "gist": ("faithfulness", "coverage", "coherence", "concision"),
    "ocr": ("text_accuracy", "tables", "structure", "completeness"),
}
# 1-5 score axes per batch kind (gist never had a coherence score).
SCORE_AXES_BY_KIND: dict[str, tuple[str, ...]] = {
    "gist": ("faithfulness", "coverage", "concision"),
    "ocr": ("text_accuracy", "tables", "structure", "completeness"),
}
DIMENSIONS: tuple[str, ...] = tuple(
    dict.fromkeys(d for ds in DIMENSIONS_BY_KIND.values() for d in ds)
)
MAX_TEXT_CHARS = 400_000
MAX_REASON_CHARS = 4000
MAX_IMAGES = 12
MAX_IMAGE_CHARS = 3_000_000  # one data URL; a 1400 px JPEG page is ~0.2 MB
MAX_IMAGES_CHARS = 8_000_000  # all pictures of one source or candidate
_IMAGE_RE = re.compile(r"^data:image/(?:jpeg|png|webp);base64,[A-Za-z0-9+/=]+$")


def _check_images(images: list[str]) -> list[str]:
    """Allow only inline image data URLs: no remote URL ever reaches the browser."""
    if len(images) > MAX_IMAGES:
        msg = f"at most {MAX_IMAGES} images"
        raise ValueError(msg)
    if sum(len(i) for i in images) > MAX_IMAGES_CHARS:
        msg = "images are too large in total"
        raise ValueError(msg)
    for image in images:
        if len(image) > MAX_IMAGE_CHARS or not _IMAGE_RE.match(image):
            msg = "images must be small data:image/(jpeg|png|webp);base64 URLs"
            raise ValueError(msg)
    return images


Images = Annotated[list[str], AfterValidator(_check_images)]


class SideScores(BaseModel):
    """Optional 1-5 scores for one side of a pair."""

    faithfulness: int | None = Field(default=None, ge=1, le=5)
    coverage: int | None = Field(default=None, ge=1, le=5)
    concision: int | None = Field(default=None, ge=1, le=5)
    text_accuracy: int | None = Field(default=None, ge=1, le=5)
    tables: int | None = Field(default=None, ge=1, le=5)
    structure: int | None = Field(default=None, ge=1, le=5)
    completeness: int | None = Field(default=None, ge=1, le=5)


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
    """One blinded pair: texts and pictures only, systems withheld."""

    pair: str
    sid: str
    kind: BatchKind = "gist"
    A: str
    B: str
    A_images: list[str] = Field(default_factory=list)
    B_images: list[str] = Field(default_factory=list)
    judgment: JudgmentView | None = None


class TextProgress(BaseModel):
    """Per-source progress inside a batch."""

    sid: str
    family: str
    lang: str
    words: int
    n_images: int = 0
    pairs: list[str]
    judged: list[str]


class BatchSummary(BaseModel):
    """Row of the batch list."""

    batch: str
    kind: BatchKind = "gist"
    created: str
    n_judged_texts: int = 0
    n_texts: int
    n_pairs: int
    judged: int
    revealed: bool
    complete: bool


class BatchDetail(BaseModel):
    """Batch with per-text progress."""

    batch: str
    kind: BatchKind = "gist"
    created: str
    revealed: bool
    complete: bool
    texts: list[TextProgress]


class SourceView(BaseModel):
    """Source text and/or page pictures, plus optional reference summaries."""

    sid: str
    kind: BatchKind = "gist"
    family: str
    lang: str
    words: int
    text: str
    images: list[str] = Field(default_factory=list)
    reference_summaries: list[str]


class BundleSource(BaseModel):
    """A source text in the lab bundle format (data/sources/<id>.json)."""

    id: str
    family: str = "?"
    lang: str = "?"
    # Gist sources need text (checked on import); OCR sources may be pictures only.
    text: str = Field(default="", max_length=MAX_TEXT_CHARS)
    images: Images = Field(default_factory=list)
    reference_summaries: list[str] = Field(default_factory=list)
    words: int | None = None


class BundleCandidate(BaseModel):
    """A candidate with pictures (OCR: Markdown text plus the rebuilt page images)."""

    text: str = Field(default="", max_length=MAX_TEXT_CHARS)
    images: Images = Field(default_factory=list)


class BundlePair(BaseModel):
    """A pair in the lab key format (.key.json)."""

    pair: str
    sid: str
    A: str
    B: str


class MachineScore(BaseModel):
    """
    A draft machine score, 1-10 (a mean of judges may be fractional).

    A human ranking confirms or overrides it.
    """

    coverage: float | None = Field(default=None, ge=1, le=10)
    faithfulness: float | None = Field(default=None, ge=1, le=10)
    clarity: float | None = Field(default=None, ge=1, le=10)
    overall: float | None = Field(default=None, ge=1, le=10)
    note: str = Field(default="", max_length=MAX_REASON_CHARS)


class SystemInfo(BaseModel):
    """What a system is, shown only once its text is open to the viewer."""

    model: str = Field(default="", max_length=120)
    public: str = Field(default="", max_length=300)


class FeedbackIn(BaseModel):
    """A judge's edited version of one summary and a note on it."""

    edited_text: str = Field(default="", max_length=MAX_TEXT_CHARS)
    note: str = Field(default="", max_length=MAX_REASON_CHARS)


class BatchBundle(BaseModel):
    """
    Everything needed to serve a batch: sources, candidates and the key.

    Produced by ``lab/summarization/src/lab/export_batch.py``.
    """

    batch: str = Field(..., min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    kind: BatchKind = "gist"
    created: str = ""
    systems: dict[str, str]
    sources: list[BundleSource]
    # system -> source id -> text (old format) or {text, images}
    candidates: dict[str, dict[str, str | BundleCandidate]]
    pairs: list[BundlePair]
    system_info: dict[str, SystemInfo] = Field(default_factory=dict)
    machine_judge: str = Field(default="", max_length=120)
    # source id -> system -> draft score
    machine_scores: dict[str, dict[str, MachineScore]] = Field(default_factory=dict)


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


class RankingIn(BaseModel):
    """
    Shared ranks represent ties. Lower ranks are better.

    ``none_acceptable`` rejects every candidate; ranks are then optional, and
    when given they still have to cover every candidate.
    """

    candidate_set: str
    ranks: dict[str, int]
    none_acceptable: bool = False


class RankingCandidate(BaseModel):
    """One candidate with a blind identifier."""

    id: str
    text: str
    images: list[str]


class RankingView(BaseModel):
    """Candidates and the current judge's saved ranks."""

    candidate_set: str
    candidates: list[RankingCandidate]
    ranks: dict[str, int]
    none_acceptable: bool = False
