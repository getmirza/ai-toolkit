"""Schemas for Mirza Qalam dictation: vocabulary, cleanup, and feedback."""

from typing import Literal

from fastapi_mongo_base.schemas import TenantUserEntitySchema
from pydantic import BaseModel, Field, field_validator, model_validator

MAX_TERMS = 200
MAX_TERM_CHARS = 64
MAX_CLEANUP_CHARS = 8000
# Keyboard «میرزا» row (spec ص۵, ص۶, م۶): tone, register swap, English, bullets.
REWRITE_STYLES = ("formal", "friendly", "shorter", "register", "english", "bullets")
RewriteStyle = Literal[
    "formal", "friendly", "shorter", "register", "english", "bullets"
]


def normalize_terms(terms: list[str]) -> list[str]:
    """Strip, drop empties, de-duplicate (order kept), and enforce limits."""
    seen: set[str] = set()
    result: list[str] = []
    for raw in terms:
        term = " ".join(str(raw).split())
        if not term or term in seen:
            continue
        if len(term) > MAX_TERM_CHARS:
            msg = f"Each term must be at most {MAX_TERM_CHARS} characters"
            raise ValueError(msg)
        seen.add(term)
        result.append(term)
    if len(result) > MAX_TERMS:
        msg = f"At most {MAX_TERMS} terms are allowed"
        raise ValueError(msg)
    return result


class VocabularyUpdate(BaseModel):
    """Replace the user's personal vocabulary."""

    terms: list[str] = Field(default_factory=list)

    @field_validator("terms")
    @classmethod
    def _normalize(cls, value: list[str]) -> list[str]:
        return normalize_terms(value)


class VocabularySchema(TenantUserEntitySchema):
    """One vocabulary document per tenant/user."""

    terms: list[str] = Field(default_factory=list)


class CleanupRequest(BaseModel):
    """Raw ASR text to turn into typed text."""

    text: str = Field(..., min_length=1, max_length=MAX_CLEANUP_CHARS)
    transcribe_task_uid: str | None = None
    mode: Literal["speed", "accuracy"] | None = Field(
        default="speed",
        description="Cleanup mode: 'speed' uses ultra-fast LLM; 'accuracy' uses deeper model",
    )
    style: RewriteStyle | None = Field(
        default=None,
        description=(
            "Rewrite instead of cleanup: 'formal', 'friendly', 'shorter', "
            "'register' (spoken <-> written Persian), 'english' (natural English), "
            "'bullets'. Empty means plain cleanup."
        ),
    )


class CleanupResponse(BaseModel):
    """Cleaned dictation text and the PrompticTask that produced it."""

    uid: str
    text: str
    raw_text: str
    style: RewriteStyle | None = None


MAX_PROCESS_NOTES_CHARS = 8000


class MeetingProcessRequest(BaseModel):
    """Process raw text into meeting minutes, study notes, or summary."""

    text: str = Field(..., min_length=1)
    template: Literal[
        "minutes",
        "pamphlet",
        "summary",
        "meeting_minutes",
        "framework",
        "translate",
    ] = Field(
        default="minutes",
        description=(
            "Target structure: 'minutes' or 'meeting_minutes' (صورت‌جلسه), "
            "'pamphlet' or 'framework' (جزوه), 'summary' (خلاصه), "
            "'translate' (ترجمه, needs `language`). The second names are "
            "the core skill ids (mirza-core skills.yaml)."
        ),
    )
    language: str | None = Field(
        default=None,
        max_length=32,
        description=(
            "Output language. Empty or 'auto' (the default) means the text's "
            "own language; a value such as 'English' or 'fa' asks for that one. "
            "For 'translate' it is the target language and is required."
        ),
    )
    notes: str | None = Field(
        default=None,
        max_length=MAX_PROCESS_NOTES_CHARS,
        description=(
            "The user's own marks and notes from the recording, one per line "
            "with its time ('12:30 — budget'). Minutes, booklet and summary "
            "give these points weight; a translation ignores them."
        ),
    )

    not_before_ms: int | None = Field(
        default=None,
        ge=0,
        description=(
            "«Make again»: a result of the same request made before this time "
            "(milliseconds since 1970) is not handed back; a new one is made. "
            "Asking again with the same value reuses that new one."
        ),
    )

    @model_validator(mode="after")
    def _translate_names_a_language(self) -> "MeetingProcessRequest":
        """Require a target for a translation; 'auto' would mean the same language."""
        target = (self.language or "").strip().lower()
        if self.template == "translate" and target in {"", "auto", "source"}:
            msg = "translate needs a target language"
            raise ValueError(msg)
        return self


MAX_TITLE_INPUT_CHARS = 3000


class TitleRequest(BaseModel):
    """Text of a file that needs a topical title."""

    text: str = Field(..., min_length=1)


class TitleResponse(BaseModel):
    """A short title in the text's language, or none when it could not be made."""

    title: str | None = None


class MeetingProcessResponse(BaseModel):
    """Structured markdown result."""

    uid: str
    template: str
    result: str


class FeedbackRequest(BaseModel):
    """User rating of one cleanup result."""

    rating: Literal["good", "bad"]
    note: str | None = Field(default=None, max_length=1000)


class ProfilePhotoRequest(BaseModel):
    """A photo already uploaded to Mirza's file service, to become the account's profile photo."""

    url: str = Field(..., max_length=2048)
