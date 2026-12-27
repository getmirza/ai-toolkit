"""Schemas for Mirza Qalam dictation: vocabulary, cleanup, and feedback."""

import base64
import binascii
import re
from datetime import datetime
from typing import Annotated, Literal

from fastapi_mongo_base.schemas import TenantUserEntitySchema
from pydantic import (
    BaseModel,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

from .actions import PROCESS_PROMPTS

MAX_TERMS = 200
MAX_TERM_CHARS = 64
MAX_CLEANUP_CHARS = 8000
# Keyboard «میرزا» row (spec ص۵, ص۶, م۶): tone, register swap, English, proofread
# (owner, 20 Dec 2026: replaces bullets in the app; bullets stays for older apps).
REWRITE_STYLES = (
    "formal",
    "friendly",
    "shorter",
    "register",
    "english",
    "bullets",
    "proofread",
)
# «مثل خودم» (spec ص۹, «لحن‌یاد»): the one style that needs ``tone_profile``,
# so it is not in REWRITE_STYLES (the styles that stand alone).
OWN_STYLE = "own"
# «ترجمه» with a target language (owner, 20 Dec 2026): the phone sends one of
# these codes; only the server's own English name reaches the prompt.
TRANSLATE_STYLE = "translate"
TARGET_LANGUAGES = {
    "en": "English",
    "fa": "Persian",
    "ar": "Arabic",
    "tr": "Turkish",
    "az": "Azerbaijani (Latin script)",
    "ckb": "Kurdish (Sorani)",
    "ps": "Pashto",
    "ur": "Urdu",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "it": "Italian",
    "pt": "Portuguese",
    "nl": "Dutch",
    "ru": "Russian",
}
# «نویسنده» (owner, 20 Dec 2026): the person's idea, keywords or draft becomes a
# whole text of one kind. The phone sends one of these codes; only the server's own
# English name reaches the prompt.
WRITE_STYLE = "write"
WRITE_KINDS = {
    "message": "a chat message",
    "email": "an email",
    "post": "a short social-media post",
    "reply": "a reply to a message the person received",
    # «مستند برای حرفم»: not written by the model; a real quotation found on the
    # web and checked against its source (apps/dictation/quotes.py).
    "quote": "a real quotation that backs the point",
}
RewriteStyle = Literal[
    "formal",
    "friendly",
    "shorter",
    "register",
    "english",
    "bullets",
    "proofread",
    "write",
    "translate",
    "own",
]
MAX_TONE_PROFILE_CHARS = 300
# Everything a tone profile may say. The phone sends keys from this list,
# joined by commas; the sentence for each key is the server's own
# (services.TONE_SENTENCES), so no text of the request reaches the prompt.
TONE_DESCRIPTORS = (
    "formal",
    "colloquial",
    "short_sentences",
    "long_sentences",
    "emoji",
    "no_emoji",
    "end_mark",
    "no_end_mark",
    "exclaims",
    "greet_salam",
    "greet_dorood",
    "greet_salam_aleykom",
    "greet_vaght_bekheyr",
    "greet_sobh_bekheyr",
    "thanks_mamnoon",
    "thanks_merci",
    "thanks_moteshakeram",
    "thanks_sepas",
    "thanks_tashakor",
    "thanks_damet_garm",
)


def normalize_tone_profile(value: str) -> str:
    """Return the keys joined by commas; refuse anything outside the vocabulary."""
    if len(value) > MAX_TONE_PROFILE_CHARS:
        msg = f"tone_profile must be at most {MAX_TONE_PROFILE_CHARS} characters"
        raise ValueError(msg)
    keys = [key.strip() for key in value.split(",")]
    if any(key not in TONE_DESCRIPTORS for key in keys):
        msg = "tone_profile has a word outside the allowed descriptors"
        raise ValueError(msg)
    if len(set(keys)) != len(keys):
        msg = "tone_profile repeats a descriptor"
        raise ValueError(msg)
    return ",".join(keys)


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
        description=(
            "Cleanup mode: 'speed' uses ultra-fast LLM; 'accuracy' uses deeper model"
        ),
    )
    tidy: bool = Field(
        default=False,
        description=(
            "The keyboard's «مرتب کن» on written text: layout only, no dictation "
            "clean-up. Sent by the keyboard's tidy button, never by a dictation."
        ),
    )
    style: RewriteStyle | None = Field(
        default=None,
        description=(
            "Rewrite instead of cleanup: 'formal', 'friendly', 'shorter', "
            "'register' (spoken <-> written Persian), 'english' (natural English), "
            "'bullets', 'proofread' (fix spelling, grammar and wording), 'translate' (needs "
            "`target_language`), "
            "'write' (write a whole text from the person's idea; needs `write_kind`), "
            "'own' (the person's own tone; needs `tone_profile`). "
            "Empty means plain cleanup."
        ),
    )
    tone_profile: str | None = Field(
        default=None,
        description=(
            "Only with style 'own': the person's writing habits in this app, "
            "as descriptor keys joined by commas (for example "
            "'colloquial,short_sentences,emoji'). Only the keys of "
            "TONE_DESCRIPTORS, at most 300 characters; anything else is 422."
        ),
    )

    target_language: str | None = Field(
        default=None,
        description=(
            "Only with style 'translate': the language to translate into, one of "
            "TARGET_LANGUAGES (for example 'en', 'fa', 'ar'); anything else is 422."
        ),
    )

    write_kind: str | None = Field(
        default=None,
        description=(
            "Only with style 'write': the kind of text to write, one of WRITE_KINDS "
            "('message', 'email', 'post', 'reply'); anything else is 422."
        ),
    )

    @field_validator("write_kind")
    @classmethod
    def _known_write_kind(cls, value: str | None) -> str | None:
        if value is not None and value not in WRITE_KINDS:
            msg = "write_kind is not one of the supported kinds"
            raise ValueError(msg)
        return value

    @field_validator("target_language")
    @classmethod
    def _known_language(cls, value: str | None) -> str | None:
        if value is not None and value not in TARGET_LANGUAGES:
            msg = "target_language is not one of the supported languages"
            raise ValueError(msg)
        return value

    @field_validator("tone_profile")
    @classmethod
    def _tone_keys_only(cls, value: str | None) -> str | None:
        return None if value is None else normalize_tone_profile(value)

    @model_validator(mode="after")
    def _own_goes_with_a_profile(self) -> "CleanupRequest":
        if (self.style == OWN_STYLE) != (self.tone_profile is not None):
            msg = "style 'own' and tone_profile go together"
            raise ValueError(msg)
        if (self.style == TRANSLATE_STYLE) != (self.target_language is not None):
            msg = "style 'translate' and target_language go together"
            raise ValueError(msg)
        if (self.style == WRITE_STYLE) != (self.write_kind is not None):
            msg = "style 'write' and write_kind go together"
            raise ValueError(msg)
        return self


class CleanupResponse(BaseModel):
    """Cleaned dictation text and the PrompticTask that produced it."""

    uid: str
    text: str
    raw_text: str
    style: RewriteStyle | None = None
    # False: the cleanup was not back in time and ``text`` is the raw text.
    cleaned: bool = True


MAX_PROCESS_NOTES_CHARS = 8000


class MeetingProcessRequest(BaseModel):
    """Process raw text into meeting minutes, study notes, or summary."""

    text: str = Field(..., min_length=1)
    template: str = Field(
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
    wait: bool = Field(
        default=True,
        description=(
            "False: answer at once with the task's uid and status; the result "
            "comes from GET /dictation/meeting/process/{uid}. True (the "
            "default, older apps): the answer waits for the result."
        ),
    )

    @field_validator("template")
    @classmethod
    def _template_is_offered(cls, value: str) -> str:
        """Accept only a template there is a prompt for."""
        if value not in PROCESS_PROMPTS:
            msg = "unknown template"
            raise ValueError(msg)
        return value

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
    """Where the task stands; ``result`` (markdown) once it is completed."""

    uid: str
    template: str
    task_status: Literal["processing", "completed", "error"] = "completed"
    result: str | None = None
    # Why it failed: ``insufficient_quota``, ``interrupted_by_restart``,
    # ``lost`` or ``processing_failed``.
    error: str | None = None


class FeedbackRequest(BaseModel):
    """User rating of one cleanup result."""

    rating: Literal["good", "bad"]
    note: str | None = Field(default=None, max_length=1000)


class ProfilePhotoRequest(BaseModel):
    """A photo uploaded to Mirza's file service, to become the profile photo."""

    url: str = Field(..., max_length=2048)


MAX_CLIP_PINS = 30
MAX_CLIP_PIN_CHARS = 5000
MAX_EMOJI_PINS = 24
MAX_EMOJI_CHARS = 32
MAX_VOICE_PRINT_BYTES = 8192
# Passwords and details the keyboard encrypted on the phone with a recovery
# phrase only the person has; the first bytes name the format.
MAX_VAULT_CHARS = 40_000
VAULT_MAGIC = b"MV1"
# The whole PUT body; larger requests get 413 before anything is stored.
MAX_KEYBOARD_SYNC_BYTES = 64 * 1024
MAX_SETTINGS = 64
MAX_SETTING_TEXT_CHARS = 64
SETTING_NAME = re.compile(r"[a-z][a-z0-9_]{0,39}")

# A setting is a switch, a number, a choice's name or a list of names (the
# languages that are on): never free text.
SettingValue = (
    StrictBool
    | StrictInt
    | Annotated[StrictStr, Field(max_length=MAX_SETTING_TEXT_CHARS)]
    | Annotated[
        list[Annotated[StrictStr, Field(max_length=MAX_SETTING_TEXT_CHARS)]],
        Field(max_length=MAX_SETTINGS),
    ]
)


def _unique_pins(values: list[str], max_chars: int) -> list[str]:
    """Drop blank and too-long pins and repeats, keeping the order."""
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        if not value.strip() or len(value) > max_chars or value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


class KeyboardSyncFields(BaseModel):
    """
    What the keyboard keeps on the account: pins, voice print and settings.

    The voice print is the speaker model's output (little-endian float32,
    base64), never a recording; ``voice_model`` names the model that made it.
    ``settings`` are the keyboard's own choices (layout, sizes, switches,
    languages) under short names; the keyboard sends them whole.
    """

    clip_pins: list[str] = Field(default_factory=list, max_length=MAX_CLIP_PINS)
    emoji_pins: list[str] = Field(default_factory=list, max_length=MAX_EMOJI_PINS)
    voice_print: str | None = Field(default=None, max_length=MAX_VOICE_PRINT_BYTES * 2)
    voice_model: str | None = Field(default=None, max_length=64)
    settings: dict[str, SettingValue] | None = Field(
        default=None, max_length=MAX_SETTINGS
    )
    vault: str | None = Field(default=None, max_length=MAX_VAULT_CHARS)

    @field_validator("settings")
    @classmethod
    def _settings(cls, value: dict | None) -> dict | None:
        for name in value or {}:
            if not SETTING_NAME.fullmatch(name):
                msg = "setting names are short lower-case words"
                raise ValueError(msg)
        return value

    @field_validator("clip_pins")
    @classmethod
    def _clip_pins(cls, value: list[str]) -> list[str]:
        return _unique_pins(value, MAX_CLIP_PIN_CHARS)

    @field_validator("emoji_pins")
    @classmethod
    def _emoji_pins(cls, value: list[str]) -> list[str]:
        return _unique_pins(value, MAX_EMOJI_CHARS)

    @field_validator("vault")
    @classmethod
    def _vault(cls, value: str | None) -> str | None:
        """Accept only the keyboard's sealed blob: the server cannot open it."""
        if value is None:
            return None
        try:
            raw = base64.b64decode(value, validate=True)
        except (binascii.Error, ValueError) as exc:
            msg = "vault must be base64"
            raise ValueError(msg) from exc
        if not raw.startswith(VAULT_MAGIC):
            msg = "vault must be an encrypted keyboard vault"
            raise ValueError(msg)
        return value

    @field_validator("voice_print")
    @classmethod
    def _voice_print(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            raw = base64.b64decode(value, validate=True)
        except (binascii.Error, ValueError) as exc:
            msg = "voice_print must be base64"
            raise ValueError(msg) from exc
        if not raw or len(raw) % 4 or len(raw) > MAX_VOICE_PRINT_BYTES:
            msg = "voice_print must be float32 values"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _print_has_model(self) -> "KeyboardSyncFields":
        if self.voice_print is not None and not self.voice_model:
            msg = "voice_print needs voice_model"
            raise ValueError(msg)
        return self


class KeyboardSyncUpdate(KeyboardSyncFields):
    """
    A change: only the fields sent are stored; null clears the voice print.

    ``base_version`` is the ``version`` the client last read. When it is sent
    and the account has moved on, the write is refused with 409 so the client
    reads again and merges; when it is left out, the last writer wins.
    """

    base_version: int | None = Field(default=None, ge=0)


class KeyboardSyncState(KeyboardSyncFields):
    """
    What the account holds; ``updated_at`` is null when nothing was saved.

    ``version`` goes up by one on every stored write (0: nothing saved).
    """

    version: int = 0
    updated_at: datetime | None = None


class KeyboardSyncSchema(TenantUserEntitySchema):
    """One keyboard sync document per tenant/user."""

    clip_pins: list[str] = Field(default_factory=list)
    emoji_pins: list[str] = Field(default_factory=list)
    voice_print: str | None = None
    voice_model: str | None = None
    settings: dict[str, bool | int | str | list[str]] | None = None
    vault: str | None = None
    version: int = 0


MAX_DEVICE_INSTALLS = 20
MAX_DEVICE_VERSIONS = 30


class DeviceReport(BaseModel):
    """
    The phone and app a signed-in keyboard runs on (owner, 25 Dec 2026).

    No hardware number: Android gives apps no IMEI, so ``install_id`` is a
    random id of this installation.
    """

    install_id: str = Field(..., pattern=r"^[A-Za-z0-9-]{8,64}$")
    app_id: str = Field(..., max_length=100)
    version: str = Field(..., max_length=40)
    version_code: int = Field(default=0, ge=0)
    installer: str = Field(default="", max_length=100)
    manufacturer: str = Field(default="", max_length=60)
    model: str = Field(default="", max_length=60)
    android: str = Field(default="", max_length=20)
    sdk: int = Field(default=0, ge=0)
    locale: str = Field(default="", max_length=35)
    screen: str = Field(default="", max_length=30)
    ram_mb: int = Field(default=0, ge=0)
    abi: str = Field(default="", max_length=30)


class KeyboardDeviceSchema(DeviceReport, TenantUserEntitySchema):
    """One document per installation; ``versions`` is when each was first seen."""

    versions: list[dict[str, str]] = Field(default_factory=list)
