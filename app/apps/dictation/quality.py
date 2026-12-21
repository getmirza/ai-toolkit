"""
Keyboard quality telemetry: schema, Prometheus counters, Rybbit forwarding.

Contract: keyboard/QUALITY_TELEMETRY.md in the Mirza workspace ("Schema v1",
"Never in telemetry", "Backend"). Summaries carry counters, durations and
bucketed numbers only. The request body is never logged or echoed back.
"""

import asyncio
import collections
import contextlib
import hashlib
import json
import logging
import re
import time
import unicodedata
from collections.abc import Callable
from typing import Annotated, Any, Literal, get_args

import httpx
from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.routing import APIRoute
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StringConstraints,
    ValidationInfo,
    field_validator,
)

from server.config import Settings
from utils.prom import OTHER, REGISTRY, Counter

logger = logging.getLogger(__name__)

MAX_ITEMS = 20
MAX_COUNT = 1_000_000
MAX_MS = 86_400_000  # one day
UUID_PATTERN = (
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)

Stage = Literal[
    "start",
    "result",
    "edit_enter",
    "back_to_typing",
    "insert",
    "insert_edited",
    "cancel",
    "end_unknown",
]
Bucket = Literal["0", "1-10", "11-30", "31-60", "61-100"]
SWIPE_EVENTS = ("attempts", "inserted", "accepted", "corrected", "deleted", "unknown")
PLATFORMS = ("android",)
KEYBOARDS = ("full", "voice")
STAGES = get_args(Stage)
BUCKETS = get_args(Bucket)

Count = Annotated[StrictInt, Field(ge=0, le=MAX_COUNT)]
Millis = Annotated[StrictInt, Field(ge=0, le=MAX_MS)]
Uuid = Annotated[str, StringConstraints(pattern=UUID_PATTERN)]


class _Summary(BaseModel):
    """Fields every summary carries (contract "Schema v1", common section)."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_version: Literal[1] = Field(alias="schema")
    id: Uuid
    platform: Literal["android"]
    keyboard: Literal["full", "voice"]
    app_version: str = Field(min_length=1, max_length=64)
    window_ms: Millis


class TypingSummary(_Summary):
    """One summary per input context (contract "kind = typing")."""

    kind: Literal["typing"]
    typed_chars: Count
    deleted_chars: Count
    active_ms: Millis
    long_pauses: Count
    swipe_chars: Count
    paste_chars: Count
    voice_chars: Count
    rewrites: Count
    rewrites_same_word: Count
    rewrites_same_word_known: StrictBool
    swipe_supported: StrictBool
    swipe_attempts: Count
    swipe_inserted: Count
    swipe_accepted: Count
    swipe_corrected: Count
    swipe_deleted: Count
    swipe_unknown: Count
    # Why a delete run began (what was done last) and slips fixed at once. Older apps leave them out: read as 0.
    del_after_letter: Count = 0
    del_after_space: Count = 0
    del_after_swipe: Count = 0
    del_after_suggest: Count = 0
    del_after_voice: Count = 0
    del_after_paste: Count = 0
    del_after_other: Count = 0
    quick_fixes: Count = 0
    suggest_picked: Count = 0


class VoiceSummary(_Summary):
    """One summary per dictation turn (contract "kind = voice")."""

    kind: Literal["voice"]
    turn: Uuid
    stages: list[Stage] = Field(min_length=1, max_length=8)
    change_pct_bucket: Bucket | None = None
    result_ms: Millis | None = None

    @field_validator("stages")
    @classmethod
    def _stages_unique(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError(_BAD_STAGES)
        return value


TRACE_MAX_EVENTS = 200
# Class letter, gap digit (0-5), and for the sized classes a size digit (1-4).
TRACE_EVENT_PATTERN = r"^(?:[LSBCK][0-5]|[TWXVDP][0-5][1-4])$"
TraceEvent = Annotated[str, StringConstraints(pattern=TRACE_EVENT_PATTERN)]
TRACE_CLASSES = ("L", "S", "B", "C", "K", "T", "W", "X", "V", "D", "P")
VOICE_AFTER_WINDOW_GAP = 4  # gap digit up to 4 means under 5 s
VOICE_AFTER_OUTCOMES = ("deleted", "continued", "idle")


class TraceSummary(_Summary):
    """One behaviour timeline: key classes and coarse gaps (contract "kind = trace")."""

    kind: Literal["trace"]
    events: list[TraceEvent] = Field(min_length=1, max_length=TRACE_MAX_EVENTS)


# --- Detailed trace (contract "kind = keytrace", schema 2) -------------------
# Sent only by a person who ticked the detail box. Key identity, where the finger
# landed, and correction episodes with scrubbed text. Never an order of taps. See
# docs/KEYBOARD_TRACE_V2_2026-12.md in the Mirza flow repo.

_BAD_KEY = "a key is one character or a known name"
_BAD_TEXT = "text must be scrubbed"
_BAD_TD = "td means no text"
_BAD_STAGES = "stages must be unique"
KEYTRACE_MAX_KEYS = 40
KEYTRACE_MAX_EPISODES = 10
KEYTRACE_TEXT_MAX = 120  # code points; the device sends at most 40 grapheme clusters
KEY_NAMES = ("space", "backspace", "enter", "tab", "shift", "mic", "other")
EPISODE_TYPES = (
    "substitution",
    "transposition",
    "omission",
    "extra",
    "same",
    "removed",
    "other",
    "unknown",
)
TRACE_LANGS = ("fa", "en", "ar", "other")
TRACE_FIELDS = ("text", "message", "web")
KEYTRACE_COUNTS = (
    "taps",
    "backspaces",
    "bs_bursts",
    "bs_burst_max",
    "missed_suspects",
    "slow_keys",
    "slow_max_ms",
    "suggest_accepted",
    "suggest_rejected",
    "voice_inserts",
    "episodes_total",
    "episodes_dropped",
    "extra_keys",
)
_URL_RE = re.compile(
    r"(?i)(https?|ftp|www)[:.]|://|"
    r"[a-z0-9\u0600-\u06ff-]+\.(com|ir|org|net|io|me|app|info|co|edu|gov|xyz|ly)\b"
)
_DIGIT_RE = re.compile(r"\d")


def text_is_scrubbed(value: str) -> bool:
    """Refuse text the device should have scrubbed (defence in depth)."""
    if not value or len(value) > KEYTRACE_TEXT_MAX:
        return False
    if _DIGIT_RE.search(value) or "@" in value or _URL_RE.search(value):
        return False
    return all(len(token) < 24 for token in value.split())


def _is_one_cluster(value: str) -> bool:
    """Return True for one user-perceived character (base, marks, joiners, ZWJ)."""
    if not value or len(value) > 12:
        return False
    if len(value) == 2 and all("\U0001f1e6" <= c <= "\U0001f1ff" for c in value):
        return True  # a flag
    after_joiner = False
    for index, char in enumerate(value):
        if index == 0:
            after_joiner = False
            continue
        joiner = char in ("\u200d", "\u200c", "\ufe0f")
        modifier = unicodedata.category(char).startswith("M") or (
            "\U0001f3fb" <= char <= "\U0001f3ff"
        )
        if not (joiner or modifier or after_joiner):
            return False
        after_joiner = char == "\u200d"
    return True


class KeyStat(BaseModel):
    """One key's totals in a period; offsets are percent of key size from centre."""

    model_config = ConfigDict(extra="forbid")

    k: Annotated[str, StringConstraints(min_length=1, max_length=16)]
    n: Count
    dx: Annotated[StrictInt, Field(ge=-150, le=150)]
    dy: Annotated[StrictInt, Field(ge=-150, le=150)]
    edge: Count
    out: Count
    bs: Count
    miss: Count
    gap: Millis

    @field_validator("k")
    @classmethod
    def _key_is_one_character_or_a_name(cls, value: str) -> str:
        if value in KEY_NAMES:
            return value
        if value.isspace() or _DIGIT_RE.search(value) or not _is_one_cluster(value):
            raise ValueError(_BAD_KEY)
        return value


class Episode(BaseModel):
    """A correction: w typed then deleted, f typed in its place (scrubbed)."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    w: str | None = None
    f: str | None = None
    deleted: Annotated[StrictInt, Field(ge=1, le=MAX_COUNT)] = Field(alias="del")
    cost: Count
    ov: Count
    ms: Annotated[StrictInt, Field(ge=0, le=60_000)]
    et: Literal[
        "substitution",
        "transposition",
        "omission",
        "extra",
        "same",
        "removed",
        "other",
        "unknown",
    ]
    td: StrictBool = False

    @field_validator("w", "f")
    @classmethod
    def _text_is_scrubbed(cls, value: str | None) -> str | None:
        if value is not None and not text_is_scrubbed(value):
            raise ValueError(_BAD_TEXT)
        return value

    @field_validator("td")
    @classmethod
    def _dropped_text_is_absent(cls, value: bool, info: ValidationInfo) -> bool:
        if value and (info.data.get("w") is not None or info.data.get("f") is not None):
            raise ValueError(_BAD_TD)
        return value


# Host app categories and allow-listed packages (mirror of HostApps.kt on the device).
HOST_PACKAGES: dict[str, frozenset[str]] = {
    "telegram": frozenset({
        "org.telegram.messenger", "org.telegram.messenger.web",
        "org.thunderdog.challegram", "org.telegram.plus",
    }),
    "bale": frozenset({"ir.nasim"}),
    "eitaa": frozenset({"ir.eitaa.messenger"}),
    "whatsapp": frozenset({"com.whatsapp", "com.whatsapp.w4b"}),
    "sms": frozenset({
        "com.google.android.apps.messaging", "com.samsung.android.messaging",
        "com.android.mms", "com.android.messaging",
    }),
    "browser": frozenset({
        "com.android.chrome", "org.mozilla.firefox", "org.mozilla.fenix",
        "com.sec.android.app.sbrowser", "com.opera.browser", "com.microsoft.emmx",
        "com.brave.browser", "com.kiwibrowser.browser",
        "com.google.android.googlequicksearchbox",
    }),
    "notes": frozenset({
        "com.google.android.keep", "com.samsung.android.app.notes",
        "com.microsoft.office.onenote", "md.obsidian", "notion.id",
        "com.google.android.apps.docs.editors.docs",
    }),
    "email": frozenset({
        "com.google.android.gm", "com.microsoft.office.outlook",
        "com.samsung.android.email.provider",
    }),
    "social": frozenset({
        "com.instagram.android", "com.twitter.android", "com.facebook.katana",
        "com.facebook.orca", "com.linkedin.android", "ir.resaneh1.iptv", "net.iGap",
    }),
    "mirza": frozenset({"app.getmirza.keyboard", "app.getmirza.qalam"}),
    "other": frozenset(),
}  # fmt: skip
HOST_CATEGORIES = tuple(sorted(HOST_PACKAGES))
_PKG_RE = re.compile(r"[a-z][a-z0-9_]*(\.[a-z0-9_]+){1,6}")
_MAKER_RE = re.compile(r"^[a-z0-9][a-z0-9 _.-]{0,23}$")
_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.+-]{0,39}$")
_OS_RE = re.compile(r"^[A-Za-z0-9.]{1,12}$")
_LOCALE_RE = re.compile(r"^[a-z]{2,3}(-[A-Za-z0-9]{2,8}){0,2}$")
_LANGS_RE = re.compile(r"^(ar|en|fa)(-(ar|en|fa)){0,2}$")
MAX_IMES = 8
# Settings allow-list (mirror of TraceEnvRules.SETTINGS): a set of words, a range,
# a bool or a pattern. Anything else is refused: no setting can carry text.
SETTING_WORDS: dict[str, frozenset[str]] = {
    "layout": frozenset({"persian_full", "persian_split"}),
    "theme": frozenset({"phone", "light", "dark"}),
    "digits": frozenset({"persian", "latin", "auto"}),
}
SETTING_RANGES: dict[str, tuple[int, int]] = {
    "key_font": (50, 200),
    "height": (50, 200),
    "vibrate_ms": (0, 500),
}
SETTING_FLAGS = (
    "dark", "number_row", "borders", "sound", "offline_model", "suggestions", "swipe",
)  # fmt: skip
SETTING_KEYS = (
    *SETTING_WORDS, *SETTING_RANGES, *SETTING_FLAGS, "langs",
)  # fmt: skip

_BAD_HOST = "package does not belong to the category"
_BAD_SETTING = "setting outside the allow-list"
_BAD_IME = "not a package id"
_BAD_UI = "not a UI action"

UI_ACTIONS = (
    "emoji_open", "emoji_tab", "emoji_scroll", "emoji_pick", "emoji_close",
    "lang_switch", "lang_sheet_open",
    "settings_open", "settings_change", "settings_leave",
    "voice_start", "voice_cancel", "voice_result", "voice_insert",
    "rewrite_apply", "rewrite_undo",
    "clip_open", "clip_paste", "clip_close",
    "hide_tap",
)  # fmt: skip
UI_SIGNALS = (
    "emoji_not_found", "emoji_closed_no_pick", "emoji_tab_hopping", "emoji_long_scroll",
    "lang_toggle_repeat", "settings_bounce", "settings_reopen",
    "voice_cancel", "voice_redo", "voice_edit_immediate", "rewrite_undo",
    "clip_open_no_paste", "hide_repeat",
    "abandon_emoji", "abandon_clip", "abandon_voice",
)  # fmt: skip
UI_TTF = ("emoji", "clip", "voice")
UI_MAX_TIMELINE = 40
_TIMELINE_RE = re.compile(r"^([a-z_]{3,20})@([0-9]{1,5})$")


class HostModel(BaseModel):
    """The host app: a category, and a package only for a known app."""

    model_config = ConfigDict(extra="forbid")

    cat: str
    pkg: str | None = None

    @field_validator("cat")
    @classmethod
    def _category_is_known(cls, value: str) -> str:
        if value not in HOST_PACKAGES:
            raise ValueError(_BAD_HOST)
        return value

    @field_validator("pkg")
    @classmethod
    def _package_is_in_its_category(
        cls, value: str | None, info: ValidationInfo
    ) -> str | None:
        if value is not None and value not in HOST_PACKAGES.get(
            info.data.get("cat", "other"), frozenset()
        ):
            raise ValueError(_BAD_HOST)
        return value


class EnvModel(BaseModel):
    """Phone and keyboard context; no identifier of the phone or the person."""

    model_config = ConfigDict(extra="forbid")

    maker: Annotated[str, StringConstraints(pattern=_MAKER_RE.pattern)]
    model: Annotated[str, StringConstraints(pattern=_MODEL_RE.pattern)]
    sdk: Annotated[StrictInt, Field(ge=1, le=99)]
    os: Annotated[str, StringConstraints(pattern=_OS_RE.pattern)]
    w: Annotated[StrictInt, Field(ge=0, le=5000)]
    h: Annotated[StrictInt, Field(ge=0, le=5000)]
    dpi: Annotated[StrictInt, Field(ge=0, le=1000)]
    locale: Annotated[str, StringConstraints(pattern=_LOCALE_RE.pattern)]
    build: Annotated[StrictInt, Field(ge=0, le=9_999_999)]
    set: dict[str, StrictBool | StrictInt | str] = Field(max_length=len(SETTING_KEYS))
    imes: list[Annotated[str, StringConstraints(max_length=100)]] = Field(
        max_length=MAX_IMES
    )

    @field_validator("set")
    @classmethod
    def _settings_are_on_the_allow_list(
        cls, value: dict[str, bool | int | str]
    ) -> dict[str, bool | int | str]:
        for key, item in value.items():
            if not _setting_ok(key, item):
                raise ValueError(_BAD_SETTING)
        return value

    @field_validator("imes")
    @classmethod
    def _imes_are_package_ids(cls, value: list[str]) -> list[str]:
        if not all(len(item) <= 60 and _PKG_RE.fullmatch(item) for item in value):
            raise ValueError(_BAD_IME)
        return value


def _setting_ok(key: str, value: object) -> bool:
    if key in SETTING_WORDS:
        return isinstance(value, str) and value in SETTING_WORDS[key]
    if key in SETTING_RANGES:
        low, high = SETTING_RANGES[key]
        return type(value) is int and low <= value <= high
    if key in SETTING_FLAGS:
        return type(value) is bool
    if key == "langs":
        return isinstance(value, str) and bool(_LANGS_RE.fullmatch(value))
    return False


class UiModel(BaseModel):
    """UI action names with seconds, struggle signals, time to result, friction."""

    model_config = ConfigDict(extra="forbid")

    tl: list[str] = Field(min_length=1, max_length=UI_MAX_TIMELINE)
    sig: dict[str, Annotated[StrictInt, Field(ge=1, le=1000)]]
    ttf: dict[str, Annotated[StrictInt, Field(ge=0, le=600_000)]]
    fr: Annotated[StrictInt, Field(ge=0, le=100)]

    @field_validator("tl")
    @classmethod
    def _timeline_is_actions_and_seconds(cls, value: list[str]) -> list[str]:
        for entry in value:
            match = _TIMELINE_RE.fullmatch(entry)
            if not match or match[1] not in UI_ACTIONS or int(match[2]) > 86_400:
                raise ValueError(_BAD_UI)
        return value

    @field_validator("sig")
    @classmethod
    def _signals_are_known(cls, value: dict[str, int]) -> dict[str, int]:
        if not set(value) <= set(UI_SIGNALS):
            raise ValueError(_BAD_UI)
        return value

    @field_validator("ttf")
    @classmethod
    def _ttf_features_are_known(cls, value: dict[str, int]) -> dict[str, int]:
        if not set(value) <= set(UI_TTF):
            raise ValueError(_BAD_UI)
        return value


class KeyTraceSummary(_Summary):
    """One detailed period (contract "kind = keytrace"); schema 2, opt-in only."""

    schema_version: Literal[2] = Field(alias="schema")
    kind: Literal["keytrace"]
    anon: Uuid
    lang: Literal["fa", "en", "ar", "other"]
    field: Literal["text", "message", "web"]
    taps: Count
    backspaces: Count
    bs_bursts: Count
    bs_burst_max: Count
    missed_suspects: Count
    slow_keys: Count
    slow_max_ms: Millis
    suggest_accepted: Count
    suggest_rejected: Count
    voice_inserts: Count
    episodes_total: Count
    episodes_dropped: Count
    extra_keys: Count
    keys: list[KeyStat] = Field(max_length=KEYTRACE_MAX_KEYS)
    episodes: list[Episode] = Field(max_length=KEYTRACE_MAX_EPISODES)
    # Context (optional: a device that predates it sends none).
    host: HostModel | None = None
    env: EnvModel | None = None
    ui: UiModel | None = None


QualityItem = Annotated[
    TypingSummary | VoiceSummary | TraceSummary | KeyTraceSummary,
    Field(discriminator="kind"),
]


class QualityBatch(BaseModel):
    """Request body of POST /dictation/quality."""

    model_config = ConfigDict(extra="forbid")

    items: list[QualityItem] = Field(min_length=1, max_length=MAX_ITEMS)


class NoEchoRoute(APIRoute):
    """Route whose 422 response and log line carry no submitted values."""

    def get_route_handler(self) -> Callable[[Request], Any]:
        """Wrap the route so a validation failure becomes a value-free 422."""
        handler = super().get_route_handler()

        async def no_echo_handler(request: Request) -> Response:
            try:
                return await handler(request)
            except RequestValidationError as exc:
                logger.info(
                    "Keyboard quality batch rejected: %d validation errors",
                    len(exc.errors()),
                )
                return JSONResponse(
                    status_code=422,
                    content={"detail": "invalid keyboard quality batch"},
                )

        return no_echo_handler


# --- Prometheus -------------------------------------------------------------

_VERSION_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){1,3}(-[0-9A-Za-z.]{1,16}){0,2}$")
MAX_VERSION_LABELS = 64
_seen_versions: set[str] = set()


def version_label(value: str) -> str:
    """Return the version if well formed and under the label cap, else other."""
    if len(value) > 32 or not _VERSION_RE.fullmatch(value):
        return OTHER
    if value not in _seen_versions:
        if len(_seen_versions) >= MAX_VERSION_LABELS:
            return OTHER
        _seen_versions.add(value)
    return value


MAX_DEVICE_LABELS = 64
_seen_devices: set[str] = set()


def device_label(value: str) -> str:
    """Return the phone model if well formed and under the label cap, else other."""
    if not _MODEL_RE.fullmatch(value):
        return OTHER
    if value not in _seen_devices:
        if len(_seen_devices) >= MAX_DEVICE_LABELS:
            return OTHER
        _seen_devices.add(value)
    return value


class UnknownLabelError(ValueError):
    """A metric was called with labels it does not declare."""


class _KeyboardCounter(Counter):
    """Counter whose app_version label is sanitised and capped (see version_label)."""

    def _key(self, values: dict[str, str]) -> tuple[str, ...]:
        if set(values) != set(self.label_names):
            raise UnknownLabelError(self.name)
        out = []
        for name in self.label_names:
            value = str(values[name])
            if name == "app_version":
                value = version_label(value)
            elif name == "device":
                value = device_label(value)
            elif value not in self._allowed[name]:
                value = OTHER
            out.append(value)
        return tuple(out)


_BASE_LABELS: dict[str, tuple[str, ...]] = {
    "platform": PLATFORMS,
    "app_version": (),
    "keyboard": KEYBOARDS,
}


def _counter(name: str, doc: str, **extra: tuple[str, ...]) -> _KeyboardCounter:
    """Register a keyboard counter labelled by platform, app_version, keyboard."""
    return REGISTRY.register(_KeyboardCounter(name, doc, {**_BASE_LABELS, **extra}))


TYPED_CHARS = _counter(
    "mirza_toolkit_keyboard_typed_chars_total", "Characters typed by hand."
)
DELETED_CHARS = _counter(
    "mirza_toolkit_keyboard_deleted_chars_total", "Characters deleted by the keyboard."
)
ACTIVE_MS = _counter(
    "mirza_toolkit_keyboard_active_ms_total", "Milliseconds of active typing."
)
LONG_PAUSES = _counter(
    "mirza_toolkit_keyboard_long_pauses_total", "Pauses longer than 2 s while typing."
)
INSERTED_CHARS = _counter(
    "mirza_toolkit_keyboard_inserted_chars_total",
    "Characters inserted by swipe, paste or dictation.",
    source=("swipe", "paste", "voice"),
)
SWIPE_EVENTS_TOTAL = _counter(
    "mirza_toolkit_keyboard_swipe_total",
    "Swipe outcomes (full keyboard only).",
    event=SWIPE_EVENTS,
)
DELETE_CAUSES = ("letter", "space", "swipe", "suggest", "voice", "paste", "other")
DELETE_CAUSE_TOTAL = _counter(
    "mirza_toolkit_keyboard_delete_cause_total",
    "Delete runs by what the person did just before (full and voice keyboards).",
    cause=DELETE_CAUSES,
)
TYPING_EVENTS = ("quick_fix", "suggest_picked")
TYPING_EVENT_TOTAL = _counter(
    "mirza_toolkit_keyboard_typing_event_total",
    "Quick one-letter fixes and suggestion picks (context of corrections).",
    event=TYPING_EVENTS,
)
VOICE_STAGES = _counter(
    "mirza_toolkit_keyboard_voice_stage_total",
    "Dictation turns that reached each stage.",
    stage=STAGES,
)
CHANGE_BUCKETS = _counter(
    "mirza_toolkit_keyboard_change_bucket_total",
    "Edit distance of inserted dictation text, as a percent bucket.",
    bucket=BUCKETS,
)
TRACE_EVENTS_TOTAL = _counter(
    "mirza_toolkit_keyboard_trace_events_total",
    "Behaviour events by key class (no key identity).",
    event_class=TRACE_CLASSES,
)
VOICE_AFTER = _counter(
    "mirza_toolkit_keyboard_voice_after_total",
    "What followed a dictation insert: deleted, continued or idle (within 5 s).",
    outcome=VOICE_AFTER_OUTCOMES,
)
KEYTRACE_TOTAL = _counter(
    "mirza_toolkit_keyboard_keytrace_total",
    "Detailed trace items accepted (opt-in only).",
)
KEYTRACE_PROBLEMS = _counter(
    "mirza_toolkit_keyboard_keytrace_problem_total",
    "Typing problems in detailed traces: bursts, missed keys, slow keys, extra keys.",
    problem=("bs_burst", "missed_key", "slow_key", "extra_key"),
)
KEYTRACE_EPISODES = _counter(
    "mirza_toolkit_keyboard_keytrace_episode_total",
    "Correction episodes by kind of slip.",
    edit_type=EPISODE_TYPES,
)
KEYTRACE_STRUGGLE = _counter(
    "mirza_toolkit_keyboard_struggle_total",
    "Struggle signals in detailed traces (opt-in only).",
    signal=UI_SIGNALS,
)
KEYTRACE_STRUGGLE_HOST = _counter(
    "mirza_toolkit_keyboard_struggle_host_total",
    "Struggle signals by host app category.",
    signal=UI_SIGNALS,
    host=HOST_CATEGORIES,
)
KEYTRACE_STRUGGLE_DEVICE = _counter(
    "mirza_toolkit_keyboard_struggle_device_total",
    "Struggle signals by phone model (capped label).",
    signal=UI_SIGNALS,
    device=(),
)
KEYTRACE_HOST_TOTAL = _counter(
    "mirza_toolkit_keyboard_keytrace_host_total",
    "Detailed trace items by host app category (the rate's denominator).",
    host=HOST_CATEGORIES,
)
KEYTRACE_DEVICE_TOTAL = _counter(
    "mirza_toolkit_keyboard_keytrace_device_total",
    "Detailed trace items by phone model (the rate's denominator).",
    device=(),
)
KEYTRACE_FRICTION = _counter(
    "mirza_toolkit_keyboard_friction_total",
    "Sum of the per-session friction scores (0 to 100 each).",
)
BATCHES = REGISTRY.register(
    Counter(
        "mirza_toolkit_keyboard_quality_batches_total",
        "Keyboard quality batches by outcome.",
        {"outcome": ("accepted", "disabled", "rate_limited")},
    )
)
FORWARDS = REGISTRY.register(
    Counter(
        "mirza_toolkit_keyboard_rybbit_forwards_total",
        "Keyboard quality events sent to Rybbit by outcome.",
        {"outcome": ("sent", "failed", "dropped", "skipped")},
    )
)


def voice_after_outcomes(events: list[str]) -> list[str]:
    """For each V event, decide what came next (contract "kind = trace")."""
    outcomes: list[str] = []
    for index, event in enumerate(events):
        if event[0] != "V":
            continue
        nxt = events[index + 1] if index + 1 < len(events) else None
        if nxt is None or int(nxt[1]) > VOICE_AFTER_WINDOW_GAP:
            outcomes.append("idle")
        elif nxt[0] in ("B", "D"):
            outcomes.append("deleted")
        else:
            outcomes.append("continued")
    return outcomes


AnySummary = TypingSummary | VoiceSummary | TraceSummary | KeyTraceSummary


def _record_keytrace(item: KeyTraceSummary, labels: dict[str, str]) -> None:
    KEYTRACE_TOTAL.inc(**labels)
    KEYTRACE_PROBLEMS.inc(item.bs_bursts, problem="bs_burst", **labels)
    KEYTRACE_PROBLEMS.inc(item.missed_suspects, problem="missed_key", **labels)
    KEYTRACE_PROBLEMS.inc(item.slow_keys, problem="slow_key", **labels)
    KEYTRACE_PROBLEMS.inc(item.extra_keys, problem="extra_key", **labels)
    for episode in item.episodes:
        KEYTRACE_EPISODES.inc(edit_type=episode.et, **labels)
    host = item.host.cat if item.host else OTHER
    device = item.env.model if item.env else OTHER
    # Host and device multiply the series count: drop the version from them.
    coarse = {**labels, "app_version": OTHER}
    KEYTRACE_HOST_TOTAL.inc(host=host, **coarse)
    KEYTRACE_DEVICE_TOTAL.inc(device=device, **coarse)
    if item.ui:
        KEYTRACE_FRICTION.inc(item.ui.fr, **labels)
        for signal, count in item.ui.sig.items():
            KEYTRACE_STRUGGLE.inc(count, signal=signal, **labels)
            KEYTRACE_STRUGGLE_HOST.inc(count, signal=signal, host=host, **coarse)
            KEYTRACE_STRUGGLE_DEVICE.inc(count, signal=signal, device=device, **coarse)


def record_metrics(items: list[AnySummary]) -> None:
    """Count accepted summaries. Only counters; no identity, no text."""
    for item in items:
        labels = {
            "platform": item.platform,
            "app_version": item.app_version,
            "keyboard": item.keyboard,
        }
        if isinstance(item, KeyTraceSummary):
            _record_keytrace(item, labels)
            continue
        if isinstance(item, TraceSummary):
            for event in item.events:
                TRACE_EVENTS_TOTAL.inc(event_class=event[0], **labels)
            for outcome in voice_after_outcomes(item.events):
                VOICE_AFTER.inc(outcome=outcome, **labels)
            continue
        if isinstance(item, TypingSummary):
            TYPED_CHARS.inc(item.typed_chars, **labels)
            DELETED_CHARS.inc(item.deleted_chars, **labels)
            ACTIVE_MS.inc(item.active_ms, **labels)
            LONG_PAUSES.inc(item.long_pauses, **labels)
            INSERTED_CHARS.inc(item.swipe_chars, source="swipe", **labels)
            INSERTED_CHARS.inc(item.paste_chars, source="paste", **labels)
            INSERTED_CHARS.inc(item.voice_chars, source="voice", **labels)
            for event in SWIPE_EVENTS:
                count = getattr(item, f"swipe_{event}")
                SWIPE_EVENTS_TOTAL.inc(count, event=event, **labels)
            for cause in DELETE_CAUSES:
                DELETE_CAUSE_TOTAL.inc(getattr(item, f"del_after_{cause}"), cause=cause, **labels)
            TYPING_EVENT_TOTAL.inc(item.quick_fixes, event="quick_fix", **labels)
            TYPING_EVENT_TOTAL.inc(
                item.suggest_picked, event="suggest_picked", **labels
            )
            continue
        for stage in item.stages:
            VOICE_STAGES.inc(stage=stage, **labels)
        if item.change_pct_bucket is not None:
            CHANGE_BUCKETS.inc(bucket=item.change_pct_bucket, **labels)


# --- Dedupe and rate limit (in memory, per process) -------------------------

DEDUPE_TTL_S = 24 * 3600
DEDUPE_MAX = 50_000


class Dedupe:
    """Remember summary ids for DEDUPE_TTL_S, bounded to DEDUPE_MAX entries."""

    def __init__(
        self,
        ttl: float = DEDUPE_TTL_S,
        max_size: int = DEDUPE_MAX,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Set the TTL, size bound and clock (tests inject a fake clock)."""
        self._ttl = ttl
        self._max = max_size
        self._clock = clock
        self._seen: collections.OrderedDict[str, float] = collections.OrderedDict()

    def first_time(self, key: str) -> bool:
        """Return True the first time a key is seen within the TTL."""
        now = self._clock()
        while self._seen:
            oldest_at = next(iter(self._seen.values()))
            if now - oldest_at < self._ttl:
                break
            self._seen.popitem(last=False)
        if key in self._seen:
            return False
        self._seen[key] = now
        while len(self._seen) > self._max:
            self._seen.popitem(last=False)
        return True


RATE_LIMIT = 30  # batches per user per window
RATE_WINDOW_S = 60.0
RATE_MAX_KEYS = 10_000


class RateLimiter:
    """Sliding-window limit per user. Keys are SHA-256 digests, kept in memory only."""

    def __init__(
        self,
        limit: int = RATE_LIMIT,
        window: float = RATE_WINDOW_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Set the per-window limit and clock (tests inject a fake clock)."""
        self._limit = limit
        self._window = window
        self._clock = clock
        self._hits: dict[str, collections.deque[float]] = {}

    def allow(self, user_id: str) -> bool:
        """Record a batch for this user; False when the window is full."""
        now = self._clock()
        key = hashlib.sha256(user_id.encode()).hexdigest()
        if key not in self._hits and len(self._hits) >= RATE_MAX_KEYS:
            self._prune(now)
        hits = self._hits.setdefault(key, collections.deque())
        while hits and now - hits[0] >= self._window:
            hits.popleft()
        if len(hits) >= self._limit:
            return False
        hits.append(now)
        return True

    def _prune(self, now: float) -> None:
        for key in [
            k for k, h in self._hits.items() if not h or now - h[-1] >= self._window
        ]:
            del self._hits[key]
        if len(self._hits) >= RATE_MAX_KEYS:
            self._hits.clear()  # fail open rather than grow without bound


# --- Rybbit ----------------------------------------------------------------

RYBBIT_HOSTNAME = "keyboard.mirza"
RYBBIT_USER_AGENT = "mirza-keyboard"
RYBBIT_TIMEOUT_S = 5.0
RYBBIT_PROPERTY_LIMIT = 2048
QUEUE_MAX = 1000
_BASE_FIELDS = frozenset(_Summary.model_fields)
TYPING_FIELDS = tuple(
    name for name in TypingSummary.model_fields if name not in _BASE_FIELDS | {"kind"}
)
ALLOWED_PROPERTY_KEYS = frozenset(
    {
        "platform",
        "app_version",
        "keyboard",
        "schema",
        "window_ms",
        "change_pct_bucket",
        "events",
        # Detailed trace events (stable names, see the design doc, section d).
        "lang",
        "field",
        "key",
        "n",
        "dx",
        "dy",
        "edge",
        "out",
        "bs",
        "miss",
        "gap",
        "wrong",
        "fixed",
        "deleted",
        "cost",
        "overdelete",
        "ms",
        "edit_type",
        "text_dropped",
        "count",
        "max",
        "max_ms",
        # Context and struggle (design doc, sections h to j).
        "host",
        "host_pkg",
        "device_maker",
        "device_model",
        "sdk",
        "os",
        "screen_w",
        "screen_h",
        "dpi",
        "locale",
        "build",
        "imes",
        "friction",
        "signal",
        "feature",
        "story",
        "actions",
        "ms_to_result",
    }
    | {f"set_{key}" for key in SETTING_KEYS}
    | set(TYPING_FIELDS)
    | set(KEYTRACE_COUNTS)
)
ALLOWED_PAYLOAD_KEYS = frozenset({
    "site_id",
    "type",
    "event_name",
    "properties",
    "anonymous_id",
    "hostname",
    "pathname",
    "user_agent",
})

# Tests replace this with an httpx mock transport.
TRANSPORT: httpx.AsyncBaseTransport | None = None


class RybbitError(Exception):
    """Rybbit answered with a non-2xx status (only the status is kept)."""

    def __init__(self, status: int) -> None:
        """Keep the HTTP status only, never the response body."""
        super().__init__(f"status {status}")
        self.status = status


def _event(
    name: str, anonymous_id: str, keyboard: str, props: dict[str, Any]
) -> dict[str, Any] | None:
    if not set(props) <= ALLOWED_PROPERTY_KEYS:
        FORWARDS.inc(outcome="dropped")
        return None
    properties = json.dumps(props, separators=(",", ":"), sort_keys=True)
    if len(properties) > RYBBIT_PROPERTY_LIMIT:
        FORWARDS.inc(outcome="dropped")
        return None
    return {
        "type": "custom_event",
        "event_name": name,
        "anonymous_id": anonymous_id,
        "properties": properties,
        "hostname": RYBBIT_HOSTNAME,
        "pathname": f"/keyboard/{keyboard}",
        "user_agent": RYBBIT_USER_AGENT,
    }


def _env_properties(env: EnvModel) -> dict[str, Any]:
    props: dict[str, Any] = {
        "device_maker": env.maker,
        "os": env.os,
        "screen_w": env.w,
        "screen_h": env.h,
        "dpi": env.dpi,
        "locale": env.locale,
        "build": env.build,
        "imes": ",".join(env.imes),
    }
    props.update({f"set_{key}": value for key, value in env.set.items()})
    return props


# A feature's funnel: the action that opens it and the action that means it worked.
FEATURE_STEPS: dict[str, tuple[str, str]] = {
    "emoji": ("emoji_open", "emoji_pick"),
    "clip": ("clip_open", "clip_paste"),
    "voice": ("voice_start", "voice_insert"),
    "settings": ("settings_open", "settings_change"),
}


def _ui_events(
    item: KeyTraceSummary, scope: dict[str, Any]
) -> list[dict[str, Any] | None]:
    """Session story, struggle signals, funnel steps and time to result of one item."""
    ui = item.ui
    assert ui is not None  # ruff: ignore[assert]
    kb = item.keyboard
    anon = item.anon
    names = [entry.split("@")[0] for entry in ui.tl]
    events: list[dict[str, Any] | None] = [
        _event(
            "kb_session_story",
            anon,
            kb,
            {
                **scope,
                "story": ",".join(ui.tl),
                "actions": len(ui.tl),
                "friction": ui.fr,
            },
        )
    ]
    events.extend(
        _event(
            "kb_struggle",
            anon,
            kb,
            {**scope, "signal": signal, "count": count, "friction": ui.fr},
        )
        for signal, count in ui.sig.items()
    )
    for feature, (opens, done) in FEATURE_STEPS.items():
        if opens in names:
            events.append(
                _event("kb_feature_open", anon, kb, {**scope, "feature": feature})
            )
        if done in names:
            events.append(
                _event("kb_feature_done", anon, kb, {**scope, "feature": feature})
            )
    events.extend(
        _event(
            "kb_feature_time",
            anon,
            kb,
            {**scope, "feature": feature, "ms_to_result": ms},
        )
        for feature, ms in ui.ttf.items()
    )
    return events


def _keytrace_events(
    item: KeyTraceSummary, base: dict[str, Any]
) -> list[dict[str, Any] | None]:
    """Map one detailed trace to readable Rybbit events (anonymous id = random id)."""
    kb = item.keyboard
    anon = item.anon
    scope = {**base, "lang": item.lang, "field": item.field}
    if item.host:
        scope["host"] = item.host.cat
        if item.host.pkg:
            scope["host_pkg"] = item.host.pkg
    if item.env:
        scope["device_model"] = item.env.model
        scope["sdk"] = item.env.sdk
    events: list[dict[str, Any] | None] = [
        _event(
            "kb_trace_summary",
            anon,
            kb,
            {**scope, **{name: getattr(item, name) for name in KEYTRACE_COUNTS}},
        )
    ]
    if item.env:
        events.append(
            _event("kb_env", anon, kb, {**scope, **_env_properties(item.env)})
        )
    if item.ui:
        events.extend(_ui_events(item, scope))
    events.extend(
        _event(
            "kb_key_stats",
            anon,
            kb,
            {
                **scope,
                "key": key.k,
                "n": key.n,
                "dx": key.dx,
                "dy": key.dy,
                "edge": key.edge,
                "out": key.out,
                "bs": key.bs,
                "miss": key.miss,
                "gap": key.gap,
            },
        )
        for key in item.keys
    )
    for episode in item.episodes:
        props: dict[str, Any] = {
            **scope,
            "deleted": episode.deleted,
            "cost": episode.cost,
            "overdelete": episode.ov,
            "ms": episode.ms,
            "edit_type": episode.et,
            "text_dropped": episode.td,
        }
        if episode.w is not None:
            props["wrong"] = episode.w
        if episode.f is not None:
            props["fixed"] = episode.f
        events.append(_event("kb_correction", anon, kb, props))
    problems = (
        ("kb_problem_backspace_burst", item.bs_bursts, {"max": item.bs_burst_max}),
        ("kb_problem_missed_key", item.missed_suspects, {}),
        ("kb_problem_slow_key", item.slow_keys, {"max_ms": item.slow_max_ms}),
    )
    events.extend(
        _event(name, anon, kb, {**scope, "count": count, **extra})
        for name, count, extra in problems
        if count > 0
    )
    return events


def rybbit_events(
    items: list[AnySummary],
) -> list[dict[str, Any]]:
    """Map accepted summaries to Rybbit custom events (contract: "Backend")."""
    events: list[dict[str, Any] | None] = []
    for item in items:  # one Rybbit event per voice stage, one per typing summary
        base: dict[str, Any] = {
            "platform": item.platform,
            "app_version": version_label(item.app_version),
            "keyboard": item.keyboard,
            "schema": item.schema_version,
            "window_ms": item.window_ms,
        }
        if isinstance(item, KeyTraceSummary):
            events.extend(_keytrace_events(item, base))
            continue
        if isinstance(item, TraceSummary):
            props = {**base, "events": ",".join(item.events)}
            events.append(_event("typing_trace", item.id, item.keyboard, props))
            continue
        if isinstance(item, TypingSummary):
            props = {**base, **{f: getattr(item, f) for f in TYPING_FIELDS}}
            events.append(_event("typing_summary", item.id, item.keyboard, props))
            continue
        if item.change_pct_bucket is not None:
            base["change_pct_bucket"] = item.change_pct_bucket
        events.extend(
            _event(f"voice_{stage}", item.turn, item.keyboard, base)
            for stage in item.stages
        )
    return [event for event in events if event is not None]


def _rybbit_configured() -> bool:
    return bool(
        Settings.rybbit_url
        and Settings.rybbit_api_key
        and Settings.rybbit_quality_site_id
    )


async def _send(client: httpx.AsyncClient, event: dict[str, Any]) -> None:
    payload = {"site_id": Settings.rybbit_quality_site_id, **event}
    response = await client.post(
        f"{Settings.rybbit_url.rstrip('/')}/api/track",
        json=payload,
        headers={"Authorization": f"Bearer {Settings.rybbit_api_key}"},
    )
    if response.status_code >= 300:
        raise RybbitError(response.status_code)


class Forwarder:
    """Bounded asyncio queue drained by one background task; never raises."""

    def __init__(self, maxsize: int = QUEUE_MAX) -> None:
        """Create an idle forwarder; the worker starts on the first submit."""
        self._maxsize = maxsize
        self._queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize)
        self._task: asyncio.Task[None] | None = None

    def submit(self, events: list[dict[str, Any]]) -> None:
        """Queue events for Rybbit; never raises and never waits."""
        if not events:
            return
        if not _rybbit_configured():
            FORWARDS.inc(len(events), outcome="skipped")
            return
        try:
            queue = self._ensure_worker()
        except RuntimeError:  # no running loop
            FORWARDS.inc(len(events), outcome="dropped")
            return
        for event in events:
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                FORWARDS.inc(outcome="dropped")

    def _ensure_worker(self) -> asyncio.Queue[dict[str, Any]]:
        loop = asyncio.get_running_loop()
        if self._task is None or self._task.done() or self._task.get_loop() is not loop:
            self._queue = asyncio.Queue(self._maxsize)
            self._task = loop.create_task(self._run(self._queue))
        return self._queue

    async def _run(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        """Drain the queue, one POST per event; failures are counted and logged."""
        async with httpx.AsyncClient(
            timeout=RYBBIT_TIMEOUT_S, transport=TRANSPORT
        ) as client:
            while True:
                event = await queue.get()
                try:
                    await _send(client, event)
                    FORWARDS.inc(outcome="sent")
                except (
                    Exception
                ) as exc:  # the body is never logged, only the failure kind
                    FORWARDS.inc(outcome="failed")
                    detail = (
                        f"status {exc.status}"
                        if isinstance(exc, RybbitError)
                        else type(exc).__name__
                    )
                    logger.warning("Rybbit keyboard quality forward failed: %s", detail)
                finally:
                    queue.task_done()

    async def flush(self) -> None:
        """Wait until every queued event has been attempted (tests and shutdown)."""
        await self._queue.join()

    async def aclose(self) -> None:
        """Stop the background worker (tests and shutdown)."""
        task = self._task
        same_loop = task is not None and task.get_loop() is asyncio.get_running_loop()
        if task is not None and not task.done() and same_loop:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


FORWARDER = Forwarder()
DEDUPE = Dedupe()
RATE_LIMITER = RateLimiter()
