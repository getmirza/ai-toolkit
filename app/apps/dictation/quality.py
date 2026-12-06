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
from collections.abc import Callable
from typing import Annotated, Any, Literal, Union, get_args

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
            raise ValueError("stages must be unique")  # noqa: TRY003
        return value


QualityItem = Annotated[TypingSummary | VoiceSummary, Field(discriminator="kind")]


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

_VERSION_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){1,3}([-+][0-9A-Za-z.]{1,16})?$")
MAX_VERSION_LABELS = 64
_seen_versions: set[str] = set()


def version_label(value: str) -> str:
    """Return the version if it looks like one and the label cap allows it, else other."""
    if len(value) > 32 or not _VERSION_RE.fullmatch(value):
        return OTHER
    if value not in _seen_versions:
        if len(_seen_versions) >= MAX_VERSION_LABELS:
            return OTHER
        _seen_versions.add(value)
    return value


class _KeyboardCounter(Counter):
    """Counter whose app_version label is sanitised and capped (see version_label)."""

    def _key(self, values: dict[str, str]) -> tuple[str, ...]:
        if set(values) != set(self.label_names):
            raise ValueError(f"{self.name}: labels must be {self.label_names}")  # noqa: TRY003
        out = []
        for name in self.label_names:
            value = str(values[name])
            if name == "app_version":
                value = version_label(value)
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


def record_metrics(items: list[TypingSummary | VoiceSummary]) -> None:
    """Count accepted summaries. Only counters; no identity, no text."""
    for item in items:
        labels = {
            "platform": item.platform,
            "app_version": item.app_version,
            "keyboard": item.keyboard,
        }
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
            self._hits.clear()  # fail open for rate limiting rather than grow without bound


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
    {"platform", "app_version", "keyboard", "schema", "window_ms", "change_pct_bucket"}
    | set(TYPING_FIELDS)
)
ALLOWED_PAYLOAD_KEYS = frozenset(
    {
        "site_id",
        "type",
        "event_name",
        "properties",
        "anonymous_id",
        "hostname",
        "pathname",
        "user_agent",
    }
)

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


def rybbit_events(items: list[TypingSummary | VoiceSummary]) -> list[dict[str, Any]]:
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
        if isinstance(item, TypingSummary):
            props = {**base, **{f: getattr(item, f) for f in TYPING_FIELDS}}
            events.append(_event("typing_summary", item.id, item.keyboard, props))
            continue
        if item.change_pct_bucket is not None:
            base["change_pct_bucket"] = item.change_pct_bucket
        for stage in item.stages:
            events.append(_event(f"voice_{stage}", item.turn, item.keyboard, base))
    return [event for event in events if event is not None]


def _rybbit_configured() -> bool:
    return bool(
        Settings.rybbit_url and Settings.rybbit_api_key and Settings.rybbit_quality_site_id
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
    """Bounded asyncio queue drained by one background task. Never raises into requests."""

    def __init__(self, maxsize: int = QUEUE_MAX) -> None:
        """Create an idle forwarder; the worker starts on the first submit."""
        self._maxsize = maxsize
        self._queue: asyncio.Queue[dict[str, Any]] | None = None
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
        if self._queue is None:
            raise RuntimeError("forwarder queue missing")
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
                except Exception as exc:  # the body is never logged, only the failure kind
                    FORWARDS.inc(outcome="failed")
                    detail = (
                        f"status {exc.status}"
                        if isinstance(exc, RybbitError)
                        else type(exc).__name__
                    )
                    logger.warning(
                        "Rybbit keyboard quality forward failed: %s", detail
                    )
                finally:
                    queue.task_done()

    async def flush(self) -> None:
        """Wait until every queued event has been attempted (tests and shutdown)."""
        if self._queue is not None:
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
