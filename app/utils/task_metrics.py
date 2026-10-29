"""
Task timing for ai-toolkit: queue, provider, process and webhook delivery.

Hooked into ``StoredTaskMixin.save_and_emit`` / ``emit_signals`` (see
``utils/stored_task.py``), so it sees every task type that mixes it in and
reports status through ``update_and_emit`` / ``save_and_emit``. A task type
that changes status with a bare ``save()`` is not seen until its next emit; the
gap shows up as ``mirza_toolkit_task_timeline_gaps_total{reason="no_start_mark"}``.

Stage meanings (all seconds)
  * queue: task row created -> first ``processing``/``init`` mark.
  * provider: external provider job registered (``mark_started(provider=...)``)
    -> terminal. Only transcribe calls it today.
  * process: first start mark -> terminal status.
  * webhook_delivery: time the terminal webhook POST took (bot answered or not).

Clocks: ``process``/``provider`` use ``time.monotonic()`` when this process saw
the start mark, else the stored UTC timestamps (restart, other worker).
Queue spans two moments written by different code paths, so it uses UTC.

The persistent record is ``task.task_timeline`` (UTC ISO strings, task uid,
trace ID and attempt). Terminal status is recorded once per task; a second
terminal emit increments ``duplicate_terminal_total`` and changes nothing.
No prompt, URL, token or user text is stored or labelled.
"""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from utils.prom import REGISTRY, Counter, Histogram

logger = logging.getLogger(__name__)

TASK_TYPES_BY_CLASS = {
    "OcrTask": "ocr",
    "TranscribeTask": "transcribe",
    "YoutubeTranscriptTask": "youtube",
    "WebpageTask": "webpage",
    "PrompticTask": "promptic",
    "TranslateTask": "translate",
    "ConversionTask": "convert",
    "TextToSpeechTask": "tts",
    "ImaginationTask": "imagination",
    "VoiceMorphTask": "voicemorph",
    "VideoGenTask": "videogen",
    "WebSearchTask": "websearch",
}
TASK_TYPES = tuple(TASK_TYPES_BY_CLASS.values())
STAGES = ("queue", "provider", "process", "webhook_delivery")
OUTCOMES = ("completed", "failed", "ok", "error")
_TERMINAL = {"done": "completed", "completed": "completed", "error": "failed"}
_STARTED = {"processing", "init"}
_MONO_LIMIT = 10_000

STAGE_SECONDS = REGISTRY.register(
    Histogram(
        "mirza_toolkit_task_stage_seconds",
        "Toolkit task stage duration.",
        {"task_type": TASK_TYPES, "stage": STAGES, "outcome": OUTCOMES},
    )
)
TERMINAL_TOTAL = REGISTRY.register(
    Counter(
        "mirza_toolkit_task_terminal_total",
        "Terminal task statuses, counted once per task.",
        {"task_type": TASK_TYPES, "outcome": ("completed", "failed")},
    )
)
DUPLICATE_TERMINAL_TOTAL = REGISTRY.register(
    Counter(
        "mirza_toolkit_task_duplicate_terminal_total",
        "Terminal emits ignored because the task already had one.",
        {"task_type": TASK_TYPES},
    )
)
WEBHOOK_TOTAL = REGISTRY.register(
    Counter(
        "mirza_toolkit_task_webhook_total",
        "Terminal webhook attempts; none means no webhook URL was configured.",
        {"task_type": TASK_TYPES, "outcome": ("ok", "error", "none")},
    )
)
GAPS_TOTAL = REGISTRY.register(
    Counter(
        "mirza_toolkit_task_timeline_gaps_total",
        "Measurements skipped for lack of data.",
        {"reason": ("no_start_mark", "unknown_task_type", "bad_timestamp")},
    )
)

# uid -> (kind -> monotonic start). Process-local; bounded.
_mono: OrderedDict[str, dict[str, float]] = OrderedDict()


def _now() -> datetime:
    return datetime.now(UTC)


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat()


def _parse(value: object) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def task_type_of(task: object) -> str:
    """Return the bounded task type label for a task document."""
    name = type(task).__name__
    if name not in TASK_TYPES_BY_CLASS:
        GAPS_TOTAL.inc(reason="unknown_task_type")
    return TASK_TYPES_BY_CLASS.get(name, "other")


def _status(task: Any) -> str:
    value = getattr(task, "task_status", None)
    return str(getattr(value, "value", value) or "")


def _remember(uid: str, kind: str) -> None:
    _mono.setdefault(uid, {})[kind] = time.monotonic()
    _mono.move_to_end(uid)
    while len(_mono) > _MONO_LIMIT:
        _mono.popitem(last=False)


def _span(uid: str, kind: str, timeline: Mapping[str, str], key: str, end: datetime) -> float | None:
    """Seconds since ``kind`` started: monotonic if seen here, else UTC."""
    started = _mono.get(uid, {}).get(kind)
    if started is not None:
        return time.monotonic() - started
    begun = _parse(timeline.get(key))
    if begun is None:
        return None
    return max(0.0, (end - begun).total_seconds())


def _base(task: Any) -> dict[str, str]:
    timeline = dict(getattr(task, "task_timeline", None) or {})
    if "created_utc" in timeline:
        return timeline
    meta = getattr(task, "meta_data", None) or {}
    attempt = meta.get("task_attempt")
    created = _parse(getattr(task, "created_at", None)) or _now()
    timeline.update(
        task_uid=str(getattr(task, "uid", "")),
        trace_id=str(meta.get("trace_id") or ""),
        attempt=str(attempt if isinstance(attempt, int) and attempt > 0 else 1),
        created_utc=_iso(created),
    )
    if meta.get("task_uid"):  # chained task: the parent's uid travels in meta
        timeline["parent_task_uid"] = str(meta["task_uid"])
    return timeline


def mark_started(task: Any, *, provider: str | None = None) -> None:
    """
    Stamp the start of processing (and of a provider job) in memory.

    Call right before the ``save()`` that persists the status change.
    """
    uid = str(getattr(task, "uid", ""))
    timeline = _base(task)
    now = _now()
    if "started_utc" not in timeline:
        timeline["started_utc"] = _iso(now)
        _remember(uid, "process")
        _observe_queue(task, timeline, now)
    if provider and "provider_started_utc" not in timeline:
        timeline["provider_started_utc"] = _iso(now)
        _remember(uid, "provider")
    task.task_timeline = timeline


def _observe_queue(task: Any, timeline: Mapping[str, str], now: datetime) -> None:
    created = _parse(timeline.get("created_utc"))
    if created is None:
        GAPS_TOTAL.inc(reason="bad_timestamp")
        return
    STAGE_SECONDS.observe(
        max(0.0, (now - created).total_seconds()),
        task_type=task_type_of(task), stage="queue", outcome="ok",
    )  # fmt: skip


def on_transition(task: Any) -> None:
    """
    Record timeline + metrics for the task's current status; never raises.

    Called before the task is saved so the timeline is persisted with it.
    """
    try:
        _record(task)
    except Exception:
        logger.warning("task metrics failed", exc_info=True)


def _event(task: object, step: str, **fields: object) -> None:
    """Add one step of this task to its request's event log (never raises)."""
    try:
        from apps.trace.services import emit

        meta = getattr(task, "meta_data", None) or {}
        refs = [f"task:{getattr(task, 'uid', '')}"]
        if meta.get("task_uid"):  # chained task: the parent task
            refs.append(f"task:{meta['task_uid']}")
        emit(
            f"{task_type_of(task)}.{step}",
            trace_id=meta.get("trace_id"),
            parent_trace_id=meta.get("parent_trace_id"),
            client=meta.get("client"),
            refs=refs,
            **fields,
        )
    except Exception:
        logger.warning("task event failed", exc_info=True)


def _failure_note(task: object) -> str | None:
    """Short, scrubbed reason for a failed task (no user text is stored there)."""
    report = getattr(task, "task_report", None)
    if not report:
        return None
    from utils.secret_scrub import scrub_text

    return scrub_text(str(report))[:160]


def _record(task: Any) -> None:
    status = _status(task)
    if status not in _STARTED and status not in _TERMINAL:
        return
    if status in _STARTED:
        first = "started_utc" not in (getattr(task, "task_timeline", None) or {})
        mark_started(task)
        if first:
            _event(task, "start", status="start")
        return
    timeline = _base(task)
    task_type = task_type_of(task)
    if "terminal_utc" in timeline:
        DUPLICATE_TERMINAL_TOTAL.inc(task_type=task_type)
        task.task_timeline = timeline
        return
    uid = str(getattr(task, "uid", ""))
    now = _now()
    outcome = _TERMINAL[status]
    timeline.update(terminal_utc=_iso(now), terminal_status=status)
    process = _span(uid, "process", timeline, "started_utc", now)
    if process is None:
        GAPS_TOTAL.inc(reason="no_start_mark")
    else:
        STAGE_SECONDS.observe(process, task_type=task_type, stage="process", outcome=outcome)
    if "provider_started_utc" in timeline:
        provider = _span(uid, "provider", timeline, "provider_started_utc", now)
        if provider is not None:
            STAGE_SECONDS.observe(provider, task_type=task_type, stage="provider", outcome=outcome)
    TERMINAL_TOTAL.inc(task_type=task_type, outcome=outcome)
    _mono.pop(uid, None)
    task.task_timeline = timeline
    _event(
        task,
        "done",
        status="ok" if outcome == "completed" else "fail",
        duration_ms=None if process is None else round(process * 1000),
        detail=None if outcome == "completed" else _failure_note(task),
    )
    logger.info(
        "task terminal task_type=%s outcome=%s attempt=%s process_seconds=%s",
        task_type, outcome, timeline.get("attempt"),
        "n/a" if process is None else f"{process:.3f}",
    )  # fmt: skip


def webhook_errors(task: Any) -> int:
    """Count webhook error log records on the task."""
    return sum(
        1 for rec in getattr(task, "task_logs", None) or []
        if getattr(rec, "log_type", None) == "webhook_error"
    )  # fmt: skip


def has_webhook(task: Any) -> bool:
    """Return whether any webhook URL is configured for the task."""
    meta = getattr(task, "meta_data", None) or {}
    return bool(
        getattr(task, "webhook_url", None) or meta.get("webhook") or meta.get("webhook_url")
    )


def record_webhook(task: Any, seconds: float, errors_before: int) -> None:
    """Record the terminal webhook POST: duration and ok/error/none."""
    try:
        task_type = task_type_of(task)
        if not has_webhook(task):
            WEBHOOK_TOTAL.inc(task_type=task_type, outcome="none")
            _event(task, "webhook", status="skip", detail="no webhook url")
            return
        outcome = "error" if webhook_errors(task) > errors_before else "ok"
        WEBHOOK_TOTAL.inc(task_type=task_type, outcome=outcome)
        _event(
            task,
            "webhook",
            status="ok" if outcome == "ok" else "fail",
            duration_ms=round(seconds * 1000),
        )
        STAGE_SECONDS.observe(seconds, task_type=task_type, stage="webhook_delivery", outcome=outcome)
    except Exception:
        logger.warning("task webhook metrics failed", exc_info=True)


def is_terminal(task: Any) -> bool:
    """Return whether the task's current status is final."""
    return _status(task) in _TERMINAL
