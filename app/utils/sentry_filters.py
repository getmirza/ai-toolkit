"""
Sentry event hygiene: drop noise and duplicates, tag, scrub and size events.

Kept: HTTP 402 events (expected quota responses) are dropped by a scope event
processor. ``before_send`` then, in order:

* drops the lifespan ``CancelledError`` that uvicorn/starlette log while the
  process is *stopping* (never while starting: a cancelled startup is a real
  failure);
* drops the two log lines fastapi-mongo-base's ``general_exception_handler``
  writes for every unhandled request error (the traceback as plain text and
  "Exception on request: <url>"). The ASGI integration already reports the
  exception itself, with frames, so each failure becomes one issue;
* tags the event with the app trace ID (``app_trace_id``), the UUID7 that
  logs and Loki use;
* removes credentials (presigned URLs, bot tokens, Authorization values);
* groups log lines that differ only in an id as one issue;
* strips local variables when an event would be too large for GlitchTip
  (it rejects envelopes over 2.5 MB with HTTP 413).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re

from sentry_sdk.types import Breadcrumb, BreadcrumbHint, Event, Hint

from utils.lifecycle import LifespanPhase, lifespan_phase
from utils.secret_scrub import scrub_data
from utils.tracing import get_trace_id, sanitize_trace_id

_INSTALLED = False
_HTTP_402 = 402

logger = logging.getLogger(__name__)

APP_TRACE_TAG = "app_trace_id"
TRIMMED_TAG = "event_trimmed"
HOOK_ERROR_TAG = "before_send_error"
# GlitchTip rejects decompressed envelopes above 2_621_440 bytes; stay well below.
MAX_EVENT_CHARS = 1_000_000
_KEPT_BREADCRUMBS = 30

# fastapi_mongo_base.errors.handlers.general_exception_handler logs these two
# templates for every unhandled exception, without exc_info. Its other lines
# (MongoDB, Redis, request validation) are not duplicates and stay.
HANDLER_LOGGER = "fastapi_mongo_base.errors.handlers"
DUPLICATE_HANDLER_TEMPLATES = frozenset({
    "Exception: %s %s",
    "Exception on request: %s",
})
# The same lines once formatted (the log scrubber may have replaced the template).
_DUPLICATE_HANDLER_PREFIXES = ('Exception:   File "', "Exception on request: ")


def _status_code(exc: BaseException | None) -> int | None:
    """Return an HTTP status code attached to an exception, if any."""
    if exc is None:
        return None
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    response = getattr(exc, "response", None)
    response_status = getattr(response, "status_code", None)
    if isinstance(response_status, int):
        return response_status
    return None


def _exception_from_hint(hint: Hint | None) -> BaseException | None:
    """Extract the original exception from a Sentry event hint."""
    if not hint:
        return None
    exc_info = hint.get("exc_info")
    if isinstance(exc_info, tuple) and len(exc_info) >= 2:
        exc = exc_info[1]
        if isinstance(exc, BaseException):
            return exc
    log_record = hint.get("log_record")
    log_exc_info = getattr(log_record, "exc_info", None)
    if isinstance(log_exc_info, tuple) and len(log_exc_info) >= 2:
        exc = log_exc_info[1]
        if isinstance(exc, BaseException):
            return exc
    return None


def event_is_http_402(event: Event, hint: Hint | None) -> bool:
    """Return True when this Sentry event is an HTTP 402 Payment Required."""
    seen: set[int] = set()
    exc = _exception_from_hint(hint)
    while isinstance(exc, BaseException) and id(exc) not in seen:
        seen.add(id(exc))
        if _status_code(exc) == _HTTP_402:
            return True
        exc = exc.__cause__ or exc.__context__
    for value in (event.get("exception") or {}).get("values") or []:
        if not isinstance(value, dict):
            continue
        text = f"{value.get('type') or ''} {value.get('value') or ''}"
        if "HTTPStatusError" in text and "402" in text:
            return True
        if "Payment Required" in text:
            return True
    return False


def drop_http_402_event(event: Event, hint: Hint) -> Event | None:
    """Sentry event processor: drop HTTP 402, keep everything else."""
    if event_is_http_402(event, hint):
        return None
    return event


# ------------------------------------------------ expected user outcomes

# A user sending a file with no speech, a language we do not serve or a file
# type we do not read is an answer to tell the user, not a fault of ours.
# Matched by class name so this module imports nothing from the apps; the
# guard test in tests/unit/test_sentry_filters.py checks every name resolves.
EXPECTED_OUTCOME_EXCEPTIONS = frozenset({
    "NoClearSpeechError",
    "UnsupportedLanguageError",
})


def event_is_expected_user_outcome(event: Event, hint: Hint | None) -> bool:
    """Return True when the event is a normal user outcome, not an error."""
    exc = _exception_from_hint(hint)
    if exc is not None and any(
        cls.__name__ in EXPECTED_OUTCOME_EXCEPTIONS for cls in type(exc).__mro__
    ):
        return True
    exception = event.get("exception") or {}
    values = exception.get("values") if isinstance(exception, dict) else None
    # Only the outermost exception (last value): earlier values are its
    # causes/contexts, and a real fault raised while handling a user outcome
    # must still be reported.
    last = values[-1] if values else None
    return isinstance(last, dict) and last.get("type") in EXPECTED_OUTCOME_EXCEPTIONS


# ------------------------------------------------------------ lifespan noise


def _event_text(event: Event) -> str:
    """Message, log entry, exception and frame-function text of an event."""
    parts: list[str] = []
    message = event.get("message")
    if isinstance(message, str):
        parts.append(message)
    logentry = event.get("logentry")
    if isinstance(logentry, dict):
        parts.extend(
            logentry[key]
            for key in ("message", "formatted")
            if isinstance(logentry.get(key), str)
        )
    exception = event.get("exception")
    values = exception.get("values") if isinstance(exception, dict) else None
    for value in values or []:
        if not isinstance(value, dict):
            continue
        parts.append(f"{value.get('type') or ''} {value.get('value') or ''}")
        stacktrace = value.get("stacktrace")
        frames = stacktrace.get("frames") if isinstance(stacktrace, dict) else None
        parts.extend(
            str(frame.get("function") or "")
            for frame in frames or []
            if isinstance(frame, dict)
        )
    return " ".join(parts)


def event_is_lifespan_shutdown_cancel(event: Event, hint: Hint | None) -> bool:
    """
    Tell whether this is the lifespan ``CancelledError`` logged while stopping.

    All three must hold: the process is in the STOPPING lifespan phase, the
    event is a ``CancelledError``, and it comes from the ASGI lifespan. A
    cancel during startup, a cancelled request, or a real error that only
    mentions "lifespan" is kept.
    """
    if lifespan_phase() is not LifespanPhase.STOPPING:
        return False
    cancelled = False
    seen: set[int] = set()
    exc = _exception_from_hint(hint)
    while isinstance(exc, BaseException) and id(exc) not in seen:
        seen.add(id(exc))
        cancelled = cancelled or isinstance(exc, asyncio.CancelledError)
        exc = exc.__cause__ or exc.__context__
    text = _event_text(event)
    cancelled = cancelled or "CancelledError" in text
    return cancelled and "lifespan" in text.lower()


# --------------------------------------------------- duplicate handler logs


def _is_duplicate_handler_text(template: object, formatted: object) -> bool:
    if template in DUPLICATE_HANDLER_TEMPLATES:
        return True
    return isinstance(formatted, str) and formatted.startswith(
        _DUPLICATE_HANDLER_PREFIXES
    )


def event_is_duplicate_handler_log(event: Event, hint: Hint | None) -> bool:
    """Tell whether this is one of general_exception_handler's duplicate logs."""
    record = (hint or {}).get("log_record")
    if isinstance(record, logging.LogRecord):
        if record.name != HANDLER_LOGGER or record.exc_info:
            return False
        try:
            formatted: object = record.getMessage()
        except Exception:  # a record logging cannot format is never a duplicate
            formatted = None
        return _is_duplicate_handler_text(record.msg, formatted)
    if event.get("logger") != HANDLER_LOGGER or event.get("exception"):
        return False
    logentry = event.get("logentry")
    if not isinstance(logentry, dict):
        return False
    return _is_duplicate_handler_text(
        logentry.get("message"), logentry.get("formatted")
    )


# ---------------------------------------------------------- trace ID tag


def _header(headers: object, name: str) -> object:
    if isinstance(headers, dict):
        for key, value in headers.items():
            if isinstance(key, str) and key.lower() == name:
                return value
    elif isinstance(headers, list):
        for pair in headers:
            if (
                isinstance(pair, (list, tuple))
                and len(pair) == 2
                and str(pair[0]).lower() == name
            ):
                return pair[1]
    return None


def event_trace_id(event: Event) -> str | None:
    """
    Return the app trace ID for an event.

    Order: the active trace context (log events and errors captured inside a
    request or a traced job), the ``trace_id`` log-record extra, then the
    request's ``X-Trace-ID`` header (the ASGI integration captures request
    errors after the trace middleware has returned).
    """
    trace_id = get_trace_id()
    if trace_id:
        return trace_id
    extra = event.get("extra")
    if isinstance(extra, dict):
        trace_id = sanitize_trace_id(extra.get("trace_id"))
        if trace_id:
            return trace_id
    request = event.get("request")
    if isinstance(request, dict):
        return sanitize_trace_id(_header(request.get("headers"), "x-trace-id"))
    return None


def _set_tag(event: Event, key: str, value: str) -> None:
    tags = event.get("tags")
    if isinstance(tags, list):
        tags.append([key, value])
    elif isinstance(tags, dict):
        tags[key] = value
    else:
        event["tags"] = {key: value}


def tag_app_trace_id(event: Event) -> None:
    """Add the ``app_trace_id`` tag so GlitchTip can be searched by Loki's ID."""
    trace_id = event_trace_id(event)
    if trace_id:
        _set_tag(event, APP_TRACE_TAG, trace_id)


# ------------------------------------------------------------- grouping

# UUIDs and long hex ids: they differ in every line about the same problem.
_ID = re.compile(
    r"\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b|\b(?=[a-f]*\d)[0-9a-f]{12,}\b",
    re.IGNORECASE,
)


def group_without_ids(event: Event) -> None:
    """
    Group a log line by its words, not by the ids in it.

    GlitchTip groups by the finished message, so a session or task id made
    every occurrence a new error and a new message to the owner. Reasons and
    codes stay, so a different failure is still a new error.
    """
    logentry = event.get("logentry")
    if event.get("exception") or not isinstance(logentry, dict):
        return
    line = logentry.get("formatted") or logentry.get("message")
    if isinstance(line, str) and _ID.search(line):
        event["fingerprint"] = [str(event.get("logger") or ""), _ID.sub("<id>", line)]


# ------------------------------------------------------------ size guard


def _size(event: Event) -> int:
    return len(json.dumps(event, default=str))


def _frames(event: Event) -> list[dict]:
    frames: list[dict] = []
    for key in ("exception", "threads"):
        container = event.get(key)
        values = container.get("values") if isinstance(container, dict) else None
        for value in values or []:
            stacktrace = value.get("stacktrace") if isinstance(value, dict) else None
            found = stacktrace.get("frames") if isinstance(stacktrace, dict) else None
            frames.extend(frame for frame in found or [] if isinstance(frame, dict))
    return frames


def shrink_oversized_event(event: Event, limit: int = MAX_EVENT_CHARS) -> None:
    """
    Make an event small enough to be accepted, keeping exception and frames.

    First drops frame local variables, then keeps only the last breadcrumbs.
    The ``event_trimmed`` tag says what was removed.
    """
    if _size(event) <= limit:
        return
    removed = []
    for frame in _frames(event):
        frame.pop("vars", None)
    removed.append("local_vars")
    breadcrumbs = event.get("breadcrumbs")
    values = breadcrumbs.get("values") if isinstance(breadcrumbs, dict) else None
    if isinstance(values, list) and _size(event) > limit:
        breadcrumbs["values"] = values[-_KEPT_BREADCRUMBS:]
        removed.append("breadcrumbs")
    _set_tag(event, TRIMMED_TAG, ",".join(removed))


# ---------------------------------------------------------------- hooks


def _process_event(event: Event, hint: Hint) -> Event | None:
    if event_is_expected_user_outcome(event, hint):
        return None
    if event_is_lifespan_shutdown_cancel(event, hint):
        return None
    if event_is_duplicate_handler_log(event, hint):
        return None
    tag_app_trace_id(event)
    strip_keyboard_body(event)
    scrub_data(event)
    group_without_ids(event)
    shrink_oversized_event(event)
    return event


KEYBOARD_PATH = re.compile(
    r"/(dictation/(quality|words/[a-z]+)|backoffice/problems/words)/?$"
)


def strip_keyboard_body(event: Event) -> None:
    """
    Remove what a person typed or said from errors of the keyboard's reports.

    The words live in the request body and in the local variables of the frames.
    """
    request = event.get("request")
    if not isinstance(request, dict):
        return
    url = request.get("url")
    if not isinstance(url, str) or not KEYBOARD_PATH.search(url.split("?", 1)[0]):
        return
    request.pop("data", None)
    for part in ("exception", "threads"):
        for value in (event.get(part) or {}).get("values") or []:
            for frame in (value.get("stacktrace") or {}).get("frames") or []:
                frame.pop("vars", None)


def _scrubbed_only(event: Event, failure: str) -> Event | None:
    """Fallback after a hook failure: send the event, but only once scrubbed."""
    try:
        strip_keyboard_body(event)
        scrub_data(event)
    except Exception:
        logger.warning("Sentry event dropped: it could not be scrubbed", exc_info=True)
        return None
    try:
        _set_tag(event, HOOK_ERROR_TAG, failure)
        shrink_oversized_event(event)
    except Exception:  # the event is already clean; send it as it is
        logger.warning(
            "Sentry before_send fallback could not tag or trim", exc_info=True
        )
    return event


def before_send(event: Event, hint: Hint) -> Event | None:
    """
    Sentry ``before_send``: drop noise and duplicates, tag, scrub, size.

    sentry-sdk drops an event whose ``before_send`` raises and records only a
    lost-event count, so a bug here would hide real errors. On failure the
    event is still sent, scrubbed and tagged ``before_send_error``; it is
    dropped only if it cannot be scrubbed.
    """
    try:
        return _process_event(event, hint)
    except Exception as exc:
        failure = type(exc).__name__
        logger.warning(
            "Sentry before_send failed (%s); sending the event scrubbed only",
            failure,
            exc_info=True,
        )
    return _scrubbed_only(event, failure)


def before_send_transaction(event: Event, hint: Hint) -> Event | None:
    """Sentry ``before_send_transaction``: scrub span URLs and descriptions."""
    del hint
    strip_keyboard_body(event)
    scrub_data(event)
    return event


def before_breadcrumb(crumb: Breadcrumb, hint: BreadcrumbHint) -> Breadcrumb | None:
    """Sentry ``before_breadcrumb``: never store credentials in breadcrumbs."""
    del hint
    scrub_data(crumb)
    return crumb


def install_http_402_filter() -> bool:
    """Attach the 402 filter to the process-wide Sentry scope if active."""
    global _INSTALLED
    if _INSTALLED:
        return True
    try:
        import sentry_sdk
    except ImportError:
        return False
    client = sentry_sdk.get_client()
    if not client.is_active():
        return False
    sentry_sdk.get_global_scope().add_event_processor(drop_http_402_event)
    _INSTALLED = True
    return True
