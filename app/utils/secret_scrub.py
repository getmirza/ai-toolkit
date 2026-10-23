"""
Remove credentials from log lines and error-tracking payloads.

Presigned storage URLs (``X-Amz-*``, ``AWSAccessKeyId``, ``Signature``) give
anyone who reads them an hour of access to a private user file, and bot URLs
(``/bot<id>:<token>/``) carry the whole bot credential. httpx logs every
request URL at INFO, exception messages repeat them, and Sentry copies both
into breadcrumbs and events. Only the secret parts are replaced; hosts, paths
and non-secret parameters stay readable so failures can still be traced.

Where code writes a URL of unknown shape into its own log line or error (a
Markdown image, a transcription source), ``redact_url`` drops the whole query
string, userinfo and fragment instead.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from urllib.parse import urlsplit, urlunsplit

REDACTED = "[REDACTED]"

# Query parameters whose values are credentials. Matched as whole names only.
# X-Amz-Algorithm, -Date, -Expires and -SignedHeaders stay readable: they say
# when a presigned URL expired, which explains a 403.
_SENSITIVE_QUERY_PARAMS = (
    r"X-Amz-Credential|X-Amz-Signature|X-Amz-Security-Token|AWSAccessKeyId|"
    r"Signature|sig|token|access_token|refresh_token|id_token|api_key|apikey|"
    r"key|secret|client_secret|password"
)
_QUERY_SECRET_RE = re.compile(
    rf"(?:(?<=[?&;])|^)({_SENSITIVE_QUERY_PARAMS})=([^&#\s'\"<>\\]+)",
    re.IGNORECASE,
)
_BOT_TOKEN_RE = re.compile(r"/bot\d+:[A-Za-z0-9_-]+")
_HEADER_VALUE_RE = re.compile(
    r"((?:proxy-)?authorization|x-api-key|api-key|x-mirza-events-key)"
    r"(['\"]?\s*[:=]\s*['\"]?)"
    r"(?!(?:(?:bearer|basic|token)\s+)?\[REDACTED\])"  # already scrubbed
    r"((?:bearer|basic|token)\s+)?"
    r"[^'\"\s,;}\]]+",
    re.IGNORECASE,
)
_BEARER_RE = re.compile(r"\b(Bearer)\s+[A-Za-z0-9._~+/=-]{16,}", re.IGNORECASE)
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")

# Header names whose value is a credential wherever they appear as a dict key.
SENSITIVE_HEADERS = frozenset({
    "authorization",
    "proxy-authorization",
    "cookie",
    "set-cookie",
    "x-api-key",
    "api-key",
    "x-mirza-events-key",
    "x-amz-security-token",
})
# Cheap pre-check (lowercase): text without any of these cannot match above.
_TRIGGERS = ("=", "/bot", "bearer", "authorization", "api-key", "events-key", "eyj")


def scrub_text(text: str) -> str:
    """Return ``text`` with every recognised credential replaced."""
    lowered = text.lower()
    if not any(trigger in lowered for trigger in _TRIGGERS):
        return text
    text = _QUERY_SECRET_RE.sub(rf"\1={REDACTED}", text)
    text = _BOT_TOKEN_RE.sub(f"/bot{REDACTED}", text)
    text = _HEADER_VALUE_RE.sub(rf"\1\2\3{REDACTED}", text)
    text = _BEARER_RE.sub(rf"\1 {REDACTED}", text)
    return _JWT_RE.sub(REDACTED, text)


def redact_url(url: object) -> str:
    """
    Return ``url`` as text without userinfo, query string or fragment.

    For URLs our own code logs or puts in an error (image sources, Media
    probes): any query may be a credential there, so ``?[REDACTED]`` only
    marks that one was present.
    """
    text = str(url)
    try:
        parts = urlsplit(text)
        port = parts.port
    except ValueError:
        return text.split("?", 1)[0].split("#", 1)[0]
    if not parts.scheme or not parts.netloc:
        return text.split("?", 1)[0].split("#", 1)[0]
    host = parts.hostname or ""
    if port:
        host = f"{host}:{port}"
    query = REDACTED if parts.query else ""
    return urlunsplit((parts.scheme, host, parts.path, query, ""))


def _is_sensitive_key(key: object) -> bool:
    return isinstance(key, str) and key.lower().replace("_", "-") in SENSITIVE_HEADERS


def scrub_data(value: object, *, depth: int = 0) -> object:
    """
    Scrub strings in a JSON-like structure, in place where it is mutable.

    Dicts and lists are updated in place (Sentry events and breadcrumbs are
    plain dicts by the time hooks see them) and returned; strings are returned
    scrubbed. Values under credential header names are replaced entirely.
    """
    if isinstance(value, str):
        return scrub_text(value)
    if depth > 32:  # Sentry caps nesting far below this; guard against cycles
        return value
    if isinstance(value, dict):
        for key, item in value.items():
            if _is_sensitive_key(key) and isinstance(item, str):
                value[key] = REDACTED
            else:
                value[key] = scrub_data(item, depth=depth + 1)
        return value
    if isinstance(value, list):
        for index, item in enumerate(value):
            value[index] = scrub_data(item, depth=depth + 1)
        return value
    if isinstance(value, tuple):
        return tuple(scrub_data(item, depth=depth + 1) for item in value)
    return value


# ------------------------------------------------------------------ logging


def _scrub_arg(arg: object) -> object:
    """Return ``arg`` unchanged unless its text holds a credential."""
    if arg is None or isinstance(arg, (bool, int, float)):
        return arg
    text = str(arg)
    scrubbed = scrub_text(text)
    return arg if scrubbed == text else scrubbed


class SecretScrubFilter(logging.Filter):
    """
    Rewrite a log record so its message carries no credentials.

    Attached to a logger it runs before any handler and before Sentry turns
    the record into a breadcrumb or an event; attached to a handler it covers
    records propagated from every child logger. Arguments are scrubbed one by
    one so the message template (Sentry's grouping key) and the argument
    shape (uvicorn's access formatter unpacks it) stay the same.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        """Scrub ``record.msg``/``args`` in place; never drops the record."""
        try:
            original = record.getMessage()
        except Exception:  # logging itself reports records with bad format args
            return True
        scrubbed = scrub_text(original)
        if scrubbed == original:
            return True
        if isinstance(record.msg, str):
            record.msg = scrub_text(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(_scrub_arg(arg) for arg in record.args)
        elif isinstance(record.args, dict):
            record.args = {key: _scrub_arg(arg) for key, arg in record.args.items()}
        try:
            clean = scrub_text(record.getMessage()) == record.getMessage()
        except Exception:  # a scrubbed argument no longer fits its format
            clean = False
        if not clean:
            # e.g. a %r of an object whose str() looked clean: keep the
            # scrubbed text and drop the template.
            record.msg = scrubbed
            record.args = ()
        return True


class ScrubbingFormatter(logging.Formatter):
    """Wrap a formatter and scrub its output (tracebacks repeat exception text)."""

    def __init__(self, inner: logging.Formatter | None) -> None:
        """Delegate to ``inner`` (the handler's formatter, or the default one)."""
        super().__init__()
        self.inner = inner or logging.Formatter()

    def format(self, record: logging.LogRecord) -> str:
        """Format with the wrapped formatter, then scrub the line."""
        return scrub_text(self.inner.format(record))


# Loggers that print URLs or headers of other services (records are scrubbed
# before Sentry sees them; their handlers are covered below too).
SCRUBBED_LOGGERS = (
    "httpx",
    "httpcore",
    "uvicorn",
    "uvicorn.access",
    "uvicorn.error",
    "sentry_sdk.errors",
    "websockets.client",
)

_FILTER = SecretScrubFilter()


def _protect_handlers(handlers: Iterable[logging.Handler]) -> None:
    for handler in handlers:
        if _FILTER not in handler.filters:
            handler.addFilter(_FILTER)
        if not isinstance(handler.formatter, ScrubbingFormatter):
            handler.setFormatter(ScrubbingFormatter(handler.formatter))


def install_log_scrubbing() -> None:
    """
    Scrub credentials from every log line this process writes (idempotent).

    Call after logging is configured: ``dictConfig`` replaces root handlers,
    while logger-level filters survive it.
    """
    for name in SCRUBBED_LOGGERS:
        logger = logging.getLogger(name)
        if _FILTER not in logger.filters:
            logger.addFilter(_FILTER)
        _protect_handlers(logger.handlers)
    _protect_handlers(logging.getLogger().handlers)
