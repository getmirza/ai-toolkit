"""
Keep presigned storage URLs and URL credentials out of logs and Sentry.

Source: 2026-10-22 triage of MIRZA-BOT-D..H / AI-TOOLKIT-9..B. httpx logs every
request URL at INFO and Sentry's httpx integration stores the query string in
breadcrumbs, so each Media download wrote a full presigned rfs URL
(``AWSAccessKeyId`` + ``Signature``, valid for an hour) to Loki and GlitchTip.
Anyone with log access could fetch a private user file with it.
"""

from __future__ import annotations

import logging
from typing import Any
from urllib.parse import urlsplit, urlunsplit

# Query keys that make a URL a bearer credential (S3 SigV2/SigV4 presigning).
_PRESIGN_MARKERS = (
    "signature=",
    "x-amz-signature",
    "x-amz-credential",
    "awsaccesskeyid",
)
_REDACTED = "<redacted>"
# httpx logs "HTTP Request: GET <full url> ..." at INFO for every request.
_REDACTED_LOGGERS = ("httpx",)
_LOG_FILTER_INSTALLED_ON: set[str] = set()
_SENTRY_INSTALLED = False


def redact_url(url: object) -> str:
    """Return ``url`` as text without userinfo, query string or fragment."""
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
    query = _REDACTED if parts.query else ""
    return urlunsplit((parts.scheme, host, parts.path, query, ""))


def has_presign_marker(text: object) -> bool:
    """Return whether ``text`` contains an S3-style signing parameter."""
    lowered = str(text).lower()
    return any(marker in lowered for marker in _PRESIGN_MARKERS)


def is_presigned_url(url: object) -> bool:
    """Return whether ``url`` carries an S3-style presigned query string."""
    return "?" in str(url) and has_presign_marker(url)


def redact_text(text: str) -> str:
    """Redact every presigned URL found in whitespace-separated ``text``."""
    return " ".join(
        redact_url(part) if is_presigned_url(part) else part for part in text.split(" ")
    )


class PresignedUrlLogFilter(logging.Filter):
    """Rewrite presigned URLs in a log record before any handler sees it."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Redact presigned URL arguments or message text; never drop a record."""
        args = record.args
        if isinstance(args, tuple) and any(is_presigned_url(arg) for arg in args):
            record.args = tuple(
                redact_url(arg) if is_presigned_url(arg) else arg for arg in args
            )
        if isinstance(record.msg, str) and is_presigned_url(record.msg):
            record.msg = redact_text(record.msg)
        return True


def _scrub_item(item: dict[str, Any]) -> None:
    message = item.get("message")
    if isinstance(message, str) and has_presign_marker(message):
        item["message"] = redact_text(message)
    data = item.get("data")
    if not isinstance(data, dict):
        return
    for key, value in data.items():
        if isinstance(value, str) and has_presign_marker(value):
            data[key] = redact_text(value) if "://" in value else _REDACTED


def scrub_presigned_urls(event: dict[str, Any], hint: object) -> dict[str, Any]:
    """Sentry event processor: redact presigned URLs in breadcrumbs and spans."""
    del hint
    crumbs = event.get("breadcrumbs")
    values = crumbs.get("values") if isinstance(crumbs, dict) else crumbs
    for item in [*(values or []), *(event.get("spans") or [])]:
        if isinstance(item, dict):
            _scrub_item(item)
    return event


def install_presigned_url_redaction() -> None:
    """Install the httpx log filter and, when Sentry is active, the processor."""
    global _SENTRY_INSTALLED
    for name in _REDACTED_LOGGERS:
        if name not in _LOG_FILTER_INSTALLED_ON:
            logging.getLogger(name).addFilter(PresignedUrlLogFilter())
            _LOG_FILTER_INSTALLED_ON.add(name)
    if _SENTRY_INSTALLED:
        return
    try:
        import sentry_sdk
    except ImportError:  # pragma: no cover - sentry is a base dependency
        return
    if not sentry_sdk.get_client().is_active():
        return
    sentry_sdk.get_global_scope().add_event_processor(scrub_presigned_urls)
    _SENTRY_INSTALLED = True
