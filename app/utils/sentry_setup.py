"""
Sentry (GlitchTip) initialisation for the ai-toolkit server process.

Replaces fastapi-mongo-base's ``setup_sentry`` (``Settings.sentry_dsn`` is
None so the library one stays off) to add what it lacks:

* Report only from the server. Importing the app in an ad-hoc
  ``docker exec ... python -c`` must not send that shell's errors to the
  production project. ``SENTRY_ENABLED=1``/``0`` forces it on/off.
* Release from the code: ``<pyproject version>+<git sha>`` baked into the
  image. ``SENTRY_RELEASE`` still overrides it, unless it names a different
  version than the running code (a stale hand-edited value).
* ``before_send``/``before_breadcrumb`` hooks (utils.sentry_filters) and a cap
  on string length so exception events stay below GlitchTip's size limit.
* SDK debug output only with ``SENTRY_DEBUG=1``, no longer with ``DEBUG``.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from utils import sentry_filters
from utils.version import app_revision, app_version, release_name

logger = logging.getLogger(__name__)

# Entry points that run the HTTP server (Dockerfile CMD is ``python main.py``).
SERVER_ENTRYPOINTS = frozenset({"main.py", "uvicorn", "gunicorn", "fastapi"})
# Strings longer than this are cut in events (the SDK default is unlimited, and
# frame locals then pushed /convert errors past GlitchTip's 2.5 MB limit).
MAX_VALUE_LENGTH = 4096
_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})


@dataclasses.dataclass(frozen=True)
class SentryState:
    """What ``init_sentry`` decided, for the startup log."""

    enabled: bool
    reason: str
    release: str
    environment: str | None = None
    ignored_release: str | None = None


_state: SentryState | None = None


def _flag(environ: Mapping[str, str], name: str) -> bool | None:
    value = environ.get(name, "").strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    return None


def reporting_decision(
    argv: Sequence[str] | None = None, environ: Mapping[str, str] | None = None
) -> tuple[bool, str]:
    """
    Decide whether this process reports to Sentry, and why.

    ``SENTRY_ENABLED`` wins when set; otherwise only the server entry points
    report, also when run as a module (``python -m uvicorn``: argv[0] is the
    package's ``__main__.py``). ``python -c`` (argv[0] ``-c``), scripts and
    test runners do not.
    """
    environ = os.environ if environ is None else environ
    argv = sys.argv if argv is None else argv
    forced = _flag(environ, "SENTRY_ENABLED")
    if forced is not None:
        return forced, f"SENTRY_ENABLED={environ['SENTRY_ENABLED'].strip()}"
    path = Path(argv[0]) if argv and argv[0] else None
    entrypoint = path.name if path else ""
    if path and entrypoint == "__main__.py":
        entrypoint = path.parent.name
    if entrypoint in SERVER_ENTRYPOINTS:
        return True, f"entrypoint={entrypoint}"
    return False, f"entrypoint={entrypoint or '-'} is not the server"


def _names_version(release: str, version: str) -> bool:
    pattern = rf"(?<![0-9A-Za-z.]){re.escape(version)}(?![0-9A-Za-z.])"
    return re.search(pattern, release) is not None


def resolve_release(
    environ: Mapping[str, str] | None = None,
) -> tuple[str, str | None]:
    """
    Return ``(release, ignored_override)``.

    ``SENTRY_RELEASE`` is used when it names the running version; a value that
    names another version (stale .env) is ignored and returned as the second
    item so startup can warn about it.
    """
    environ = os.environ if environ is None else environ
    derived = release_name()
    override = environ.get("SENTRY_RELEASE", "").strip()
    if not override:
        return derived, None
    version = app_version()
    if version != "unknown" and not _names_version(override, version):
        return derived, override
    return override, None


def init_sentry(
    settings: object,
    *,
    argv: Sequence[str] | None = None,
    environ: Mapping[str, str] | None = None,
    **overrides: object,
) -> SentryState:
    """
    Initialise Sentry for the server process and return the decision.

    ``overrides`` are passed to ``sentry_sdk.init`` (tests use ``transport``).
    """
    global _state
    environ = os.environ if environ is None else environ
    release, ignored = resolve_release(environ)
    environment = getattr(settings, "sentry_environment", None)
    dsn = environ.get("SENTRY_DSN", "").strip()
    enabled, reason = reporting_decision(argv, environ)
    if not dsn:
        enabled, reason = False, "SENTRY_DSN is not set"
    _state = SentryState(enabled, reason, release, environment, ignored)
    if not enabled:
        return _state

    import sentry_sdk
    from sentry_sdk.integrations.fastapi import FastApiIntegration
    from sentry_sdk.integrations.logging import LoggingIntegration
    from sentry_sdk.integrations.starlette import StarletteIntegration

    options: dict[str, Any] = {
        "dsn": dsn,
        "release": release,
        "integrations": [
            StarletteIntegration(),
            FastApiIntegration(),
            # sentry-sdk 3 sends no log event by default; keep 2.x behaviour:
            # ERROR logs are events, INFO and above are breadcrumbs only.
            LoggingIntegration(
                level=None, event_level=logging.ERROR, breadcrumb_level=logging.INFO
            ),
        ],
        # sentry-sdk 3 collects user info, request/response bodies, AI inputs
        # and outputs and DB query data by default. Keep the 2.x default
        # (send_default_pii=False): none of it leaves the server.
        "data_collection": {
            "user_info": False,
            "cookies": {"mode": "off"},
            "http_bodies": [],
            "gen_ai": {"inputs": False, "outputs": False},
            "mcp": {"inputs": False, "outputs": False},
            "graphql": {"document": False, "variables": False},
            "database_query_data": False,
            "queues": False,
        },
        "before_send": sentry_filters.before_send,
        "before_send_span": sentry_filters.before_send_span,
        "before_breadcrumb": sentry_filters.before_breadcrumb,
        "max_value_length": MAX_VALUE_LENGTH,
        "debug": bool(_flag(environ, "SENTRY_DEBUG")),
    }
    if environment:
        options["environment"] = environment
    for option, attribute in (
        ("traces_sample_rate", "sentry_traces_sample_rate"),
        ("profile_session_sample_rate", "sentry_profiles_sample_rate"),
    ):
        value = getattr(settings, attribute, None)
        if value is not None:
            options[option] = value
    if getattr(settings, "sentry_send_default_pii", False):
        options["data_collection"]["user_info"] = True
    options.update(overrides)
    sentry_sdk.init(**options)
    sentry_filters.install_http_402_filter()
    return _state


def sentry_state() -> SentryState | None:
    """Return the decision of the last ``init_sentry`` call."""
    return _state


def log_startup_identity() -> None:
    """Log version, revision and error-reporting state (logging is configured)."""
    state = _state
    logger.info(
        "AI Toolkit v%s starting (revision=%s release=%s sentry=%s: %s)",
        app_version(),
        app_revision() or "unknown",
        state.release if state else release_name(),
        "on" if state and state.enabled else "off",
        state.reason if state else "not initialised",
    )
    if state and state.ignored_release:
        logger.warning(
            "SENTRY_RELEASE=%s does not match the running code; reporting "
            "release %s instead. Remove SENTRY_RELEASE from the environment.",
            state.ignored_release,
            state.release,
        )
