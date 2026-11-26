"""Sentry init: server-only reporting, release from the code, one event per failure."""

from __future__ import annotations

import json
import logging
import sys
from types import SimpleNamespace

import httpx
import pytest
import sentry_sdk
from fastapi import FastAPI
from fastapi_mongo_base.core.app_factory import setup_exception_handlers
from sentry_sdk.transport import Transport

from utils import sentry_filters, sentry_setup, tracing, version
from utils.sentry_filters import APP_TRACE_TAG, MAX_EVENT_CHARS
from utils.sentry_setup import (
    init_sentry,
    log_startup_identity,
    reporting_decision,
    resolve_release,
)

pytestmark = pytest.mark.unit

DSN = "https://publickey@glitchtip.example.invalid/3"
TRACE = "01a1594b-c001-7b36-bcdf-9b4896fd40f8"
PRESIGNED = (
    "https://rfs.uln.me/test/media/760ff5b7-5555-46f1-895c-489d0ab93964/ab4f0571"
    "?AWSAccessKeyId=EXAMPLEKEYID1234ABCD&Signature=my1zZkNDE%2BexampleSig%3D"
    "&Expires=1792503200"
)
SECRETS = ("EXAMPLEKEYID1234ABCD", "my1zZkNDE")
SETTINGS = SimpleNamespace(
    sentry_environment="test",
    sentry_traces_sample_rate=None,
    sentry_profiles_sample_rate=None,
    sentry_send_default_pii=False,
    debug=True,
)


class CaptureTransport(Transport):
    """Keep events in memory instead of sending them."""

    def __init__(self) -> None:
        super().__init__()
        self.events: list[dict] = []

    def capture_envelope(self, envelope) -> None:
        event = envelope.get_event()
        if event is not None:
            self.events.append(event)


@pytest.fixture
def sentry_reset(monkeypatch: pytest.MonkeyPatch):
    """Leave no active Sentry client, hook or processor behind."""
    scope = sentry_sdk.get_global_scope()
    processors = list(scope._event_processors)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr(sentry_filters, "_INSTALLED", False)
    monkeypatch.setattr(sentry_setup, "_state", None)
    yield
    sentry_sdk.get_client().close()
    scope.set_client(None)
    scope._event_processors[:] = processors


class TestReportingDecision:
    @pytest.mark.parametrize(
        ("argv", "expected"),
        [
            (["main.py"], True),
            (["/app/main.py"], True),
            (["/usr/local/bin/uvicorn", "main:app"], True),
            # python -m uvicorn / gunicorn / fastapi, and the fastapi CLI
            (["/usr/local/lib/python3.12/site-packages/uvicorn/__main__.py"], True),
            (["/usr/local/lib/python3.12/site-packages/gunicorn/__main__.py"], True),
            (["/usr/local/bin/fastapi", "run", "main.py"], True),
            (["/usr/local/lib/python3.12/site-packages/pytest/__main__.py"], False),
            (["-m"], False),
            (["-c"], False),
            (["/usr/local/bin/pytest"], False),
            (["scripts/backfill.py"], False),
            ([], False),
            ([""], False),
        ],
    )
    def test_only_the_server_reports(self, argv: list[str], expected: bool) -> None:
        enabled, reason = reporting_decision(argv, {})
        assert enabled is expected
        assert "entrypoint" in reason

    def test_env_flag_wins(self) -> None:
        assert reporting_decision(["-c"], {"SENTRY_ENABLED": "1"})[0] is True
        assert reporting_decision(["main.py"], {"SENTRY_ENABLED": "off"})[0] is False
        assert reporting_decision(["-c"], {"SENTRY_ENABLED": "maybe"})[0] is False


class TestRelease:
    @pytest.fixture(autouse=True)
    def _version(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sentry_setup, "app_version", lambda: "0.1.85")
        monkeypatch.setattr(version, "app_version", lambda: "0.1.85")

    def test_revision_and_release_name(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("APP_GIT_SHA", "6DF5BFD0A1B2C3D4E5F6")
        assert version.app_revision() == "6df5bfd0a1b2"
        assert version.release_name() == "0.1.85+6df5bfd0a1b2"
        for bad in ("", "unknown", "not-a-sha", "abc"):
            monkeypatch.setenv("APP_GIT_SHA", bad)
            assert version.app_revision() is None
            assert version.release_name() == "0.1.85"

    def test_derived_without_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("APP_GIT_SHA", "6df5bfd")
        assert resolve_release({}) == ("0.1.85+6df5bfd", None)

    @pytest.mark.parametrize("override", ["0.1.85", "ai-toolkit@0.1.85+hotfix"])
    def test_matching_override_is_used(self, override: str) -> None:
        assert resolve_release({"SENTRY_RELEASE": override}) == (override, None)

    @pytest.mark.parametrize("override", ["0.1.83", "0.1.850", "nightly"])
    def test_stale_override_is_ignored(
        self, override: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("APP_GIT_SHA", raising=False)
        assert resolve_release({"SENTRY_RELEASE": override}) == ("0.1.85", override)

    def test_override_kept_when_version_unknown(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sentry_setup, "app_version", lambda: "unknown")
        assert resolve_release({"SENTRY_RELEASE": "0.1.83"}) == ("0.1.83", None)

    def test_installed_version_lookup(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.undo()
        assert version.app_version()
        monkeypatch.setattr(version, "_PACKAGE_NAME", "no-such-dist-for-mirza-tests")
        assert version.app_version() == "unknown"


def _app() -> FastAPI:
    """Build an app whose route fails like /convert did (presigned URL, big locals)."""
    app = FastAPI()
    setup_exception_handlers(app=app)  # fastapi-mongo-base's general handler
    tracing.install_tracing(app)

    @app.post("/api/ai/v1/convert")
    async def convert() -> None:
        source_markdown = "# Long transcript\n" + "متن " * 750_000  # ~3 MB local
        request = httpx.Request("GET", PRESIGNED)
        response = httpx.Response(404, request=request)
        assert source_markdown
        response.raise_for_status()

    return app


class TestInitSentry:
    def test_ad_hoc_process_does_not_report(self, sentry_reset: None) -> None:
        state = init_sentry(SETTINGS, argv=["-c"], environ={"SENTRY_DSN": DSN})
        assert state.enabled is False
        assert not sentry_sdk.get_client().is_active()

    def test_no_dsn_does_not_report(self, sentry_reset: None) -> None:
        state = init_sentry(SETTINGS, argv=["main.py"], environ={})
        assert (state.enabled, state.reason) == (False, "SENTRY_DSN is not set")

    def test_sdk_defaults_collect_no_user_data_and_log_errors_are_events(
        self, sentry_reset: None
    ) -> None:
        """sentry-sdk 3 collects bodies and user info by default; we must not."""
        transport = CaptureTransport()
        init_sentry(
            SETTINGS,
            argv=["main.py"],
            environ={"SENTRY_DSN": DSN},
            transport=transport,
            auto_enabling_integrations=False,
        )
        collected = sentry_sdk.get_client().options["data_collection"]
        assert collected["user_info"] is False
        assert collected["http_bodies"] == []
        assert collected["gen_ai"] == {"inputs": False, "outputs": False}
        logging.getLogger("tests.sentry").error("one failure")
        sentry_sdk.flush()
        assert len(transport.events) == 1

    def test_settings_keep_the_library_setup_off(self) -> None:
        from server.config import get_settings

        assert get_settings().sentry_dsn is None

    async def test_one_failure_is_one_scrubbed_exception_event(
        self,
        sentry_reset: None,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # The stale-release check needs a known running version. A checkout
        # whose venv does not install the package reports "unknown", which
        # turns the check off; the production image always has the version.
        monkeypatch.setattr(sentry_setup, "app_version", lambda: "0.1.999")
        transport = CaptureTransport()
        state = init_sentry(
            SETTINGS,
            argv=["main.py"],
            environ={"SENTRY_DSN": DSN, "SENTRY_RELEASE": "0.0.1-stale"},
            transport=transport,
        )
        assert state.enabled
        assert state.ignored_release == "0.0.1-stale"
        client = sentry_sdk.get_client()
        assert client.is_active()
        assert client.options["debug"] is False  # DEBUG no longer turns it on
        assert client.options["release"] == state.release

        handler_logger = logging.getLogger(sentry_filters.HANDLER_LOGGER)
        handler_logger.disabled = False  # dictConfig in other tests disables it
        caplog.set_level(logging.ERROR, logger=sentry_filters.HANDLER_LOGGER)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=_app(), raise_app_exceptions=False),
            base_url="http://ai-toolkit:8000",
        ) as http:
            response = await http.post(
                "/api/ai/v1/convert", headers={"X-Trace-ID": TRACE}
            )
        assert response.status_code == 500

        # The library still logs its two ERROR lines (Loki keeps them) ...
        handler_lines = [
            r for r in caplog.records if r.name == sentry_filters.HANDLER_LOGGER
        ]
        assert [r.msg for r in handler_lines] == [
            "Exception: %s %s",
            "Exception on request: %s",
        ]
        # ... but GlitchTip gets exactly one event: the exception, with frames.
        assert len(transport.events) == 1
        event = transport.events[0]
        exception = event["exception"]["values"][-1]
        assert exception["type"] == "HTTPStatusError"
        assert exception["stacktrace"]["frames"]
        assert event["tags"][APP_TRACE_TAG] == TRACE
        assert event["release"] == state.release
        text = json.dumps(event)
        assert [s for s in SECRETS if s in text] == []
        assert len(text) < MAX_EVENT_CHARS  # GlitchTip answered 413 before

    def test_startup_identity_log(
        self, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sentry_setup.logger.disabled = False
        caplog.set_level(logging.INFO, logger=sentry_setup.logger.name)
        monkeypatch.setattr(sentry_setup, "_state", None)
        log_startup_identity()
        monkeypatch.setattr(
            sentry_setup,
            "_state",
            sentry_setup.SentryState(
                True, "entrypoint=main.py", "0.1.85+abc1234", "production", "0.1.83"
            ),
        )
        log_startup_identity()
        messages = [r.getMessage() for r in caplog.records]
        assert any(
            "starting" in m and "sentry=off: not initialised" in m for m in messages
        )
        assert any(
            "release=0.1.85+abc1234 sentry=on: entrypoint=main.py" in m
            for m in messages
        )
        assert any("SENTRY_RELEASE=0.1.83 does not match" in m for m in messages)
        assert sentry_setup.sentry_state() is sentry_setup._state
