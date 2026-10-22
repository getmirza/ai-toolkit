"""before_send hygiene: shutdown noise, duplicate handler logs, trace tag, scrubbing."""

from __future__ import annotations

import asyncio
import json
import logging
import traceback

import httpx
import pytest

from utils import lifecycle, sentry_filters, tracing
from utils.lifecycle import LifespanPhase
from utils.secret_scrub import REDACTED
from utils.sentry_filters import (
    APP_TRACE_TAG,
    HANDLER_LOGGER,
    HOOK_ERROR_TAG,
    MAX_EVENT_CHARS,
    TRIMMED_TAG,
    before_breadcrumb,
    before_send,
    before_send_transaction,
    event_is_duplicate_handler_log,
    event_is_lifespan_shutdown_cancel,
    event_trace_id,
    shrink_oversized_event,
)
from utils.tracing import trace_scope

pytestmark = pytest.mark.unit

TRACE = "01a1594b-c001-7b36-bcdf-9b4896fd40f8"
PRESIGNED = (
    "https://rfs.uln.me/test/media/760ff5b7-5555-46f1-895c-489d0ab93964/"
    "ab4f05713746ebe2bd02349016f9e6378556fd1012efa0241cc53d1e0c87153e"
    "?AWSAccessKeyId=EXAMPLEKEYID1234ABCD&Signature=my1zZkNDE%2BkuAOKexample%3D"
    "&Expires=1792503200"
)
BOT_URL = "https://tapi.bale.ai/bot1234567890:AAH3xY_example-TokenValue987/getUpdates"
SECRETS = ("EXAMPLEKEYID1234ABCD", "my1zZkNDE", "AAH3xY_example-TokenValue987")

# What uvicorn logs (logger uvicorn.error, no exc_info) when the lifespan task
# is cancelled; copied from GlitchTip AI-TOOLKIT-2.
SHUTDOWN_TRACEBACK = (
    "Traceback (most recent call last):\n"
    '  File "/usr/local/lib/python3.12/site-packages/starlette/routing.py", line 663, in lifespan\n'
    "    await receive()\n"
    '  File "/usr/local/lib/python3.12/site-packages/uvicorn/lifespan/on.py", line 137, in receive\n'
    "    return await self.receive_queue.get()\n"
    '  File "/usr/local/lib/python3.12/asyncio/queues.py", line 158, in get\n'
    "    await getter\n"
    "asyncio.exceptions.CancelledError\n"
)
# A deploy stopping a container stuck connecting to Mongo during startup.
STARTUP_TRACEBACK = (
    "Traceback (most recent call last):\n"
    '  File "/usr/local/lib/python3.12/site-packages/starlette/routing.py", line 657, in lifespan\n'
    "    async with self.lifespan_context(app) as maybe_state:\n"
    '  File "/usr/local/lib/python3.12/site-packages/fastapi_mongo_base/core/app_factory.py", line 194, in lifespan\n'
    "    await _startup_datasources(app, settings)\n"
    "asyncio.exceptions.CancelledError\n"
)


def _log_event(text: str, logger: str = "uvicorn.error") -> dict:
    return {
        "level": "error",
        "logger": logger,
        "logentry": {"message": text, "formatted": text, "params": []},
    }


@pytest.fixture(autouse=True)
def _isolated_state():
    token = tracing._current.set(None)  # no trace leaked from another test
    yield
    tracing._current.reset(token)
    lifecycle._set_phase(LifespanPhase.IDLE)
    lifecycle.reset_shutdown()


class TestLifespanShutdownNoise:
    def test_dropped_while_stopping(self) -> None:
        lifecycle._set_phase(LifespanPhase.STOPPING)
        event = _log_event(SHUTDOWN_TRACEBACK)
        assert event_is_lifespan_shutdown_cancel(event, {}) is True
        assert before_send(event, {}) is None

    @pytest.mark.parametrize(
        "phase", [LifespanPhase.IDLE, LifespanPhase.STARTING, LifespanPhase.RUNNING]
    )
    def test_kept_outside_shutdown(self, phase: LifespanPhase) -> None:
        lifecycle._set_phase(phase)
        event = _log_event(SHUTDOWN_TRACEBACK)
        assert before_send(event, {}) is event

    def test_startup_cancel_is_a_real_failure(self) -> None:
        lifecycle._set_phase(LifespanPhase.STARTING)
        event = _log_event(STARTUP_TRACEBACK)
        assert event_is_lifespan_shutdown_cancel(event, {}) is False
        assert before_send(event, {}) is event

    def test_cancelled_request_during_shutdown_is_kept(self) -> None:
        lifecycle._set_phase(LifespanPhase.STOPPING)
        exc = asyncio.CancelledError()
        event = {
            "exception": {
                "values": [
                    {
                        "type": "CancelledError",
                        "value": "Task cancelled, timeout graceful shutdown exceeded",
                        "stacktrace": {"frames": [{"function": "convert"}]},
                    }
                ]
            }
        }
        assert before_send(event, {"exc_info": (type(exc), exc, None)}) is event

    def test_real_error_mentioning_lifespan_is_kept(self) -> None:
        lifecycle._set_phase(LifespanPhase.STOPPING)
        event = _log_event(
            "RuntimeError: lifespan shutdown failed: mongo close timed out"
        )
        assert before_send(event, {}) is event

    def test_exception_frames_form(self) -> None:
        lifecycle._set_phase(LifespanPhase.STOPPING)
        exc = asyncio.CancelledError()
        event = {
            "exception": {
                "values": [
                    "not-a-dict",
                    {
                        "type": "CancelledError",
                        "value": "",
                        "stacktrace": {"frames": ["x", {"function": "lifespan"}]},
                    },
                ]
            },
            "message": 42,
            "logentry": "not-a-dict",
        }
        assert event_is_lifespan_shutdown_cancel(
            event, {"exc_info": (type(exc), exc, None)}
        )


def _handler_records(exc: Exception) -> list[logging.LogRecord]:
    """Build the two records general_exception_handler logs for one failure."""
    tb = "".join(traceback.format_tb(exc.__traceback__))
    return [
        logging.LogRecord(
            HANDLER_LOGGER,
            logging.ERROR,
            "handlers.py",
            216,
            "Exception: %s %s",
            (tb, exc),
            None,
        ),
        logging.LogRecord(
            HANDLER_LOGGER,
            logging.ERROR,
            "handlers.py",
            217,
            "Exception on request: %s",
            (httpx.URL("http://ai-toolkit:8000/api/ai/v1/convert"),),
            None,
        ),
    ]


def _event_from_record(record: logging.LogRecord) -> dict:
    """Shape of a LoggingIntegration message event."""
    return {
        "level": "error",
        "logger": record.name,
        "logentry": {
            "message": record.msg,
            "formatted": record.getMessage(),
            "params": list(record.args or ()),
        },
    }


def _status_error() -> httpx.HTTPStatusError:
    request = httpx.Request("GET", PRESIGNED)
    response = httpx.Response(404, request=request)
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        return exc
    raise AssertionError("unreachable")


class TestDuplicateHandlerLogs:
    def test_both_duplicates_are_dropped(self) -> None:
        for record in _handler_records(_status_error()):
            event = _event_from_record(record)
            assert event_is_duplicate_handler_log(event, {"log_record": record})
            assert before_send(event, {"log_record": record}) is None

    def test_event_without_hint(self) -> None:
        for record in _handler_records(_status_error()):
            assert event_is_duplicate_handler_log(_event_from_record(record), None)

    def test_template_replaced_by_log_scrubbing_still_matches_prefix(self) -> None:
        tb_record = _handler_records(_status_error())[0]
        tb_record.msg, tb_record.args = tb_record.getMessage(), ()
        assert event_is_duplicate_handler_log(
            _event_from_record(tb_record), {"log_record": tb_record}
        )
        event = _event_from_record(tb_record)
        event["logentry"]["message"] = REDACTED
        assert event_is_duplicate_handler_log(event, None)

    @pytest.mark.parametrize(
        ("template", "args"),
        [
            ("MongoDB error on %s: %s", ("http://x/convert", "timeout")),
            ("MongoDB error (from exception chain): %s", ("timeout",)),
            ("Redis error on %s", ("http://x/convert",)),
            ("request_validation_exception: %s %s", ("http://x/convert", "bad")),
        ],
    )
    def test_other_lines_of_the_handler_module_are_kept(
        self, template: str, args: tuple
    ) -> None:
        record = logging.LogRecord(
            HANDLER_LOGGER, logging.ERROR, "handlers.py", 1, template, args, None
        )
        event = _event_from_record(record)
        assert before_send(event, {"log_record": record}) is event
        assert not event_is_duplicate_handler_log(event, None)

    def test_same_text_from_another_logger_is_kept(self) -> None:
        record = logging.LogRecord(
            "apps.converter.routes",
            logging.ERROR,
            "routes.py",
            1,
            "Exception on request: %s",
            ("x",),
            None,
        )
        event = _event_from_record(record)
        assert before_send(event, {"log_record": record}) is event
        assert not event_is_duplicate_handler_log(event, None)

    def test_record_with_exc_info_is_kept(self) -> None:
        exc = _status_error()
        record = logging.LogRecord(
            HANDLER_LOGGER,
            logging.ERROR,
            "handlers.py",
            1,
            "Exception on request: %s",
            ("x",),
            (type(exc), exc, exc.__traceback__),
        )
        assert not event_is_duplicate_handler_log({}, {"log_record": record})

    def test_exception_event_from_handler_logger_is_kept(self) -> None:
        event = _event_from_record(_handler_records(_status_error())[1])
        event["exception"] = {"values": [{"type": "HTTPStatusError"}]}
        assert not event_is_duplicate_handler_log(event, None)
        event.pop("exception")
        event["logentry"] = "broken"
        assert not event_is_duplicate_handler_log(event, None)

    def test_unformattable_record_is_kept(self) -> None:
        record = logging.LogRecord(
            HANDLER_LOGGER, logging.ERROR, "handlers.py", 1, "%d", ("x",), None
        )
        assert not event_is_duplicate_handler_log({}, {"log_record": record})


class TestAppTraceTag:
    def test_active_trace_context(self) -> None:
        event: dict = {}
        with trace_scope(TRACE):
            before_send(event, {})
        assert event["tags"][APP_TRACE_TAG] == TRACE

    def test_log_record_extra(self) -> None:
        event = {"extra": {"trace_id": TRACE}, "tags": {"release": "x"}}
        before_send(event, {})
        assert event["tags"] == {"release": "x", APP_TRACE_TAG: TRACE}

    @pytest.mark.parametrize(
        "headers",
        [
            {"X-Trace-ID": TRACE, "accept": "*/*"},
            [["accept", "*/*"], ["x-trace-id", TRACE]],
        ],
    )
    def test_request_header_after_middleware_returned(self, headers: object) -> None:
        event = {"extra": {"trace_id": "-"}, "request": {"headers": headers}}
        before_send(event, {})
        assert event["tags"][APP_TRACE_TAG] == TRACE

    def test_list_tags_and_missing_or_invalid_ids(self) -> None:
        event = {
            "tags": [["release", "x"]],
            "request": {"headers": {"x-trace-id": TRACE}},
        }
        before_send(event, {})
        assert event["tags"] == [["release", "x"], [APP_TRACE_TAG, TRACE]]
        assert (
            event_trace_id({"request": {"headers": {"x-trace-id": "evil\r\n"}}}) is None
        )
        assert event_trace_id({"request": {"headers": "garbage"}}) is None
        assert event_trace_id({}) is None
        untagged: dict = {"tags": "odd"}
        before_send(untagged, {})
        assert untagged["tags"] == "odd"


class TestScrubAndSize:
    def test_request_failure_event_carries_no_credentials(self) -> None:
        """Shape of AI-TOOLKIT-9/B: exception, frame locals, breadcrumbs, request."""
        event = {
            "message": f"poll failed {BOT_URL}",
            "exception": {
                "values": [
                    {
                        "type": "HTTPStatusError",
                        "value": f"Client error '404 Not Found' for url '{PRESIGNED}'",
                        "stacktrace": {
                            "frames": [
                                {
                                    "function": "download_by_storage_uri",
                                    "vars": {
                                        "url": f"'{PRESIGNED}'",
                                        "headers": {
                                            "authorization": "Bearer AAH3xY_example-TokenValue987"
                                        },
                                    },
                                }
                            ]
                        },
                    }
                ]
            },
            "breadcrumbs": {
                "values": [
                    {
                        "category": "httpx",
                        "message": f'HTTP Request: GET {PRESIGNED} "HTTP/1.1 404 Not Found"',
                        "data": {"trace_id": TRACE},
                    },
                    {
                        "category": "httplib",
                        "data": {
                            "url": PRESIGNED.split("?")[0],
                            "http.query": PRESIGNED.split("?")[1],
                        },
                    },
                ]
            },
            "request": {
                "url": "http://ai-toolkit:8000/api/ai/v1/transcribes/x/webhook",
                "query_string": "token=s3cr3tW3bh00k",
                "headers": {"X-Api-Key": "EXAMPLEKEYID1234ABCD", "x-trace-id": TRACE},
            },
        }
        result = before_send(event, {})
        assert result is event
        text = json.dumps(event)
        assert [s for s in SECRETS if s in text] == []
        assert "s3cr3tW3bh00k" not in text
        assert "rfs.uln.me/test/media/760ff5b7" in text
        assert event["tags"][APP_TRACE_TAG] == TRACE
        assert TRIMMED_TAG not in event["tags"]

    def test_oversized_event_loses_locals_but_keeps_the_exception(self) -> None:
        event = {
            "exception": {
                "values": [
                    {
                        "type": "HTTPStatusError",
                        "value": "404",
                        "stacktrace": {
                            "frames": [
                                {
                                    "function": "convert",
                                    "vars": {"body": "x" * 2_000_000},
                                }
                            ]
                        },
                    },
                    "skip",
                ]
            },
            "threads": {"values": [{"stacktrace": {"frames": [{"vars": {"a": 1}}]}}]},
        }
        assert before_send(event, {}) is event
        frame = event["exception"]["values"][0]["stacktrace"]["frames"][0]
        assert "vars" not in frame
        assert frame["function"] == "convert"
        assert event["tags"][TRIMMED_TAG] == "local_vars"
        assert len(json.dumps(event)) < MAX_EVENT_CHARS

    def test_oversized_breadcrumbs_are_cut_to_the_latest(self) -> None:
        crumbs = [{"message": f"{index} " + "y" * 50_000} for index in range(60)]
        event = {"breadcrumbs": {"values": crumbs}}
        shrink_oversized_event(event)
        kept = event["breadcrumbs"]["values"]
        assert len(kept) == 30
        assert kept[-1]["message"].startswith("59 ")
        assert event["tags"][TRIMMED_TAG] == "local_vars,breadcrumbs"

    def test_breadcrumb_and_transaction_hooks_scrub(self) -> None:
        crumb = {
            "category": "httplib",
            "data": {"url": BOT_URL, "http.query": "Signature=my1zZkNDE%3D"},
        }
        assert before_breadcrumb(crumb, {}) is crumb
        assert "AAH3xY" not in json.dumps(crumb)
        assert "my1zZkNDE" not in json.dumps(crumb)
        transaction = {"spans": [{"description": f"GET {PRESIGNED}"}]}
        assert before_send_transaction(transaction, {}) is transaction
        assert "EXAMPLEKEYID1234ABCD" not in json.dumps(transaction)


class TestHookFailure:
    """sentry-sdk drops an event whose before_send raises; ours must not."""

    @pytest.fixture(autouse=True)
    def _visible_logger(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Another test's dictConfig may have disabled existing loggers.
        monkeypatch.setattr(sentry_filters.logger, "disabled", False)
        monkeypatch.setattr(sentry_filters.logger, "propagate", True)

    def _event(self) -> dict:
        return {
            "exception": {
                "values": [
                    {
                        "type": "HTTPStatusError",
                        "value": f"Client error '404 Not Found' for url '{PRESIGNED}'",
                    }
                ]
            },
            "breadcrumbs": {"values": [{"message": f"GET {BOT_URL}"}]},
        }

    def test_failing_step_still_sends_the_event_scrubbed(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        def broken(_event: object) -> None:
            raise KeyError("tags")

        monkeypatch.setattr(sentry_filters, "tag_app_trace_id", broken)
        event = self._event()
        with caplog.at_level(logging.WARNING, logger=sentry_filters.logger.name):
            assert before_send(event, {}) is event
        assert [s for s in SECRETS if s in json.dumps(event)] == []
        assert event["tags"][HOOK_ERROR_TAG] == "KeyError"
        assert "Sentry before_send failed (KeyError)" in caplog.text

    def test_event_that_cannot_be_scrubbed_is_dropped(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        def broken(_value: object) -> None:
            raise RecursionError

        monkeypatch.setattr(sentry_filters, "scrub_data", broken)
        with caplog.at_level(logging.WARNING, logger=sentry_filters.logger.name):
            assert before_send(self._event(), {}) is None
        assert "Sentry event dropped: it could not be scrubbed" in caplog.text
