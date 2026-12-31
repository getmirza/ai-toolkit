"""Tests for dropping HTTP 402 events before they reach Sentry."""

from __future__ import annotations

from types import SimpleNamespace

import httpx

from utils.sentry_filters import (
    before_send,
    drop_http_402_event,
    event_is_http_402,
    install_http_402_filter,
)


def _http_status_error(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://saas.example/usages")
    response = httpx.Response(status, request=request)
    return httpx.HTTPStatusError("error", request=request, response=response)


def test_detects_httpx_402() -> None:
    exc = _http_status_error(402)
    assert event_is_http_402({}, {"exc_info": (type(exc), exc, None)}) is True


def test_ignores_httpx_500() -> None:
    exc = _http_status_error(500)
    assert event_is_http_402({}, {"exc_info": (type(exc), exc, None)}) is False


def test_detects_wrapped_402_cause() -> None:
    cause = _http_status_error(402)
    wrapped = RuntimeError("Failed to meter")
    wrapped.__cause__ = cause
    assert event_is_http_402({}, {"exc_info": (type(wrapped), wrapped, None)}) is True


def test_detects_log_record_exc_info() -> None:
    exc = _http_status_error(402)
    record = SimpleNamespace(exc_info=(type(exc), exc, None))
    assert event_is_http_402({}, {"log_record": record}) is True


def test_detects_event_payload_payment_required() -> None:
    event = {
        "exception": {
            "values": [
                {
                    "type": "HTTPStatusError",
                    "value": "Client error '402 Payment Required'",
                }
            ]
        }
    }
    assert event_is_http_402(event, None) is True


def test_drop_processor_returns_none_for_402() -> None:
    exc = _http_status_error(402)
    assert drop_http_402_event({"ok": True}, {"exc_info": (type(exc), exc, None)}) is None


def test_drop_processor_keeps_other_events() -> None:
    event = {"ok": True}
    assert drop_http_402_event(event, {}) is event


def test_install_is_noop_without_active_sentry(monkeypatch: object) -> None:
    import utils.sentry_filters as sentry_filters

    class _Inactive:
        def is_active(self) -> bool:
            return False

    sentry_filters._INSTALLED = False
    monkeypatch.setattr("sentry_sdk.get_client", lambda: _Inactive())
    assert install_http_402_filter() is False


def test_status_code_reads_exception_attribute() -> None:
    from utils.sentry_filters import _status_code

    assert _status_code(None) is None
    assert _status_code(SimpleNamespace(status_code="402")) is None
    assert _status_code(SimpleNamespace(status_code=402)) == 402


def test_exception_from_hint_ignores_empty_and_non_exc() -> None:
    from utils.sentry_filters import _exception_from_hint

    assert _exception_from_hint(None) is None
    assert _exception_from_hint({"exc_info": ("x",)}) is None
    assert _exception_from_hint({"log_record": SimpleNamespace(exc_info=None)}) is None


def test_detects_non_dict_exception_values_and_httpstatus_text() -> None:
    event = {
        "exception": {
            "values": [
                "skip-me",
                {"type": "HTTPStatusError", "value": "402 from upstream"},
            ]
        }
    }
    assert event_is_http_402(event, None) is True


def test_install_returns_true_when_already_installed() -> None:
    import utils.sentry_filters as sentry_filters

    sentry_filters._INSTALLED = True
    try:
        assert install_http_402_filter() is True
    finally:
        sentry_filters._INSTALLED = False


def test_install_returns_false_when_sentry_missing(monkeypatch: object) -> None:
    import builtins

    import utils.sentry_filters as sentry_filters

    sentry_filters._INSTALLED = False
    real_import = builtins.__import__

    def _fake_import(name, *args, **kwargs):
        if name == "sentry_sdk":
            raise ImportError
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    assert install_http_402_filter() is False


def test_install_attaches_processor_when_sentry_active(monkeypatch: object) -> None:
    import utils.sentry_filters as sentry_filters

    class _Active:
        def is_active(self) -> bool:
            return True

    added: list[object] = []

    class _Scope:
        def add_event_processor(self, processor: object) -> None:
            added.append(processor)

    sentry_filters._INSTALLED = False
    monkeypatch.setattr("sentry_sdk.get_client", lambda: _Active())
    monkeypatch.setattr("sentry_sdk.get_global_scope", lambda: _Scope())
    try:
        assert install_http_402_filter() is True
        assert added == [sentry_filters.drop_http_402_event]
    finally:
        sentry_filters._INSTALLED = False


# ------------------------------------------------ expected user outcomes


def test_expected_outcome_names_match_real_classes() -> None:
    """Renaming an exception must not silently re-open its alerts."""
    from apps.transcribe.free_engine import (
        NoClearSpeechError,
        UnsupportedLanguageError,
    )
    from utils.sentry_filters import EXPECTED_OUTCOME_EXCEPTIONS

    real = {
        cls.__name__
        for cls in (NoClearSpeechError, UnsupportedLanguageError)
    }
    assert real == EXPECTED_OUTCOME_EXCEPTIONS


def test_user_outcomes_are_not_reported_but_real_errors_are() -> None:
    from apps.transcribe.free_engine import NoClearSpeechError
    from utils.sentry_filters import event_is_expected_user_outcome

    def hint(exc: BaseException) -> dict:
        return {"exc_info": (type(exc), exc, None)}

    assert event_is_expected_user_outcome({}, hint(NoClearSpeechError(0, 32.0)))
    assert event_is_expected_user_outcome(
        {"exception": {"values": [{"type": "NoClearSpeechError"}]}}, None
    )
    assert not event_is_expected_user_outcome({}, hint(TimeoutError("redis")))
    assert not event_is_expected_user_outcome({}, hint(RuntimeError("boom")))


def test_real_fault_raised_while_handling_a_user_outcome_is_kept() -> None:
    """A chained cause/context that is a user outcome must not hide the fault."""
    from utils.sentry_filters import event_is_expected_user_outcome

    event = {
        "exception": {
            "values": [{"type": "NoClearSpeechError"}, {"type": "ConnectionError"}]
        }
    }
    assert not event_is_expected_user_outcome(event, None)


def _logged(line: str) -> dict:
    return {"logger": "app", "logentry": {"message": "x %s", "formatted": line}}


def test_log_lines_that_differ_only_in_an_id_are_one_issue() -> None:
    lines = [
        "Realtime session failed session=9aa1578bd7004a1d reason=error_400",
        "Realtime session failed session=0bb1578bd7004a1e reason=error_400",
        "Realtime session failed session=0bb1578bd7004a1e reason=error_503",
        "Empty result for 01a2cc09-6dc1-7550-b1a4-5109bce68d9a",
        "Empty result for 01a2cc09-6dc1-7550-b1a4-5109bce68d9b",
    ]
    prints = [before_send(_logged(line), {})["fingerprint"] for line in lines]
    assert prints[0] == prints[1] != prints[2]
    assert prints[3] == prints[4]


def test_grouping_leaves_other_events_alone() -> None:
    assert "fingerprint" not in before_send(_logged("Mongo is down"), {})
    crash = {**_logged("task 9aa1578bd7004a1d"), "exception": {"values": []}}
    crash["exception"]["values"].append({"type": "KeyError", "value": "x"})
    assert "fingerprint" not in before_send(crash, {})
