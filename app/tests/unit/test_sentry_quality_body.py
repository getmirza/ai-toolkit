"""The keyboard quality request body never reaches error reports."""

import pytest

from utils.sentry_filters import before_send, before_send_transaction


def _event(url: str) -> dict:
    return {"request": {"url": url, "data": {"items": [{"text": "private"}]}}}


def test_quality_request_body_is_removed() -> None:
    event = before_send(_event("https://x.test/api/ai/v1/dictation/quality"), {})
    assert event is not None
    assert "data" not in event["request"]


def test_other_request_bodies_are_kept() -> None:
    event = before_send(_event("https://x.test/api/ai/v1/dictation/vocabulary"), {})
    assert event is not None
    assert "data" in event["request"]


@pytest.mark.parametrize(
    "path",
    [
        "dictation/words/events",
        "dictation/words/misses",
        "dictation/words/delete",
        "backoffice/problems/words",
    ],
)
@pytest.mark.parametrize("hook", [before_send, before_send_transaction])
def test_keyboard_words_never_reach_the_error_tracker(path, hook) -> None:
    event = _event(f"https://x.test/api/ai/v1/{path}?a=1")
    frame = {"function": "_store", "vars": {"body": "private"}}
    event["exception"] = {"values": [{"stacktrace": {"frames": [frame]}}]}
    sent = hook(event, {})
    assert sent is not None
    assert "private" not in str(sent)
