"""The keyboard quality request body never reaches error reports."""

from utils.sentry_filters import before_send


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
