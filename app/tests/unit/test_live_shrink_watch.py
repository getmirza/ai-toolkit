"""The live-text shrink measure (owner, 17 Dec 2026): lengths only, no text."""

from apps.transcribe.realtime import LiveShrinkWatch


def fin(text: str) -> dict:
    return {"type": "final", "text": text}


def par(text: str) -> dict:
    return {"type": "partial", "text": text}


def test_growing_text_is_no_shrink() -> None:
    w = LiveShrinkWatch()
    assert w.apply([par("سلام")], 0.0) is None
    assert w.apply([par("سلام خوبی")], 0.1) is None
    assert w.apply([fin("سلام "), par("خوبی چطوری")], 0.2) is None
    assert w.summary()["shrinks"] == 0


def test_partial_that_shrinks_then_comes_back_is_measured() -> None:
    w = LiveShrinkWatch()
    w.apply([par("امروز رفتم بازار و خرید کردم")], 0.0)
    event = w.apply([par("امروز رفتم")], 0.2)
    assert event is not None and event["event"] == "shrink" and event["kind"] == "partial_only"
    assert w.apply([par("امروز رفتم بازار")], 0.4) is None
    back = w.apply([par("امروز رفتم بازار و خرید کردم")], 0.7)
    assert back == {"event": "recovered", "by": back["by"], "ms": 500}
    s = w.summary()
    assert s["shrinks"] == 1 and s["max_ms"] == 500 and not s["open"]


def test_final_alone_dropping_the_shown_tail_is_a_shrink() -> None:
    w = LiveShrinkWatch()
    w.apply([par("یک دو سه چهار پنج")], 0.0)
    event = w.apply([fin("یک دو ")], 0.1)
    assert event is not None and event["kind"] == "final_only"


def test_small_jitter_is_ignored() -> None:
    w = LiveShrinkWatch()
    w.apply([par("سلام دوست")], 0.0)
    assert w.apply([par("سلام دوس")], 0.1) is None


def test_messages_without_text_change_nothing() -> None:
    w = LiveShrinkWatch()
    w.apply([par("سلام")], 0.0)
    assert w.apply([{"type": "finished"}], 0.1) is None
