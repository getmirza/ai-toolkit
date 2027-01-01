"""Back-office sums of where the keyboard fell short."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from mongomock_motor import AsyncMongoMockClient

from apps.backoffice import shortfalls
from apps.dictation import quality_store
from tests.unit.backoffice_support import READ_SCOPE, as_caller, human

pytestmark = pytest.mark.unit
# Friday 1 Jan 2027, evening in Tehran: the week began on Saturday 26 December.
NOW = datetime(2027, 1, 1, 18, 0, tzinfo=UTC)
WEEK_START = datetime(2026, 12, 25, 20, 30, tzinfo=UTC)


@pytest.fixture
async def windows(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Empty keyboard windows in memory."""
    coll = AsyncMongoMockClient()["quality"]["windows"]

    async def collection() -> Any:
        return coll

    monkeypatch.setattr(quality_store, "collection", collection)
    return coll


def typing(session: str, at: datetime, version: str = "1.2.15", **counts: int) -> Any:
    zero = dict.fromkeys(
        (
            "auto_applied",
            "auto_reversed",
            "swipe_attempts",
            "swipe_retry",
            "swipe_manual",
            "swipe_corrected",
            "voice_manual",
        ),
        0,
    )
    return {
        "kind": "typing",
        "session_id": session,
        "model": "A",
        "app_version": version,
        "created_at": at,
        **zero,
        **counts,
    }


def voice(session: str, at: datetime) -> Any:
    return {
        "kind": "voice",
        "session_id": session,
        "model": "B",
        "app_version": "1.2.15",
        "created_at": at,
    }


async def test_sums_carry_their_total_and_sessions(windows: Any) -> None:
    day = NOW - timedelta(days=1)
    await windows.insert_many([
        typing("s1", day, auto_applied=8, auto_reversed=2),
        typing(
            "s1",
            day,
            auto_applied=2,
            swipe_attempts=5,
            swipe_retry=1,
            swipe_corrected=1,
        ),
        typing("s2", day, "1.2.9", swipe_attempts=5, swipe_manual=2, voice_manual=1),
        voice("s2", day),
        voice("s3", day),
        # A trial version and an older day are not in the period.
        typing("s4", day, "1.2.16-alpha2", auto_applied=100, auto_reversed=100),
        typing("s5", NOW - timedelta(days=9), auto_applied=50),
    ])
    kinds = (await shortfalls.shortfalls(7, NOW))["kinds"]
    assert kinds["restored"]["total"] == {
        "missed": 2,
        "parts": {"auto_reversed": 2},
        "of": 10,
        "sessions": 1,
        "models": 1,
    }
    swipe = kinds["swipe"]["total"]
    assert (swipe["missed"], swipe["of"], swipe["sessions"]) == (4, 10, 2)
    assert swipe["parts"] == {
        "swipe_retry": 1,
        "swipe_manual": 2,
        "swipe_corrected": 1,
    }
    spoken = kinds["voice"]["total"]
    assert (spoken["missed"], spoken["of"], spoken["sessions"]) == (1, 2, 2)
    assert [row["version"] for row in kinds["swipe"]["versions"]] == ["1.2.15", "1.2.9"]
    assert [row["of"] for row in kinds["swipe"]["versions"]] == [5, 5]


async def test_weeks_begin_on_saturday_in_tehran(windows: Any) -> None:
    second = timedelta(seconds=1)
    await windows.insert_many([
        # A trial version came first: counting began with the released one.
        typing("t", WEEK_START - timedelta(days=17), "1.2.8-alpha1", auto_applied=9),
        typing("s0", WEEK_START - timedelta(days=10), auto_applied=1),
        typing("s1", WEEK_START - second, auto_applied=3),
        typing("s2", WEEK_START, auto_applied=4),
    ])
    weeks = (await shortfalls.shortfalls(7, NOW))["kinds"]["restored"]["weeks"]
    assert [(row["start"], row["of"], row["partial"]) for row in weeks] == [
        (WEEK_START, 4, True),  # still running
        (WEEK_START - timedelta(days=7), 3, False),
        (WEEK_START - timedelta(days=14), 1, True),  # counting began inside it
    ]


async def test_nothing_recorded_is_empty_not_an_error(windows: Any) -> None:
    data = await shortfalls.shortfalls(7, NOW)
    assert data["began"] is None
    assert data["kinds"]["swipe"]["total"]["of"] == 0
    assert data["kinds"]["swipe"]["weeks"] == []


async def test_staff_only_and_no_session_or_model(client, windows, cleanup) -> None:
    await windows.insert_one(typing("secret-session", datetime.now(UTC)))
    url = "/backoffice/problems/shortfalls"
    with as_caller(human()):
        assert (await client.get(url)).status_code == 403
    with as_caller(human(READ_SCOPE)):
        answer = await client.get(url)
    assert answer.status_code == 200, answer.text
    assert "secret-session" not in answer.text
