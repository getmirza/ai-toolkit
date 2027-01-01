"""Back-office list of the places the keyboard did not serve the person."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from mongomock_motor import AsyncMongoMockClient

from apps.backoffice import word_misses
from apps.dictation import words
from tests.unit.backoffice_support import READ_SCOPE, api_key, as_caller, human

pytestmark = pytest.mark.unit
URL = "/backoffice/problems/words"


@pytest.fixture
async def store(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Empty word collections in memory."""
    database = AsyncMongoMockClient()["words"]

    async def events() -> Any:
        return database["events"]

    async def misses() -> Any:
        return database["misses"]

    monkeypatch.setattr(words, "collection", events)
    monkeypatch.setattr(words, "misses", misses)
    return database


def row(report: str, days: float = 0.1, **fields: Any) -> dict[str, Any]:
    return {
        "report_id": report,
        "created_at": datetime.now(UTC) - timedelta(days=days),
        **fields,
    }


def restore(report: str, typed: str, suggested: str, days: float = 0.1) -> Any:
    return row(report, days, kind="restore", typed=typed, suggested=suggested)


def no_offer(report: str, word: str, letters: int, days: float = 0.1) -> Any:
    return row(
        report,
        days,
        kind="no_offer",
        word=word,
        letters=letters,
        offered_at=None,
        strips=[{"letters": letters, "words": [f"w{days}"]}],
        app_version="1.2.17",
    )


async def read(client: httpx.AsyncClient, days: int = 7) -> dict[str, Any]:
    with as_caller(human(READ_SCOPE)):
        answer = await client.get(URL, params={"days": days})
    assert answer.status_code == 200, answer.text
    return answer.json()


async def test_taken_back_corrections_rank_by_phones(client, store, cleanup) -> None:
    await store["events"].insert_many([
        *[restore("a", "میخام", "می‌خواهم") for _ in range(5)],
        restore("a", "لاگین", "لایک"),
        restore("b", "لاگین", "لایک"),
        restore("b", "قدیمی", "قدیم", days=20),
        row("a", kind="auto_correct", typed="x", suggested="y"),
        row("a", kind="pick", typed="x", suggested="y"),
    ])
    data = await read(client)
    restored = data["kinds"]["restored"]
    assert (restored["count"], restored["installs"]) == (7, 2)
    assert [(i["typed"], i["count"], i["installs"]) for i in restored["items"]] == [
        ("لاگین", 2, 2),
        ("میخام", 5, 1),
    ]
    assert data["corrections"] == {"count": 1, "installs": 1}
    assert data["recording"] is False
    assert "report_id" not in str(data)
    # With its zone: without one a browser in Tehran reads it 3.5 hours off.
    assert datetime.fromisoformat(restored["items"][0]["last_at"]).tzinfo
    # Whole minutes, so two rows of one phone's batch cannot be matched.
    assert datetime.fromisoformat(restored["items"][0]["last_at"]).microsecond == 0


async def test_words_split_at_five_letters_with_newest_list(
    client, store, cleanup
) -> None:
    await store["misses"].insert_many([
        no_offer("a", "ژله", 3),
        no_offer("a", "نگارستان", 8, days=2),
        no_offer("b", "نگارستان", 8, days=1),
    ])
    kinds = (await read(client))["kinds"]
    assert [i["word"] for i in kinds["never"]["items"]] == ["ژله"]
    assert kinds["never"]["count"] == 1
    (late,) = kinds["late"]["items"]
    assert (late["word"], late["count"], late["installs"]) == ("نگارستان", 2, 2)
    assert late["strips"] == [{"letters": 8, "words": ["w1"]}]


async def test_swipes_and_voice_come_one_by_one_newest_first(
    client, store, cleanup
) -> None:
    await store["misses"].insert_many([
        row("a", 2, kind="swipe_fix", chosen="اول", path=[[0, 0, 0], [9, 9, 9]]),
        row("a", 1, kind="swipe_fix", chosen="دوم", path=[[0, 0, 0], [9, 9, 9]]),
        row("a", 1, kind="voice_fix", before="", after="سلام"),
    ])
    data = await read(client)
    assert data["recording"] is True
    assert [i["chosen"] for i in data["kinds"]["swipe"]["items"]] == ["دوم", "اول"]
    assert data["kinds"]["voice"]["items"][0]["after"] == "سلام"
    at = data["kinds"]["voice"]["items"][0]["created_at"]
    assert datetime.fromisoformat(at).tzinfo
    assert "report_id" not in str(data)


async def test_only_a_signed_in_person_reads_words(client, store, cleanup) -> None:
    with as_caller(api_key("admin:ai/*")):
        assert (await client.get(URL)).status_code == 403
    with as_caller(human()):
        assert (await client.get(URL)).status_code == 403


async def test_a_cut_list_says_so(client, store, cleanup, monkeypatch) -> None:
    monkeypatch.setattr(word_misses, "MAX_SINGLES", 2)
    await store["misses"].insert_many([
        row("a", kind="voice_fix", id="secret-id", before="", after="x")
        for _ in range(3)
    ])
    data = await read(client)
    voice = data["kinds"]["voice"]
    assert (voice["count"], len(voice["items"]), voice["truncated"]) == (3, 2, True)
    assert data["kinds"]["swipe"]["truncated"] is False
    assert "secret-id" not in str(data)
