"""Keyboard word reports: POST /dictation/words/events and /delete (contract keyboard/WORD_REPORTING.md)."""

import json
import uuid

import httpx
import pytest
from fastapi import FastAPI

from apps.dictation import words

pytestmark = pytest.mark.unit

RID = str(uuid.uuid4())


class _Tomb:
    def __init__(self) -> None:
        self.ids: set[str] = set()

    async def find_one(self, q):
        return {"_id": q["_id"]} if q["_id"] in self.ids else None

    async def update_one(self, q, update, upsert=False):
        self.ids.add(q["_id"])


class _Db(dict):
    pass


class _Coll:
    def __init__(self) -> None:
        self.docs: list[dict] = []

    async def insert_many(self, docs, ordered=False):
        self.docs += docs

    async def delete_many(self, query):
        keep = [d for d in self.docs if d["report_id"] != query["report_id"]]
        removed = len(self.docs) - len(keep)
        self.docs = keep
        return type("R", (), {"deleted_count": removed})()


@pytest.fixture
def coll(monkeypatch):
    c = _Coll()

    async def fake():
        return c

    tomb = _Tomb()
    monkeypatch.setattr(words, "_client", {words.DATABASE: {"deleted_ids": tomb}})
    c.tomb = tomb
    monkeypatch.setattr(words, "collection", fake)
    c.misses = _Coll()

    async def fake_misses():
        return c.misses

    monkeypatch.setattr(words, "misses", fake_misses)
    monkeypatch.setattr(
        words, "GLOBAL_LIMITER", words.RateLimiter(limit=1000, window=60)
    )
    monkeypatch.setattr(words, "RATE_LIMITER", words.RateLimiter(limit=3, window=60))
    monkeypatch.setattr(
        words, "MISS_RATE_LIMITER", words.RateLimiter(limit=3, window=60)
    )
    return c


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(words.router, prefix="/dictation")
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://t"
    )


def _batch(**event):
    e = {
        "kind": "auto_correct",
        "typed": "تهارن",
        "suggested": "تهران",
        "chosen": "تهران",
        "at": 1,
    }
    e.update(event)
    return {"report_id": RID, "events": [e]}


async def test_accepts_a_batch_and_keeps_the_words(client, coll):
    r = await client.post("/dictation/words/events", json=_batch())
    assert r.status_code == 204
    assert coll.docs[0]["typed"] == "تهارن"
    assert set(coll.docs[0]) == {
        "report_id",
        "kind",
        "typed",
        "suggested",
        "chosen",
        "at",
        "created_at",
    }


@pytest.mark.parametrize("bad", ["ab12", "a b", "a@b", "x" * 33, "", "12"])
async def test_refuses_what_is_not_one_word(client, coll, bad):
    r = await client.post("/dictation/words/events", json=_batch(typed=bad))
    assert r.status_code == 422
    assert coll.docs == []
    assert bad not in r.text or bad == ""


async def test_refuses_unknown_fields_and_bad_ids(client, coll):
    b = _batch()
    b["events"][0]["text"] = "whole sentence"
    assert (await client.post("/dictation/words/events", json=b)).status_code == 422
    assert (
        await client.post(
            "/dictation/words/events", json={**_batch(), "report_id": "x"}
        )
    ).status_code == 422
    assert (
        await client.post(
            "/dictation/words/events", json={"report_id": RID, "events": []}
        )
    ).status_code == 422


async def test_half_space_apostrophe_and_hyphen_are_words(client, coll):
    r = await client.post(
        "/dictation/words/events",
        json=_batch(typed="می‌خرم", suggested="don't", chosen="well-known"),
    )
    assert r.status_code == 204


async def test_refuses_a_body_over_64kb(client, coll):
    big = {"report_id": RID, "events": [], "pad": "x" * (words.MAX_BODY_BYTES + 1)}
    r = await client.post(
        "/dictation/words/events",
        content=json.dumps(big),
        headers={"content-type": "application/json"},
    )
    assert r.status_code == 413


async def test_rate_limit_per_report_id(client, coll):
    codes = [
        (await client.post("/dictation/words/events", json=_batch(at=i))).status_code
        for i in range(5)
    ]
    assert codes == [204, 204, 204, 429, 429]


async def test_delete_removes_only_that_id_and_repeats_as_success(client, coll):
    other = str(uuid.uuid4())
    await client.post("/dictation/words/events", json=_batch())
    coll.docs.append({"report_id": other})
    assert (
        await client.post("/dictation/words/delete", json={"report_id": RID})
    ).status_code == 204
    assert [d["report_id"] for d in coll.docs] == [other]
    assert (
        await client.post("/dictation/words/delete", json={"report_id": RID})
    ).status_code == 204


async def test_a_storage_failure_asks_the_app_to_try_later(client, monkeypatch):
    async def boom():
        raise RuntimeError("down")

    monkeypatch.setattr(words, "collection", boom)
    r = await client.post("/dictation/words/events", json=_batch())
    assert r.status_code == 503


def test_access_log_drops_word_report_lines():
    import logging

    f = words._DropAccessLine()
    rec = lambda m: logging.LogRecord("uvicorn.access", 20, "", 0, m, None, None)  # ruff: ignore[lambda-assignment]
    assert not f.filter(
        rec('1.2.3.4:0 - "POST /api/ai/v1/dictation/words/events HTTP/1.1" 204')
    )
    assert f.filter(rec('1.2.3.4:0 - "POST /api/ai/v1/dictation/quality HTTP/1.1" 204'))


async def test_a_batch_retried_after_a_delete_is_not_stored(client, coll):
    assert (
        await client.post("/dictation/words/delete", json={"report_id": RID})
    ).status_code == 204
    assert (
        await client.post("/dictation/words/events", json=_batch())
    ).status_code == 204
    assert coll.docs == []


async def test_the_whole_endpoint_has_a_ceiling_whatever_the_report_ids(
    client, coll, monkeypatch
):
    monkeypatch.setattr(words, "GLOBAL_LIMITER", words.RateLimiter(limit=2, window=60))
    codes = []
    for _ in range(4):
        b = _batch()
        b["report_id"] = str(uuid.uuid4())
        codes.append((await client.post("/dictation/words/events", json=b)).status_code)
    assert codes == [204, 204, 429, 429]


async def test_a_bad_delete_is_refused_without_echo(client, coll):
    r = await client.post("/dictation/words/delete", json={"report_id": "secret-value"})
    assert r.status_code == 422
    assert "secret-value" not in r.text


NO_OFFER = {
    "kind": "no_offer",
    "word": "نگارستان",
    "letters": 8,
    "offered_at": None,
    "strips": [{"letters": 5, "words": ["نگار", "نگارش"]}],
}
SWIPE = {
    "kind": "swipe_fix",
    "written": "سلام",
    "guesses": ["سلام", "سالم"],
    "chosen": "سالن",
    "via": "typed",
    "path": [[100, 500, 0], [900, 480, 240]],
    "keys": [["س", 100, 500]],
}
VOICE = {
    "kind": "voice_fix",
    "before": "فردا ساعت ## می‌آیم",
    "after": "فردا ساعت ## می‌رسم",
    "ms": 900,
}


def _miss(event, **change):
    e = {"id": str(uuid.uuid4()), "at": 1, "lang": "fa", **event, **change}
    return {"report_id": RID, "app_version": "1.2.17-alpha1", "events": [e]}


@pytest.mark.parametrize("event", [NO_OFFER, SWIPE, VOICE])
async def test_keeps_a_miss_with_its_words_and_version(client, coll, event):
    r = await client.post("/dictation/words/misses", json=_miss(event))
    assert r.status_code == 204
    (doc,) = coll.misses.docs
    assert {k: doc[k] for k in event} == event
    assert doc["app_version"] == "1.2.17-alpha1"
    assert coll.docs == []


@pytest.mark.parametrize(
    ("event", "change"),
    [
        (NO_OFFER, {"word": "دو کلمه"}),
        (NO_OFFER, {"word": "ab12"}),
        (NO_OFFER, {"user_id": "u1"}),
        (SWIPE, {"path": [[1001, 0, 0], [1, 1, 1]]}),
        (SWIPE, {"path": [[1, 1, 1]] * 65}),
        (VOICE, {"before": "شماره ۰۹۱۲"}),
        (VOICE, {"after": "call 0912"}),
        (VOICE, {"after": "me@example"}),
        (VOICE, {"before": "https://x"}),
        (VOICE, {"before": "x" * 1001}),
        (VOICE, {"kind": "full_text"}),
    ],
)
async def test_refuses_a_miss_outside_the_contract(client, coll, event, change):
    r = await client.post("/dictation/words/misses", json=_miss(event, **change))
    assert r.status_code == 422
    assert coll.misses.docs == []


async def test_delete_takes_the_misses_too_and_a_late_batch_stays_out(client, coll):
    await client.post("/dictation/words/misses", json=_miss(SWIPE))
    await client.post("/dictation/words/delete", json={"report_id": RID})
    assert coll.misses.docs == []
    r = await client.post("/dictation/words/misses", json=_miss(SWIPE))
    assert r.status_code == 204
    assert coll.misses.docs == []


async def test_a_delete_during_the_insert_leaves_nothing(client, coll, monkeypatch):
    real = coll.misses.insert_many

    async def deleted_meanwhile(docs, ordered=False):
        coll.tomb.ids.add(RID)  # the delete ran after the first look
        await real(docs, ordered)

    monkeypatch.setattr(coll.misses, "insert_many", deleted_meanwhile)
    r = await client.post("/dictation/words/misses", json=_miss(SWIPE))
    assert r.status_code == 204
    assert coll.misses.docs == []


async def test_a_full_batch_of_long_dictations_is_taken(client, coll):
    batch = _miss(VOICE)
    batch["events"] = [
        {
            **batch["events"][0],
            "id": str(uuid.uuid4()),
            "before": "م" * 1000,
            "after": "ن" * 1000,
        }
        for _ in range(words.MAX_EVENTS)
    ]
    body = json.dumps(batch, ensure_ascii=False).encode()
    assert len(body) > words.MAX_BODY_BYTES
    r = await client.post("/dictation/words/misses", content=body)
    assert r.status_code == 204


async def test_many_misses_never_hold_back_the_corrections(client, coll):
    codes = [
        (await client.post("/dictation/words/misses", json=_miss(SWIPE))).status_code
        for _ in range(4)
    ]
    assert codes == [204, 204, 204, 429]
    r = await client.post("/dictation/words/events", json=_batch())
    assert r.status_code == 204


async def test_a_retry_after_a_delete_clears_what_was_left(client, coll):
    coll.tomb.ids.add(RID)
    coll.misses.docs.append({"report_id": RID})
    r = await client.post("/dictation/words/misses", json=_miss(SWIPE))
    assert r.status_code == 204
    assert coll.misses.docs == []
