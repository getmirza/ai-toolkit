"""The free week: one 1-hour, 7-day package per user, the first time it is asked for."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager

import httpx
import pytest

from apps.transcribe import dictation_sub
from utils.billing import finance

pytestmark = pytest.mark.unit

SUMMARY = {
    "asset": "dictation_seconds",
    "units_left": "3600",
    "expire_at": "2026-11-25T10:00:00",
    "live_sessions": 0,
    "max_sessions": 2,
}


@pytest.fixture(autouse=True)
def _fresh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dictation_sub, "_TRIAL_DONE", set())
    monkeypatch.setattr(dictation_sub, "_TRIAL_RETRY_AT", {})
    monkeypatch.setattr(finance.Settings, "finance_api_key", "test-key")
    monkeypatch.setattr(finance, "resource_variant", None, raising=False)


def _saas(
    monkeypatch: pytest.MonkeyPatch, enrollment: Callable[[], httpx.Response]
) -> list[httpx.Request]:
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.endswith("/enrollments"):
            return enrollment()
        return httpx.Response(200, json=SUMMARY)

    @asynccontextmanager
    async def client() -> AsyncGenerator[httpx.AsyncClient]:
        async with httpx.AsyncClient(
            base_url="https://saas.test/api/saas/v1/",
            transport=httpx.MockTransport(handle),
        ) as fake:
            yield fake

    monkeypatch.setattr(finance, "get_ufaas_client", client)
    return seen


def _grants(seen: list[httpx.Request]) -> list[dict]:
    return [json.loads(r.content) for r in seen if r.url.path.endswith("/enrollments")]


async def test_first_look_grants_one_free_week(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _saas(monkeypatch, lambda: httpx.Response(201, json={"uid": "e1"}))

    answer = await dictation_sub.summary("user-1", "ws-1")

    assert answer["active"] is True
    [grant] = _grants(seen)
    assert grant["user_id"] == "user-1"
    # Personal, not the team's: a gift to the person.
    assert "workspace_id" not in grant
    assert grant["bundles"] == [
        {"asset": "dictation_seconds", "quota": 3600, "unit": "second"}
    ]
    assert grant["duration"] == 7
    assert grant["acquisition_type"] == "promotion"
    assert grant["idempotency_key"] == "trial:dictation_seconds:user-1"
    # The grant comes before the summary, so the first look shows the hour.
    assert seen[0].url.path.endswith("/enrollments")


async def test_asked_once_per_user(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _saas(monkeypatch, lambda: httpx.Response(200, json={"uid": "e1"}))

    await dictation_sub.summary("user-1", None)
    await dictation_sub.summary("user-1", None)
    await dictation_sub.summary("user-2", None)

    assert [g["user_id"] for g in _grants(seen)] == ["user-1", "user-2"]


async def test_saas_down_does_not_break_the_summary_and_waits_before_trying_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _saas(monkeypatch, lambda: httpx.Response(502, text="bad gateway"))
    now = [1000.0]
    monkeypatch.setattr(dictation_sub.time, "monotonic", lambda: now[0])

    answer = await dictation_sub.summary("user-1", None)
    await dictation_sub.summary("user-1", None)
    assert answer["seconds_left"] == 3600
    assert len(_grants(seen)) == 1

    now[0] += dictation_sub.TRIAL_RETRY_SECONDS + 1
    await dictation_sub.summary("user-1", None)
    assert len(_grants(seen)) == 2


async def test_an_older_trial_with_other_terms_counts_as_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _saas(monkeypatch, lambda: httpx.Response(409, json={}))

    await dictation_sub.summary("user-1", None)
    await dictation_sub.summary("user-1", None)

    assert len(_grants(seen)) == 1


async def test_a_dictation_gets_the_trial_before_its_session_opens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []

    async def trial(user_id: str) -> None:
        order.append(f"trial:{user_id}")

    async def open_(*_: object) -> dict:
        order.append("open")
        return {
            "billing": "subscription",
            "units_available": "3600",
            "session_id": "s1",
        }

    async def no_ledger(*_: object) -> bool:
        return False

    monkeypatch.setattr(dictation_sub, "ensure_trial", trial)
    monkeypatch.setattr(dictation_sub, "_open", open_)
    monkeypatch.setattr(dictation_sub, "_in_this_ledger", no_ledger)

    decision = await dictation_sub.decide(
        "user-1", None, {"purpose": "dictation"}, coin_per_second=0.02
    )

    assert order == ["trial:user-1", "open"]
    assert decision.subscription is not None
