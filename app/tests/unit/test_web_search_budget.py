"""
Daily spend cap, logging and failure handling for chat web search.

Owner 2026-11-22: web search may cost at most $2 a day across all users.
The day's total lives in Mongo (a restart must not reset it). At the cap the
answer says live data could not be checked; it never fails. Every search is
one log line with numbers only: no query text, no result text.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

import httpx
import pytest

from apps.openai_compat import search_budget, web_search
from apps.openai_compat import services as openai_services

TEHRAN = ZoneInfo("Asia/Tehran")
NOW = datetime(2026, 11, 22, 23, 50, tzinfo=TEHRAN)
TOMORROW = datetime(2026, 11, 23, 0, 5, tzinfo=TEHRAN)
QUERY = "قیمت دلار امروز"


@pytest.fixture
async def spend(db):
    """Today's spend collection, empty, with the cap at $2."""
    del db
    collection = search_budget._collection()
    await collection.delete_many({})
    with (
        patch.object(search_budget.Settings, "web_search_daily_cap_usd", 2.0),
        patch.object(search_budget, "tehran_now", return_value=NOW),
    ):
        yield collection
    await collection.delete_many({})


def _resp(status: int, body: dict) -> httpx.Response:
    return httpx.Response(
        status, json=body, request=httpx.Request("POST", "http://r/v1/search")
    )


def _ok(provider: str = "brave-search", cost: float = 0.005) -> httpx.Response:
    return _resp(
        200,
        {
            "provider": provider,
            "results": [
                {"title": "tgju", "url": "https://tgju.org/usd", "snippet": "۲۷۱"},
                {"title": "alan", "url": "https://alanchand.com", "snippet": "۲۷۱"},
            ],
            "usage": {"search_cost_usd": cost},
        },
    )


def _client(post: AsyncMock) -> MagicMock:
    client = MagicMock(post=post)
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=None)
    return client


async def _search(post: AsyncMock, user_id: str | None = "u1"):
    with (
        patch(
            "apps.openai_compat.web_search.httpx.AsyncClient",
            return_value=_client(post),
        ),
        patch("apps.openai_compat.web_search.logger") as log,
    ):
        record = await web_search.run_search(QUERY, user_id=user_id)
    return record, log


def _event(log: MagicMock) -> str:
    """Return the one structured ``web_search`` line of a search."""
    lines = [
        c.args[0] % c.args[1:]
        for level in (log.info, log.warning, log.error)
        for c in level.call_args_list
        if c.args and c.args[0].startswith("web_search outcome=")
    ]
    assert len(lines) == 1, lines
    return lines[0]


async def _today(collection) -> dict:
    return await collection.find_one({"_id": "2026-11-22"}) or {}


# --- the daily cap ------------------------------------------------------------------


async def test_search_cost_is_added_to_todays_total(spend) -> None:
    record, _ = await _search(AsyncMock(return_value=_ok(cost=0.005)))

    assert record.error is None
    today = await _today(spend)
    assert today["spent_usd"] == pytest.approx(0.005)
    assert today["searches"] == 1


async def test_failed_search_costs_nothing(spend) -> None:
    record, _ = await _search(AsyncMock(side_effect=httpx.ConnectTimeout("slow")))

    assert record.error
    assert (await _today(spend))["spent_usd"] == pytest.approx(0.0)


async def test_at_the_cap_no_search_runs(spend) -> None:
    await spend.insert_one({"_id": "2026-11-22", "spent_usd": 1.995, "searches": 399})
    post = AsyncMock(return_value=_ok())

    record, log = await _search(post)

    post.assert_not_awaited()
    assert record.error == search_budget.CAPPED
    assert "could not check" in record.tool_text()
    assert "outcome=capped" in _event(log)
    assert (await _today(spend))["spent_usd"] == pytest.approx(1.995)


async def test_many_searches_at_once_never_pass_the_cap(spend) -> None:
    with patch.object(search_budget.Settings, "web_search_daily_cap_usd", 0.03):
        held = await asyncio.gather(*(search_budget.reserve() for _ in range(10)))

    assert sum(1 for h in held if h) == 3
    assert (await _today(spend))["spent_usd"] <= 0.03 + 1e-9


async def test_a_new_tehran_day_starts_from_zero(spend) -> None:
    await spend.insert_one({"_id": "2026-11-22", "spent_usd": 2.0, "searches": 400})
    assert await search_budget.has_room() is False

    with patch.object(search_budget, "tehran_now", return_value=TOMORROW):
        assert await search_budget.has_room() is True


async def test_database_error_means_no_search(spend) -> None:
    broken = MagicMock()
    broken.update_one = AsyncMock(side_effect=RuntimeError("mongo down"))
    broken.find_one = AsyncMock(side_effect=RuntimeError("mongo down"))
    post = AsyncMock(return_value=_ok())
    with patch.object(search_budget, "_collection", return_value=broken):
        assert await search_budget.has_room() is False
        record, log = await _search(post)

    post.assert_not_awaited()
    assert record.error
    assert "outcome=budget_error" in _event(log)


async def test_alert_gauges_follow_todays_total(spend) -> None:
    await spend.insert_one({"_id": "2026-11-22", "spent_usd": 1.61, "searches": 322})

    await search_budget.refresh_gauges()

    assert search_budget.SPEND_USD.value() == pytest.approx(1.61)
    assert search_budget.CAP_USD.value() == pytest.approx(2.0)


async def test_crossing_80_percent_is_logged_once(spend) -> None:
    await spend.insert_one({"_id": "2026-11-22", "spent_usd": 1.597, "searches": 1})
    with patch.object(search_budget, "logger") as log:
        await search_budget.settle(await search_budget.reserve(), 0.005)
        await search_budget.settle(await search_budget.reserve(), 0.005)

    crossings = [
        c for c in log.warning.call_args_list if "web_search_budget" in c.args[0]
    ]
    assert len(crossings) == 1
    assert "threshold=80" in crossings[0].args[0] % crossings[0].args[1:]


async def test_metrics_page_shows_todays_spend(spend) -> None:
    from server import server

    await spend.insert_one({"_id": "2026-11-22", "spent_usd": 0.42, "searches": 84})

    page = (await server.metrics()).body.decode()

    assert "mirza_toolkit_web_search_spend_usd 0.42" in page
    assert "mirza_toolkit_web_search_cap_usd 2" in page


# --- chat when the cap is reached ------------------------------------------------------


def _reply(content: str) -> MagicMock:
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {},
    }
    return resp


async def test_capped_chat_has_the_date_and_no_tool(spend) -> None:
    await spend.insert_one({"_id": "2026-11-22", "spent_usd": 2.0, "searches": 400})
    post = AsyncMock(return_value=_reply("نتوانستم قیمت زنده را ببینم"))
    with (
        patch("apps.openai_compat.services.post_chat_completion_unchecked", post),
        patch("apps.openai_compat.services.finance.check_quota", AsyncMock()),
        patch("apps.openai_compat.services.finance.meter_cost", AsyncMock()),
        patch("apps.openai_compat.web_search.tehran_now", return_value=NOW),
    ):
        result = await openai_services.handle_non_stream_chat(
            {"model": "mirza-chat", "messages": [{"role": "user", "content": QUERY}]},
            user_id="u1",
            model="mirza-chat",
            web_search=True,
        )

    assert result.status_code == 200
    sent = post.await_args.args[0]
    assert "tools" not in sent
    note = sent["messages"][0]["content"]
    assert "22 November 2026" in note
    assert "۱ آذر ۱۴۰۵" in note
    assert "could not check live data" in note


# --- providers: one retry, then degrade ------------------------------------------------


async def test_brave_first_and_one_retry_on_exa(spend) -> None:
    post = AsyncMock(side_effect=[_resp(503, {}), _ok("exa-search", 0.007)])

    record, log = await _search(post)

    assert [c.kwargs["json"]["provider"] for c in post.await_args_list] == [
        "brave-search",
        "exa-search",
    ]
    assert record.provider == "exa-search"
    assert "attempts=2" in _event(log)
    assert (await _today(spend))["spent_usd"] == pytest.approx(0.007)


async def test_both_providers_down_is_two_tries_then_no_search(spend) -> None:
    post = AsyncMock(side_effect=httpx.ReadTimeout("slow"))

    record, log = await _search(post)

    assert post.await_count == 2
    assert record.error and record.results == []
    assert "unavailable" in record.tool_text()
    assert "outcome=failed" in _event(log)


async def test_each_try_has_a_time_limit(spend) -> None:
    with patch("apps.openai_compat.web_search.httpx.AsyncClient") as client_cls:
        client_cls.return_value = _client(AsyncMock(return_value=_ok()))
        await web_search.run_search(QUERY, user_id="u1")
    timeout = client_cls.call_args.kwargs["timeout"]
    assert 0 < timeout <= 10


# --- the log line -------------------------------------------------------------------


async def test_log_line_has_numbers_and_no_text(spend) -> None:
    with patch("apps.openai_compat.web_search.get_trace_id", return_value="tr-9"):
        _, log = await _search(AsyncMock(return_value=_ok(cost=0.005)))

    line = _event(log)
    for part in (
        "outcome=ok",
        "provider=brave-search",
        "results=2",
        "cost_usd=0.0050",
        f"query_chars={len(QUERY)}",
        "user_id=u1",
        "trace_id=tr-9",
        "latency_ms=",
    ):
        assert part in line
    every_call = json.dumps([str(c) for c in log.mock_calls], ensure_ascii=False)
    assert QUERY not in every_call
    assert "tgju" not in every_call
