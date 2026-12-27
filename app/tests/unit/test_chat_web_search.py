"""
Chat answers know today's date and can search the web (owner, 2026-11-01).

The model decides when to search. Searches go through the model router's
search API: Brave first, Exa once when Brave fails. Search is not charged to the
user for now; its cost is only logged.
"""

from __future__ import annotations

import json
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

import httpx
import pytest

from apps.openai_compat import services as openai_services
from apps.openai_compat import web_search

TEHRAN = ZoneInfo("Asia/Tehran")
NOW = datetime(2026, 11, 1, 12, 30, tzinfo=TEHRAN)


def _reply(content: str | None = None, calls: list[str] | None = None) -> MagicMock:
    message: dict = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = [
            {
                "id": f"call_{i}",
                "type": "function",
                "function": {
                    "name": "web_search",
                    "arguments": json.dumps({"query": q}),
                },
            }
            for i, q in enumerate(calls)
        ]
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {
        "choices": [{"message": message, "finish_reason": "stop"}],
        "model": "codex/gpt-6.1-sol",
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    return resp


def _found(query: str = "q", provider: str = "exa-search") -> web_search.SearchRecord:
    return web_search.SearchRecord(
        query=query,
        provider=provider,
        results=[
            {
                "title": "Alanchand",
                "url": "https://alanchand.com/usd",
                "snippet": "۲۷۲٬۹۰۰",
            }
        ],
        cost_usd=0.007,
    )


async def _chat(posts: list[MagicMock], search: AsyncMock, **kwargs: object):
    post = AsyncMock(side_effect=posts)
    meter = AsyncMock()
    with (
        patch("apps.openai_compat.services.post_chat_completion_unchecked", post),
        patch(
            "apps.openai_compat.services.finance.check_quota", new_callable=AsyncMock
        ),
        patch("apps.openai_compat.services.finance.meter_cost", meter),
        patch("apps.openai_compat.web_search.run_search", search),
        patch("apps.openai_compat.web_search.tehran_now", return_value=NOW),
        patch(
            "apps.openai_compat.search_budget.has_room",
            AsyncMock(return_value=True),
        ),
    ):
        result = await openai_services.handle_non_stream_chat(
            {
                "model": "mirza-chat",
                "messages": [{"role": "user", "content": "قیمت دلار امروز؟"}],
            },
            user_id="u1",
            model="mirza-chat",
            **kwargs,
        )
    return json.loads(result.body), post, meter


# --- today's date -----------------------------------------------------------


@pytest.mark.parametrize(
    ("gregorian", "jalali"),
    [
        ((2026, 11, 1), (1405, 8, 10)),
        ((2025, 3, 21), (1404, 1, 1)),
        ((2026, 3, 20), (1404, 12, 29)),
    ],
)
def test_jalali_date(
    gregorian: tuple[int, int, int], jalali: tuple[int, int, int]
) -> None:
    assert web_search.to_jalali(*gregorian) == jalali


def test_date_note_names_today_in_both_calendars() -> None:
    note = web_search.date_note(NOW)
    assert "Sunday 1 November 2026" in note
    assert "یکشنبه ۱۰ آبان ۱۴۰۵" in note
    assert "12:30" in note


def test_date_note_joins_an_existing_system_message() -> None:
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"},
    ]
    out = web_search.with_date_note(messages, NOW)
    assert len(out) == 2
    assert out[0]["content"].startswith("Be brief.")
    assert "1 November 2026" in out[0]["content"]
    assert messages[0]["content"] == "Be brief."  # caller's list untouched


# --- the search loop ------------------------------------------------------------


async def test_question_that_needs_no_search_is_one_call() -> None:
    search = AsyncMock()
    data, post, _ = await _chat([_reply("یه شعر")], search, web_search=True)
    assert data["choices"][0]["message"]["content"] == "یه شعر"
    search.assert_not_awaited()
    sent = post.await_args.args[0]
    assert sent["tools"][0]["function"]["name"] == "web_search"
    assert "1 November 2026" in sent["messages"][0]["content"]


async def test_model_searches_then_answers_with_results() -> None:
    search = AsyncMock(return_value=_found("قیمت دلار ۱۰ آبان ۱۴۰۵"))
    posts = [
        _reply(calls=["قیمت دلار ۱۰ آبان ۱۴۰۵"]),
        _reply("۲۷۲٬۹۰۰ تومان\nمنابع: alanchand.com"),
    ]
    data, post, meter = await _chat(posts, search, web_search=True)

    assert data["choices"][0]["message"]["content"].startswith("۲۷۲٬۹۰۰")
    search.assert_awaited_once_with("قیمت دلار ۱۰ آبان ۱۴۰۵", user_id="u1")
    second = post.await_args_list[1].args[0]["messages"]
    assert second[-2]["tool_calls"][0]["id"] == "call_0"
    assert second[-1]["role"] == "tool"
    assert "https://alanchand.com/usd" in second[-1]["content"]
    # Both model calls are charged; the search itself is not.
    assert meter.await_count == 2
    assert data["web_searches"] == [
        {"query": "قیمت دلار ۱۰ آبان ۱۴۰۵", "provider": "exa-search", "results": 1}
    ]


async def test_failed_search_is_told_to_the_model() -> None:
    failed = web_search.SearchRecord(
        query="q", error="exa-search: timeout; brave-search: 503"
    )
    search = AsyncMock(return_value=failed)
    posts = [_reply(calls=["q"]), _reply("نتونستم جست‌وجو کنم")]
    _, post, _ = await _chat(posts, search, web_search=True)
    tool_msg = post.await_args_list[1].args[0]["messages"][-1]
    assert "unavailable" in tool_msg["content"]
    assert "could not" in tool_msg["content"]


async def test_searches_stop_at_the_limit_and_the_model_answers_without_tools() -> None:
    search = AsyncMock(return_value=_found())
    posts = [
        _reply(calls=["a", "b"]),
        _reply(calls=["c", "d"]),  # "d" is over the limit of 3
        _reply(calls=["e"]),  # still asking: answer without tools now
        _reply("جواب نهایی"),
    ]
    data, post, _ = await _chat(posts, search, web_search=True)

    assert search.await_count == web_search.MAX_SEARCHES == 3
    final = post.await_args_list[-1].args[0]
    assert "tools" not in final
    assert not [m for m in final["messages"] if m["role"] == "tool"]
    assert "https://alanchand.com/usd" in final["messages"][-1]["content"]
    assert data["choices"][0]["message"]["content"] == "جواب نهایی"


async def test_without_the_flag_nothing_changes() -> None:
    search = AsyncMock()
    data, post, _ = await _chat([_reply("hi")], search)
    sent = post.await_args.args[0]
    assert "tools" not in sent
    assert sent["messages"] == [{"role": "user", "content": "قیمت دلار امروز؟"}]
    assert "web_searches" not in data


# --- run_search: providers and logging -------------------------------------------


def _search_resp(status: int, body: dict) -> httpx.Response:
    return httpx.Response(
        status, json=body, request=httpx.Request("POST", "http://r/v1/search")
    )


@pytest.fixture
def budget():
    """Room under the daily cap (the cap itself: test_web_search_budget.py)."""
    with (
        patch.object(
            web_search.search_budget, "reserve", AsyncMock(return_value="day")
        ),
        patch.object(web_search.search_budget, "settle", AsyncMock()) as settle,
    ):
        yield settle


async def test_brave_first_then_exa_when_brave_fails(budget) -> None:
    ok = {
        "provider": "exa-search",
        "results": [{"title": "T", "url": "https://u", "snippet": "s" * 2000}],
        "usage": {"search_cost_usd": 0.007},
    }
    post = AsyncMock(
        side_effect=[_search_resp(502, {"error": "down"}), _search_resp(200, ok)]
    )
    client = MagicMock(post=post)
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=None)
    with (
        patch("apps.openai_compat.web_search.httpx.AsyncClient", return_value=client),
        patch("apps.openai_compat.web_search.logger") as log,
    ):
        record = await web_search.run_search("python release")

    assert [c.kwargs["json"]["provider"] for c in post.await_args_list] == [
        "brave-search",
        "exa-search",
    ]
    assert record.provider == "exa-search"
    assert record.error is None
    assert len(record.results[0]["snippet"]) == web_search.SNIPPET_CHARS
    log.warning.assert_called_once()
    assert log.info.call_args.args[0].startswith("web_search outcome=")
    assert "exa-search" in log.info.call_args.args
    budget.assert_awaited_once_with("day", 0.007)


async def test_all_providers_failing_is_a_warning_and_costs_nothing(budget) -> None:
    post = AsyncMock(side_effect=httpx.ConnectTimeout("slow"))
    client = MagicMock(post=post)
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=None)
    with (
        patch("apps.openai_compat.web_search.httpx.AsyncClient", return_value=client),
        patch("apps.openai_compat.web_search.logger") as log,
    ):
        record = await web_search.run_search("q")

    assert record.error is not None
    assert record.results == []
    assert post.await_count == len(web_search.SEARCH_PROVIDERS)
    assert "failed" in log.warning.call_args.args
    budget.assert_awaited_once_with("day", 0.0)


# --- the public route turns search on --------------------------------------------


async def test_route_turns_search_on_for_non_stream_chat() -> None:
    from apps.openai_compat import routes

    handler = AsyncMock(return_value="ok")
    request = MagicMock()
    request.json = AsyncMock(
        return_value={"messages": [{"role": "user", "content": "x"}]}
    )
    request.headers = {}
    user = MagicMock(workspace_id=None)
    with (
        patch.object(routes.services, "handle_non_stream_chat", handler),
        patch.object(routes, "require_user_id", return_value="u1"),
        patch.object(routes, "resolve_on_behalf_ids", return_value=("u1", None)),
        patch.object(routes, "is_free_fallback_denied", return_value=False),
    ):
        await routes.chat_completions(request, user)

    assert handler.await_args.kwargs["web_search"] is True
