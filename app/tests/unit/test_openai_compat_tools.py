"""A caller's own tools (Mirza's agent) pass through chat completions."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from apps.openai_compat import routes, services

TOOLS = [{"type": "function", "function": {"name": "library_list"}}]
CALLS = [
    {
        "id": "c1",
        "type": "function",
        "function": {"name": "library_list", "arguments": "{}"},
    }
]


async def ask(body: dict) -> tuple[dict, AsyncMock, AsyncMock]:
    upstream = MagicMock(status_code=200)
    upstream.json.return_value = {
        "choices": [
            {
                "message": {"content": None, "tool_calls": CALLS},
                "finish_reason": "tool_calls",
            }
        ],
        "model": "m",
        "usage": {
            "prompt_tokens": 9,
            "completion_tokens": 2,
            "total_tokens": 11,
            "prompt_tokens_details": {"cached_tokens": 5},
        },
    }
    request = SimpleNamespace(headers={}, json=AsyncMock(return_value=body))
    user = SimpleNamespace(uid="u1", tenant_id="t", workspace_id="w")
    with (
        patch.object(
            services, "post_chat_completion_unchecked", AsyncMock(return_value=upstream)
        ) as post,
        patch.object(services.finance, "check_quota_or_error", AsyncMock()),
        patch.object(services.finance, "meter_cost", AsyncMock()) as meter,
        patch.object(
            services.free_engine, "should_fallback", AsyncMock(return_value=True)
        ),
    ):
        reply = await routes.chat_completions(request, user)
    return json.loads(reply.body), post, meter


@pytest.mark.unit
@pytest.mark.asyncio
async def test_own_tools_reach_the_model_and_calls_come_back_charged() -> None:
    messages = [{"role": "user", "content": "hi"}]
    body, post, meter = await ask({
        "user_id": "u1",
        "model": "m",
        "messages": messages,
        "tools": TOOLS,
        "tool_choice": "auto",
    })
    sent = post.await_args.args[0]
    assert sent["tools"] == TOOLS
    assert sent["tool_choice"] == "auto"
    # No date note and no web search tool of ours; never the free tier.
    assert sent["messages"] == messages
    choice = body["choices"][0]
    assert choice["message"]["tool_calls"] == CALLS
    assert choice["finish_reason"] == "tool_calls"
    assert body["usage"]["prompt_tokens_details"] == {"cached_tokens": 5}
    assert meter.await_args.args[0] == "u1"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_other_callers_tools_stay_out_as_before() -> None:
    messages = [{"role": "user", "content": "hi"}]
    with patch.object(services, "handle_non_stream_chat", AsyncMock()) as handle:
        await routes.chat_completions(
            SimpleNamespace(
                headers={},
                json=AsyncMock(return_value={"messages": messages, "tools": TOOLS}),
            ),
            SimpleNamespace(uid="u1", tenant_id="t", workspace_id="w"),
        )
    assert "tools" not in handle.await_args.args[0]
    assert handle.await_args.kwargs["web_search"] is True
