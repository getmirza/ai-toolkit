"""
The automatic chat model ("mirza-chat") uses the cheap group's order.

Owner, 2026-11-01: plain chat (bot, app, chat threads) gets exactly the
cheap prompts' model list, in the same order. The list lives in
prompts/_chat.yaml and is walked like a prompt's own list; "mirza-chat" is
no longer sent to the router as a combo.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
import yaml

from server.config import Settings
from utils.integrations import openrouter as or_client

_REAL_CLIENT = httpx.AsyncClient
GATEWAY = "http://omniroute.test/v1"
PROMPTS_DIR = Path(__file__).resolve().parents[2] / "apps/language/promptic/prompts"
CHAT = PROMPTS_DIR / "_chat.yaml"

RATE_LIMITED = (429, {"error": {"message": "slow down", "type": "rate_limit_error"}})
GATEWAY_502 = (502, {"error": {"message": "Bad gateway"}})
UNKNOWN = (503, {"error": {"message": "not in this test"}})


def _models(path: Path) -> list[str]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))["models"]


def _ok(model: str, message: dict | None = None) -> tuple[int, dict]:
    return (
        200,
        {
            "id": f"chatcmpl-{model}",
            "model": model,
            "choices": [
                {"message": message or {"role": "assistant", "content": "سلام"}}
            ],
            "usage": {"total_tokens": 5},
        },
    )


def _sse(model: str, text: str):
    def reply(_request: httpx.Request) -> httpx.Response:
        events = [
            {"id": "gen", "model": model, "choices": [{"delta": {"content": text}}]},
            {
                "id": "gen",
                "model": model,
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {"total_tokens": 7},
            },
        ]
        payload = "".join(f"data: {json.dumps(e)}\n\n" for e in events)
        return httpx.Response(
            200,
            content=(payload + "data: [DONE]\n\n").encode(),
            headers={"Content-Type": "text/event-stream"},
        )

    return reply


class Router:
    """Fake router: answers by requested model, records every request."""

    def __init__(self, replies: dict[str, object]) -> None:
        self.replies = replies
        self.bodies: list[dict] = []

    @property
    def models(self) -> list[str]:
        return [body["model"] for body in self.bodies]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.bodies.append(body)
        reply = self.replies.get(body["model"], UNKNOWN)
        if callable(reply):
            return reply(request)
        status, payload = reply
        return httpx.Response(status, json=payload)


def _serve(router: Router):
    transport = httpx.MockTransport(router)

    def factory(*args: object, **kwargs: object) -> httpx.AsyncClient:
        kwargs.pop("transport", None)
        return _REAL_CLIENT(*args, transport=transport, **kwargs)

    return patch("utils.integrations.openrouter.httpx.AsyncClient", side_effect=factory)


@pytest.fixture
def routes():
    """Platform credentials on the gateway; no direct provider keys."""
    with (
        patch.object(Settings, "platform_credits_fallback_enabled", True),
        patch.object(Settings, "default_model", "mirza-chat"),
        patch.object(Settings, "openai_api_key", "gateway-key"),
        patch.object(Settings, "openai_base_url", GATEWAY),
        patch.object(Settings, "openrouter_api_key", None),
        patch.object(or_client, "direct_target", return_value=None),
        patch.object(or_client, "logger") as logger,
        patch.object(or_client, "call_logger"),
    ):
        or_client.ROUTER_BREAKER.close()
        yield logger


def _body(**extra: object) -> dict:
    return {
        "model": "mirza-chat",
        "messages": [{"role": "user", "content": "سلام"}],
        **extra,
    }


# --- the list itself -----------------------------------------------------------


@pytest.mark.unit
def test_chat_list_is_exactly_the_cheap_group() -> None:
    raw = yaml.safe_load(CHAT.read_text(encoding="utf-8"))
    assert raw["name"] == or_client.AUTO_CHAT_MODEL
    assert raw["cost_tier"] == "cheap"
    assert _models(CHAT) == _models(PROMPTS_DIR / "translate.yaml")
    assert "agy/gemini-3.7-flash-low" not in _models(CHAT)
    assert "kr/claude-sonnet-4.5" not in _models(CHAT)


@pytest.mark.unit
def test_only_the_automatic_model_on_platform_credits_has_a_list() -> None:
    chain = or_client.auto_chat_chain("mirza-chat")
    assert chain is not None
    assert list(chain.models) == _models(CHAT)
    assert or_client.auto_chat_chain("codex/gpt-6.1-sol") is None
    assert or_client.auto_chat_chain("mirza-chat", api_key="caller-key") is None


# --- every way a chat reaches the router ----------------------------------------


@pytest.mark.unit
async def test_json_call_walks_the_list_in_order(routes) -> None:
    first, second = _models(CHAT)[:2]
    router = Router({first: RATE_LIMITED, second: _ok(second)})
    with _serve(router):
        data = await or_client.complete_chat_json(_body())

    assert router.models == [first, second]
    assert data[or_client.CHAIN_MODEL_KEY] == second


@pytest.mark.unit
async def test_proxy_call_walks_the_list_and_keeps_the_search_tool(routes) -> None:
    first, second = _models(CHAT)[:2]
    tool_call = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_0",
                "type": "function",
                "function": {"name": "web_search", "arguments": '{"query": "q"}'},
            }
        ],
    }
    router = Router({first: GATEWAY_502, second: _ok(second, tool_call)})
    tools = [{"type": "function", "function": {"name": "web_search"}}]
    with _serve(router):
        resp = await or_client.post_chat_completion_unchecked(_body(tools=tools))

    assert resp.status_code == 200
    assert router.models == [first, second]
    assert all(body["tools"] == tools for body in router.bodies)
    message = resp.json()["choices"][0]["message"]
    assert message["tool_calls"][0]["function"]["name"] == "web_search"


@pytest.mark.unit
async def test_proxy_returns_the_first_error_when_no_model_serves(routes) -> None:
    router = Router(dict.fromkeys(_models(CHAT), RATE_LIMITED))
    with _serve(router):
        resp = await or_client.post_chat_completion_unchecked(_body())

    assert resp.status_code == 429
    assert "slow down" in resp.text
    assert "mirza-chat" not in router.models
    assert router.models[0] == _models(CHAT)[0]


@pytest.mark.unit
async def test_stream_walks_the_list(routes) -> None:
    first, second = _models(CHAT)[:2]
    router = Router({first: GATEWAY_502, second: _sse(second, "درود")})
    with _serve(router):
        chunks = [c async for c in or_client.stream_chat_completion_bytes(_body())]

    assert router.models == [first, second]
    first_event = b"".join(chunks).decode().split("\n\n")[0]
    data = json.loads(first_event.removeprefix("data: "))
    assert data["choices"][0]["delta"]["content"] == "درود"


@pytest.mark.unit
async def test_text_stream_walks_the_list(routes) -> None:
    first, second = _models(CHAT)[:2]
    router = Router({first: RATE_LIMITED, second: _sse(second, "درود")})
    with _serve(router):
        deltas = [d async for d in or_client.stream_chat_deltas(_body())]

    assert router.models == [first, second]
    assert "".join(deltas) == "درود"


@pytest.mark.unit
async def test_stream_error_is_an_openrouter_error(routes) -> None:
    router = Router(dict.fromkeys(_models(CHAT), GATEWAY_502))
    with _serve(router), pytest.raises(or_client.OpenRouterError) as caught:
        async for _ in or_client.stream_chat_completion_bytes(_body()):
            pass

    assert caught.value.status_code == 502


# --- what does not change --------------------------------------------------------


@pytest.mark.unit
async def test_a_named_model_is_sent_as_is(routes) -> None:
    router = Router({"codex/gpt-6.1-sol": _ok("codex/gpt-6.1-sol")})
    with _serve(router):
        await or_client.complete_chat_json(_body(model="codex/gpt-6.1-sol"))

    assert router.models == ["codex/gpt-6.1-sol"]


@pytest.mark.unit
async def test_a_caller_key_sends_the_name_as_is(routes) -> None:
    router = Router({"mirza-chat": _ok("mirza-chat")})
    with _serve(router):
        resp = await or_client.post_chat_completion_unchecked(
            _body(), api_key="caller-key"
        )

    assert resp.status_code == 200
    assert router.models == ["mirza-chat"]


@pytest.mark.unit
async def test_missing_list_is_logged_and_the_name_is_sent_as_is(
    routes, tmp_path: Path
) -> None:
    router = Router({"mirza-chat": _ok("mirza-chat")})
    with _serve(router), patch.object(Settings, "prompts_dir", tmp_path):
        resp = await or_client.post_chat_completion_unchecked(_body())

    assert resp.status_code == 200
    assert router.models == ["mirza-chat"]
    assert routes.exception.call_args.args[0].startswith(
        "llm.auto_chat_chain_unreadable"
    )


# --- review fixes: billing names the list entry; images keep the combo ----------


@pytest.mark.unit
async def test_streamed_usage_names_the_list_entry_that_served(routes) -> None:
    # The router answers auto/best-free as "openai/gpt-oss-120b" (not free);
    # billing must see the list entry.
    models = _models(CHAT)
    free = "auto/best-free"
    replies: dict[str, object] = dict.fromkeys(
        models[: models.index(free)], GATEWAY_502
    )
    replies[free] = _sse("openai/gpt-oss-120b", "درود")
    router = Router(replies)
    with _serve(router):
        chunks = [c async for c in or_client.stream_chat_completion_bytes(_body())]

    events = [
        json.loads(e.removeprefix("data: "))
        for e in b"".join(chunks).decode().split("\n\n")
        if e.startswith("data: {")
    ]
    usage_event = next(e for e in events if "usage" in e)
    assert usage_event[or_client.CHAIN_MODEL_KEY] == free
    assert or_client.billed_model(usage_event) == free


@pytest.mark.unit
async def test_a_request_with_an_image_keeps_the_router_combo(routes) -> None:
    router = Router({"mirza-chat": _ok("mirza-chat")})
    body = _body(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "این عکس چیه؟"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,x"},
                    },
                ],
            }
        ]
    )
    with _serve(router):
        resp = await or_client.post_chat_completion_unchecked(body)

    assert resp.status_code == 200
    assert router.models == ["mirza-chat"]


# --- a named model that fails falls back to the same list ------------------------
# Owner, 2026-11-01: the general chain (what serves a chosen model that
# failed) is the cheap group's order too, not the old router combo.

NAMED = "cc/claude-sonnet-5-5"


@pytest.mark.unit
async def test_named_model_failure_walks_the_list(routes) -> None:
    first, second = _models(CHAT)[:2]
    router = Router({NAMED: RATE_LIMITED, first: GATEWAY_502, second: _ok(second)})
    with _serve(router):
        data = await or_client.complete_chat_json(_body(model=NAMED))

    assert router.models == [NAMED, first, second]
    assert data[or_client.CHAIN_MODEL_KEY] == second
    assert "mirza-chat" not in router.models


@pytest.mark.unit
async def test_the_failed_model_is_not_tried_again(routes) -> None:
    models = _models(CHAT)
    named, first, third = models[1], models[0], models[2]
    router = Router({named: RATE_LIMITED, first: RATE_LIMITED, third: _ok(third)})
    with _serve(router):
        await or_client.complete_chat_json(_body(model=named))

    assert router.models == [named, first, third]


@pytest.mark.unit
async def test_proxy_named_failure_walks_the_list(routes) -> None:
    first = _models(CHAT)[0]
    router = Router({NAMED: GATEWAY_502, first: _ok(first)})
    with _serve(router):
        resp = await or_client.post_chat_completion_unchecked(_body(model=NAMED))

    assert resp.status_code == 200
    assert router.models == [NAMED, first]


@pytest.mark.unit
async def test_proxy_returns_the_named_models_error_when_the_list_fails(
    routes,
) -> None:
    router = Router({NAMED: RATE_LIMITED, **dict.fromkeys(_models(CHAT), GATEWAY_502)})
    with _serve(router):
        resp = await or_client.post_chat_completion_unchecked(_body(model=NAMED))

    assert resp.status_code == 429
    assert router.models[0] == NAMED
    routes.critical.assert_called_once()  # fallback_failed alert


@pytest.mark.unit
async def test_json_raises_the_named_models_error_when_the_list_fails(
    routes,
) -> None:
    router = Router({NAMED: RATE_LIMITED, **dict.fromkeys(_models(CHAT), GATEWAY_502)})
    with _serve(router), pytest.raises(or_client.OpenRouterRequestError) as caught:
        await or_client.complete_chat_json(_body(model=NAMED))

    assert caught.value.status_code == 429


@pytest.mark.unit
async def test_stream_named_failure_walks_the_list(routes) -> None:
    first = _models(CHAT)[0]
    router = Router({NAMED: GATEWAY_502, first: _sse(first, "درود")})
    with _serve(router):
        deltas = [d async for d in or_client.stream_chat_deltas(_body(model=NAMED))]

    assert router.models == [NAMED, first]
    assert "".join(deltas) == "درود"


@pytest.mark.unit
async def test_credits_alert_still_fires_on_the_new_fallback(routes) -> None:
    first = _models(CHAT)[0]
    out_of_credits = (402, {"error": {"message": "Insufficient credits"}})
    router = Router({NAMED: out_of_credits, first: _ok(first)})
    with _serve(router):
        await or_client.complete_chat_json(_body(model=NAMED))

    assert routes.critical.call_args.args[0].startswith("platform_credits.exhausted")


@pytest.mark.unit
async def test_bad_request_on_the_named_model_does_not_fall_back(routes) -> None:
    bad = (400, {"error": {"message": "Invalid body", "type": "invalid_request_error"}})
    router = Router({NAMED: bad})
    with _serve(router), pytest.raises(or_client.OpenRouterRequestError):
        await or_client.complete_chat_json(_body(model=NAMED))

    assert router.models == [NAMED]


@pytest.mark.unit
async def test_named_image_request_keeps_the_old_fallback(routes) -> None:
    router = Router({NAMED: GATEWAY_502, "mirza-chat": _ok("mirza-chat")})
    body = _body(
        model=NAMED,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,x"},
                    },
                ],
            }
        ],
    )
    with (
        _serve(router),
        patch.object(Settings, "llm_combo_first_steps", {}),
    ):
        resp = await or_client.post_chat_completion_unchecked(body)

    assert resp.status_code == 200
    assert router.models == [NAMED, "mirza-chat"]


# --- review fixes: the list stands in for a model that already failed -----------

BAD_REQUEST = (
    400,
    {"error": {"message": "context too long", "type": "invalid_request_error"}},
)


@pytest.mark.unit
async def test_a_bad_request_on_the_first_list_model_moves_on(routes) -> None:
    # The first list entry is a replacement nobody asked for: a 400 from it
    # must not end the fallback (the older chain moved on too).
    first, second = _models(CHAT)[:2]
    router = Router({NAMED: RATE_LIMITED, first: BAD_REQUEST, second: _ok(second)})
    with _serve(router):
        data = await or_client.complete_chat_json(_body(model=NAMED))

    assert router.models == [NAMED, first, second]
    assert data[or_client.CHAIN_MODEL_KEY] == second


@pytest.mark.unit
async def test_stream_bad_request_on_the_first_list_model_moves_on(routes) -> None:
    first, second = _models(CHAT)[:2]
    router = Router({
        NAMED: GATEWAY_502,
        first: BAD_REQUEST,
        second: _sse(second, "درود"),
    })
    with _serve(router):
        deltas = [d async for d in or_client.stream_chat_deltas(_body(model=NAMED))]

    assert router.models == [NAMED, first, second]
    assert "".join(deltas) == "درود"


@pytest.mark.unit
async def test_a_direct_mirza_chat_bad_request_still_stops(routes) -> None:
    # A request for the list itself keeps the bad-request stop.
    first = _models(CHAT)[0]
    router = Router({first: BAD_REQUEST})
    with _serve(router), pytest.raises(or_client.OpenRouterRequestError):
        await or_client.complete_chat_json(_body())

    assert router.models == [first]


def _sse_without_usage(model: str, text: str):
    def reply(_request: httpx.Request) -> httpx.Response:
        events = [
            {"id": "gen", "model": model, "choices": [{"delta": {"content": text}}]},
            {
                "id": "gen",
                "model": model,
                "choices": [{"delta": {}, "finish_reason": "stop"}],
            },
        ]
        payload = "".join(f"data: {json.dumps(e)}\n\n" for e in events)
        return httpx.Response(
            200,
            content=(payload + "data: [DONE]\n\n").encode(),
            headers={"content-type": "text/event-stream"},
        )

    return reply


@pytest.mark.unit
async def test_fallback_stream_without_usage_names_the_list_entry(routes) -> None:
    free = "auto/best-free"
    models = _models(CHAT)
    replies: dict[str, object] = dict.fromkeys(
        models[: models.index(free)], GATEWAY_502
    )
    replies[NAMED] = RATE_LIMITED
    replies[free] = _sse_without_usage("openai/gpt-oss-120b", "درود")
    router = Router(replies)
    with _serve(router):
        pairs = [
            p async for p in or_client.stream_chat_deltas_with_usage(_body(model=NAMED))
        ]

    usages = [u for _, u in pairs if u is not None]
    assert usages, "the serving entry must be named even without a usage chunk"
    assert or_client.billed_model(usages[-1]) == free


@pytest.mark.unit
async def test_non_json_reply_in_the_list_returns_the_named_models_error(
    routes,
) -> None:
    first = _models(CHAT)[0]

    def not_json(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<html>oops</html>")

    replies: dict[str, object] = dict.fromkeys(_models(CHAT), GATEWAY_502)
    replies[NAMED] = RATE_LIMITED
    replies[first] = not_json
    router = Router(replies)
    with _serve(router), pytest.raises(or_client.OpenRouterRequestError) as caught:
        await or_client.complete_chat_json(_body(model=NAMED))

    assert caught.value.status_code == 429
