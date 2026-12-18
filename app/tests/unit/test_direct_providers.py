# Direct providers: prompt chains keep working when Omniroute is down.
#
# A chain entry ``direct:<provider>/<model>`` goes straight to that provider
# with its own key. When Omniroute stops answering, the chain skips its
# remaining Omniroute entries for the direct ones, and a breaker makes new
# chains start there for a cooldown. HTTP runs through httpx.MockTransport.

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
import yaml

from apps.language.promptic.engine import PromptEngine
from server.config import Settings
from tests.unit.test_prompt_model_chains import (
    GATEWAY,
    GATEWAY_502,
    PRICES,
    PROMPT_FILES,
    Router,
    _body,
    _chain_lines,
    _ok,
    _serve,
    _sse,
    route_of,
)
from utils.integrations import direct_providers as direct
from utils.integrations import openrouter as or_client

REFUSED = httpx.ConnectError("Connection refused")


@pytest.fixture
def routes():
    """Gateway routing as in test_prompt_model_chains; yields the logger."""
    with (
        patch.object(Settings, "platform_credits_fallback_enabled", True),
        patch.object(Settings, "llm_combo_first_steps", {}),
        patch.object(Settings, "openai_api_key", "gateway-key"),
        patch.object(Settings, "openai_base_url", GATEWAY),
        patch.object(or_client, "logger") as logger,
        patch.object(or_client, "call_logger"),
    ):
        yield logger


@pytest.fixture
def keys():
    """Keys for gemini and openrouter only (groq, openai unset)."""
    with (
        patch.object(Settings, "gemini_api_key", "gem-key"),
        patch.object(Settings, "openrouter_api_key", "or-key"),
        patch.object(Settings, "openrouter_base_url", "https://openrouter.test/v1"),
        patch.object(Settings, "groq_api_key", None),
        patch.object(Settings, "openai_direct_api_key", None),
        patch.object(Settings, "router_breaker_cooldown_s", 60.0),
    ):
        yield


def _hosts(router: Router) -> list[str]:
    return [request.url.host for request in router.requests]


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_direct_entries_are_parsed() -> None:
    assert direct.is_direct("direct:gemini/gemini-3.8-flash")
    assert not direct.is_direct("codex/gpt-6-luna")
    assert not direct.is_direct(None)
    assert direct.split_direct("direct:openrouter/openrouter/free") == (
        "openrouter",
        "openrouter/free",
    )


@pytest.mark.unit
def test_direct_target_uses_the_provider_key_and_url(keys) -> None:
    target = direct.direct_target("direct:gemini/gemini-3.8-flash")

    assert target is not None
    assert target.model == "gemini-3.8-flash"
    assert target.url == (
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    )
    assert target.headers["Authorization"] == "Bearer gem-key"

    openrouter = direct.direct_target("direct:openrouter/openrouter/free")
    assert openrouter.url == "https://openrouter.test/v1/chat/completions"
    assert openrouter.headers["X-Title"] == "Mirza"


@pytest.mark.unit
def test_base_url_can_be_overridden(keys, monkeypatch) -> None:
    monkeypatch.setenv("DIRECT_GEMINI_BASE_URL", "https://proxy.test/v1/")
    target = direct.direct_target("direct:gemini/x")
    assert target.url == "https://proxy.test/v1/chat/completions"


@pytest.mark.unit
def test_unusable_direct_entries(keys) -> None:
    assert direct.direct_target("direct:nope/x") is None
    assert direct.direct_target("direct:gemini/") is None
    with patch.object(direct, "logger") as logger:
        assert direct.direct_target("direct:groq/openai/gpt-oss-120b") is None
        assert direct.direct_target("direct:groq/other") is None
    # A missing key is logged once per provider, not on every call.
    assert logger.warning.call_count == 1
    assert (
        "GROQ_API_KEY"
        in logger.warning.call_args.args[0] % (logger.warning.call_args.args[1:])
    )


# --------------------------------------------------------------------------
# Omniroute down -> direct entries
# --------------------------------------------------------------------------

CHAIN = ("a", "b", "c", "direct:gemini/gemini-x", "direct:openrouter/openrouter/free")


@pytest.mark.unit
async def test_omniroute_down_jumps_to_the_direct_entries(routes, keys) -> None:
    router = Router({
        "a": REFUSED,
        "b": REFUSED,
        "gemini-x": _ok("gemini-x"),
    })
    chain = or_client.ModelChain(CHAIN, name="summarize")
    with _serve(router):
        data = await or_client.complete_chat_json(_body(), fallback_models=chain)

    assert data["chain_model"] == "direct:gemini/gemini-x"
    # a and b each retried twice on the connection error, c skipped.
    assert set(router.models) == {"a", "b", "gemini-x"}
    assert router.requests[-1].url.host == "generativelanguage.googleapis.com"
    assert router.requests[-1].headers["Authorization"] == "Bearer gem-key"
    line = _chain_lines(routes)[0][1]
    assert "c:router_down" in line
    assert "bypass=router_unreachable" in line
    assert or_client.ROUTER_BREAKER.is_open()


@pytest.mark.unit
async def test_breaker_starts_new_chains_at_direct_entries_then_closes(
    routes, keys
) -> None:
    or_client.ROUTER_BREAKER.open()
    router = Router({"gemini-x": _ok("gemini-x"), "a": _ok("a")})
    with _serve(router):
        first = await or_client.complete_chat_json(_body(), fallback_models=CHAIN)
    assert first["chain_model"] == "direct:gemini/gemini-x"
    assert router.models == ["gemini-x"]
    assert "bypass=breaker_open" in _chain_lines(routes)[0][1]

    # After the cooldown Omniroute is probed again; its answer closes it.
    or_client.ROUTER_BREAKER.open_until = time.monotonic() - 1
    with _serve(router):
        second = await or_client.complete_chat_json(_body(), fallback_models=CHAIN)
    assert second["chain_model"] == "a"
    assert or_client.ROUTER_BREAKER.open_until == pytest.approx(0)


@pytest.mark.unit
async def test_an_http_answer_from_omniroute_closes_the_breaker(routes, keys) -> None:
    # Cooldown over but not yet closed: the next HTTP answer closes it.
    or_client.ROUTER_BREAKER.open_until = time.monotonic() - 1
    router = Router({"a": GATEWAY_502, "b": _ok("b")})
    with _serve(router):
        await or_client.complete_chat_json(_body(), fallback_models=CHAIN)
    assert or_client.ROUTER_BREAKER.open_until == pytest.approx(0)


@pytest.mark.unit
async def test_breaker_without_usable_direct_entries_still_tries_omniroute(
    routes, keys
) -> None:
    or_client.ROUTER_BREAKER.open()
    router = Router({"a": _ok("a")})
    with _serve(router):
        data = await or_client.complete_chat_json(
            _body(), fallback_models=["a", "direct:groq/x"]
        )
    assert data["chain_model"] == "a"


@pytest.mark.unit
async def test_missing_key_is_skipped_not_an_error(routes, keys) -> None:
    router = Router({"a": GATEWAY_502, "gemini-x": _ok("gemini-x")})
    with _serve(router):
        data = await or_client.complete_chat_json(
            _body(),
            fallback_models=[
                "a",
                "direct:groq/openai/gpt-oss-120b",
                "direct:gemini/gemini-x",
            ],
        )

    assert data["chain_model"] == "direct:gemini/gemini-x"
    assert "direct:groq/openai/gpt-oss-120b:no_key" in _chain_lines(routes)[0][1]


@pytest.mark.unit
async def test_chain_with_no_usable_model_raises(routes, keys) -> None:
    with pytest.raises(or_client.ModelChainError):
        await or_client.complete_chat_json(
            _body(), fallback_models=["direct:groq/x", "direct:openai/y"]
        )


@pytest.mark.unit
async def test_direct_failures_are_not_router_silence(routes, keys) -> None:
    router = Router({
        "x": REFUSED,
        "openrouter/free": REFUSED,
        "a": _ok("a"),
    })
    with _serve(router):
        data = await or_client.complete_chat_json(
            _body(),
            fallback_models=[
                "direct:gemini/x",
                "direct:openrouter/openrouter/free",
                "a",
            ],
        )

    assert data["chain_model"] == "a"
    assert not or_client.ROUTER_BREAKER.is_open()


@pytest.mark.unit
async def test_all_direct_entries_failing_after_bypass_raises_router_down(
    routes, keys
) -> None:
    router = Router({
        "a": REFUSED,
        "b": REFUSED,
        "gemini-x": GATEWAY_502,
        "openrouter/free": GATEWAY_502,
    })
    with _serve(router), pytest.raises(or_client.RouterUnavailableError):
        await or_client.complete_chat_json(_body(), fallback_models=CHAIN)
    assert _chain_lines(routes)[-1][1].endswith("stopped=router_unreachable")


@pytest.mark.unit
async def test_stream_omniroute_down_uses_the_direct_entry(routes, keys) -> None:
    router = Router({
        "a": REFUSED,
        "b": httpx.ReadTimeout("silent"),
        "gemini-x": _sse("gemini-x", "سلام"),
    })
    with _serve(router):
        pairs = [
            pair
            async for pair in or_client.stream_chat_deltas_with_usage(
                _body(), fallback_models=CHAIN
            )
        ]

    assert pairs[0] == ("سلام", None)
    assert pairs[-1][1]["chain_model"] == "direct:gemini/gemini-x"
    assert router.models == ["a", "b", "gemini-x"]
    assert or_client.ROUTER_BREAKER.is_open()


@pytest.mark.unit
async def test_stream_all_direct_entries_failing_raises_router_down(
    routes, keys
) -> None:
    router = Router({
        "a": REFUSED,
        "b": REFUSED,
        "gemini-x": GATEWAY_502,
        "openrouter/free": GATEWAY_502,
    })
    with _serve(router), pytest.raises(or_client.RouterUnavailableError):
        _ = [
            d
            async for d in or_client.stream_chat_deltas(_body(), fallback_models=CHAIN)
        ]


@pytest.mark.unit
async def test_stream_with_no_usable_model_raises(routes, keys) -> None:
    with pytest.raises(or_client.ModelChainError):
        _ = [
            d
            async for d in or_client.stream_chat_deltas(
                _body(), fallback_models=["direct:groq/x"]
            )
        ]


# --------------------------------------------------------------------------
# Shipped chains and billing
# --------------------------------------------------------------------------


def _direct_entries(prompt: Path) -> list[str]:
    models = PromptEngine().load_model_config(prompt)["models"]
    return [m for m in models if direct.is_direct(m)]


@pytest.mark.unit
@pytest.mark.parametrize("prompt", PROMPT_FILES, ids=lambda path: path.stem)
def test_every_chain_has_a_direct_tail_on_two_providers(prompt: Path) -> None:
    entries = _direct_entries(prompt)
    providers = {direct.split_direct(m)[0] for m in entries}

    assert len(providers) >= 2, entries
    assert providers <= set(direct.PROVIDERS), providers
    # A free direct entry ends the chain: the last resort when Omniroute
    # and the paid providers are all unavailable.
    prices = yaml.safe_load(PRICES.read_text(encoding="utf-8"))["models"]
    last = PromptEngine().load_model_config(prompt)["models"][-1]
    assert direct.is_direct(last)
    assert prices[last]["input"] == 0
    assert prices[last]["output"] == 0
    assert route_of(last).startswith("direct:")


@pytest.mark.unit
@pytest.mark.parametrize("prompt", PROMPT_FILES, ids=lambda path: path.stem)
def test_quality_chains_have_a_strong_direct_model(prompt: Path) -> None:
    raw = yaml.safe_load(prompt.read_text(encoding="utf-8"))
    if raw["cost_tier"] != "quality":
        pytest.skip("cheap prompt")
    assert "direct:openai/gpt-6.1-sol" in _direct_entries(prompt)


@pytest.mark.unit
def test_direct_free_model_is_billed_zero() -> None:
    from utils.billing import finance

    usage = {"total_tokens": 10_000}
    assert finance.estimate_text_cost(
        model="direct:openrouter/openrouter/free", usage=usage
    ) == pytest.approx(0)
    assert (
        finance.estimate_text_cost(model="direct:openai/gpt-6.1-sol", usage=usage) > 0
    )


# --------------------------------------------------------------------------
# Review fixes: hang reaches direct, breaker only on connect failures,
# direct request adapters, empty replies, single probe
# --------------------------------------------------------------------------


@pytest.mark.unit
async def test_omniroute_hang_still_reaches_the_direct_entry(routes, keys) -> None:
    """Production ratio: http_timeout 120 s, budget 240 s, two hung entries."""
    import asyncio

    tried: list[str] = []

    async def post(body: dict, *, url: str, **_kwargs: object) -> dict:
        tried.append(body["model"])
        if "omniroute.test" in url:
            await asyncio.sleep(3600)  # accepted, never answers
        return {"model": body["model"], "choices": [{"message": {"content": "ok"}}]}

    scale = 1000.0  # 120 s -> 0.12 s, 240 s -> 0.24 s, reserve 90 s -> 0.09 s
    chain = or_client.ModelChain(
        ("a", "b", "c", "direct:gemini/gemini-x"), deadline_s=240 / scale
    )
    with (
        patch.object(or_client, "_post_chat_json", post),
        patch.object(Settings, "llm_chain_direct_reserve_s", 90 / scale),
    ):
        data = await or_client.complete_chat_json(
            _body(), fallback_models=chain, http_timeout=120 / scale
        )

    assert data["chain_model"] == "direct:gemini/gemini-x"
    assert tried == ["a", "b", "gemini-x"]
    # Hung (no connect failure): this chain bypassed, the process did not.
    assert not or_client.ROUTER_BREAKER.is_open()
    assert "bypass=router_unreachable" in _chain_lines(routes)[0][1]


@pytest.mark.unit
async def test_slow_answers_do_not_open_the_breaker(routes, keys) -> None:
    router = Router({
        "a": httpx.ReadTimeout("slow"),
        "b": httpx.ReadTimeout("slow"),
        "gemini-x": _ok("gemini-x"),
    })
    with _serve(router):
        data = await or_client.complete_chat_json(_body(), fallback_models=CHAIN)
    assert data["chain_model"] == "direct:gemini/gemini-x"
    assert not or_client.ROUTER_BREAKER.is_open()


@pytest.mark.unit
def test_transport_failures_tell_connect_from_no_answer() -> None:
    assert or_client._transport_failure(httpx.ConnectError("x")).reason == (
        "connection"
    )
    assert or_client._transport_failure(httpx.ConnectTimeout("x")).reason == (
        "connection"
    )
    assert or_client._transport_failure(httpx.ReadTimeout("x")).reason == "no_answer"
    assert or_client._transport_failure(httpx.RemoteProtocolError("x")).reason == (
        "no_answer"
    )


@pytest.mark.unit
def test_requests_connect_within_a_few_seconds() -> None:
    timeout = or_client._http_timeout(120.0)
    assert timeout.connect == pytest.approx(or_client.CONNECT_TIMEOUT_S)
    assert timeout.read == pytest.approx(120)
    assert or_client._http_timeout(2.0).connect == pytest.approx(2)


@pytest.mark.unit
def test_breaker_lets_one_chain_probe_after_the_cooldown(keys) -> None:
    breaker = or_client.ROUTER_BREAKER
    assert breaker.should_bypass() is False  # closed
    breaker.open()
    assert breaker.should_bypass() is True  # cooling down
    breaker.open_until = time.monotonic() - 1
    assert breaker.should_bypass() is False  # this chain probes
    assert breaker.should_bypass() is True  # the others keep bypassing
    breaker.close()
    assert breaker.should_bypass() is False


@pytest.mark.unit
async def test_a_direct_400_moves_on_to_the_next_entry(routes, keys) -> None:
    rejected = (
        400,
        {
            "error": {
                "message": "Unsupported parameter: 'max_tokens'",
                "type": "invalid_request_error",
                "code": "unsupported_parameter",
            }
        },
        {},
    )
    router = Router({"gemini-x": rejected, "openrouter/free": _ok("openrouter/free")})
    with _serve(router):
        data = await or_client.complete_chat_json(
            _body(),
            fallback_models=[
                "direct:gemini/gemini-x",
                "direct:openrouter/openrouter/free",
            ],
        )
    assert data["chain_model"] == "direct:openrouter/openrouter/free"
    assert "direct:gemini/gemini-x:400/direct_rejected" in _chain_lines(routes)[0][1]


@pytest.mark.unit
async def test_an_omniroute_bad_request_still_stops_the_chain(routes, keys) -> None:
    bad = (400, {"error": {"message": "Invalid request body"}}, {})
    router = Router({"a": bad, "gemini-x": _ok("gemini-x")})
    with _serve(router), pytest.raises(or_client.OpenRouterRequestError):
        await or_client.complete_chat_json(
            _body(), fallback_models=["a", "direct:gemini/gemini-x"]
        )
    assert router.models == ["a"]


def _chat_body() -> dict:
    return {
        "model": "ignored",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 80,
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
    }


@pytest.mark.unit
@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        (
            "direct:openai/gpt-6.1-sol",
            {"model": "gpt-6.1-sol", "max_completion_tokens": 2048},
        ),
        (
            "direct:openai/gpt-6-luna",
            {"model": "gpt-6-luna", "max_completion_tokens": 2048},
        ),
        (
            "direct:openai/gpt-4.1-mini",
            {"model": "gpt-4.1-mini", "max_completion_tokens": 80, "temperature": 0.2},
        ),
        (
            "direct:gemini/gemini-3.1-flash-lite",
            {"model": "gemini-3.1-flash-lite", "max_tokens": 80, "temperature": 0.2},
        ),
        (
            "direct:groq/openai/gpt-oss-120b",
            {"model": "openai/gpt-oss-120b", "max_tokens": 80, "temperature": 0.2},
        ),
        (
            "direct:openrouter/openrouter/free",
            {"model": "openrouter/free", "max_tokens": 80, "temperature": 0.2},
        ),
    ],
)
async def test_direct_request_body_per_provider(
    routes, keys, entry: str, expected: dict
) -> None:
    upstream = direct.split_direct(entry)[1]
    router = Router({upstream: _ok(upstream)})
    with (
        _serve(router),
        patch.object(Settings, "openai_direct_api_key", "oa-key"),
        patch.object(Settings, "groq_api_key", "gq-key"),
    ):
        await or_client.complete_chat_json(_chat_body(), fallback_models=[entry])

    sent = json.loads(router.requests[0].content)
    assert sent == {
        **expected,
        "messages": [{"role": "user", "content": "hi"}],
        "response_format": {"type": "json_object"},
    }


@pytest.mark.unit
@pytest.mark.parametrize(
    ("provider", "asks_usage"),
    [("openai", True), ("openrouter", True), ("gemini", False), ("groq", False)],
)
def test_streams_ask_for_usage_where_supported(provider: str, asks_usage: bool) -> None:
    sent = direct.adapt_request(provider, "m", {"messages": []}, stream=True)
    assert ("stream_options" in sent) is asks_usage
    assert "stream_options" not in direct.adapt_request(
        provider, "m", {"messages": []}, stream=False
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("provider", "kept"), [("openai", True), ("gemini", False), ("groq", False)]
)
def test_reasoning_effort_reaches_only_openai(provider: str, kept: bool) -> None:
    body = {"messages": [], "reasoning_effort": "none"}
    sent = direct.adapt_request(provider, "gpt-6-luna", body, stream=False)
    assert ("reasoning_effort" in sent) is kept
    assert body["reasoning_effort"] == "none"  # the shared chain body is untouched


@pytest.mark.unit
def test_groq_qwen_has_thinking_turned_off() -> None:
    # Groq's Qwen3 thinks by default (seconds of hidden tokens); the bench
    # (lab/cleanup-speed) ran it with reasoning_effort "none" at 0.18 s.
    sent = direct.adapt_request(
        "groq", "qwen/qwen3.8-27b", {"messages": []}, stream=False
    )
    assert sent["reasoning_effort"] == "none"
    other = direct.adapt_request(
        "groq", "openai/gpt-oss-120b", {"messages": []}, stream=False
    )
    assert "reasoning_effort" not in other


@pytest.mark.unit
def test_openai_reasoning_model_with_tools_turns_reasoning_off() -> None:
    # Live 2026-11-01: gpt-6-luna on /v1/chat/completions answered 400
    # "Function tools with reasoning_effort are not supported ... set
    # reasoning_effort to 'none'" for a chat with the web_search tool.
    tools = [{"type": "function", "function": {"name": "web_search"}}]
    sent = direct.adapt_request(
        "openai", "gpt-6-luna", {"messages": [], "tools": tools}, stream=False
    )
    assert sent["reasoning_effort"] == "none"
    kept = direct.adapt_request(
        "openai",
        "gpt-6-luna",
        {"messages": [], "tools": tools, "reasoning_effort": "low"},
        stream=False,
    )
    assert kept["reasoning_effort"] == "low"  # a caller's own choice is kept
    plain = direct.adapt_request("openai", "gpt-6-luna", {"messages": []}, stream=False)
    assert "reasoning_effort" not in plain
    other = direct.adapt_request("groq", "gpt-oss", {"tools": tools}, stream=False)
    assert "reasoning_effort" not in other
    # GPT-5 and the o-series answer 400 to "none".
    for model in ("gpt-5-mini", "o4-mini"):
        sent = direct.adapt_request("openai", model, {"tools": tools}, stream=False)
        assert "reasoning_effort" not in sent


@pytest.mark.unit
def test_openai_default_temperature_is_kept() -> None:
    sent = direct.adapt_request(
        "openai", "gpt-6.1-sol", {"temperature": 1, "max_tokens": 5000}, stream=False
    )
    assert sent == {
        "model": "gpt-6.1-sol",
        "temperature": 1,
        "max_completion_tokens": 5000,
    }


@pytest.mark.unit
@pytest.mark.parametrize("status", [401, 403])
async def test_a_direct_key_refusal_moves_on_to_the_next_entry(
    routes, keys, status
) -> None:
    # Review of the Groq-first cleanup chain: a restricted or revoked key on
    # the head entry must not take dictation down; the old first model answers.
    refused = (status, {"error": {"message": "Forbidden"}}, {})
    router = Router({"gemini-x": refused, "b": _ok("b", "ok")})
    with _serve(router):
        data = await or_client.complete_chat_json(
            _body(), fallback_models=["direct:gemini/gemini-x", "b"]
        )
    assert data["chain_model"] == "b"
    assert f"direct:gemini/gemini-x:{status}/" in _chain_lines(routes)[0][1]


@pytest.mark.unit
async def test_reply_without_a_message_moves_on(routes, keys) -> None:
    router = Router({
        "a": (200, {"choices": [{"finish_reason": "stop"}], "model": "a"}, {}),
        "b": _ok("b", "ok"),
    })
    with _serve(router):
        data = await or_client.complete_chat_json(_body(), fallback_models=["a", "b"])
    assert data["chain_model"] == "b"
    assert "a:502/empty_reply" in _chain_lines(routes)[0][1]


@pytest.mark.unit
async def test_empty_reply_moves_on(routes, keys) -> None:
    router = Router({"a": _ok("a", ""), "b": _ok("b", "ok")})
    with _serve(router):
        data = await or_client.complete_chat_json(_body(), fallback_models=["a", "b"])
    assert data["chain_model"] == "b"
    assert "a:502/empty_reply" in _chain_lines(routes)[0][1]


@pytest.mark.unit
async def test_finished_empty_reply_is_an_answer_when_the_chain_allows(
    routes, keys
) -> None:
    # AI-TOOLKIT-3E: OCR of a photo with no text; Gemini ends with "stop" and
    # no content. For an empty_ok chain that is the answer, not a failure.
    empty = (
        200,
        {
            "model": "a",
            "choices": [{"message": {"content": None}, "finish_reason": "stop"}],
        },
        {},
    )
    cut = (
        200,
        {
            "model": "a",
            "choices": [{"message": {"content": None}, "finish_reason": "length"}],
        },
        {},
    )
    allow = or_client.ModelChain(("a", "b"), empty_ok=True)
    with _serve(Router({"a": empty, "b": _ok("b", "ok")})):
        data = await or_client.complete_chat_json(_body(), fallback_models=allow)
    assert data["chain_model"] == "a"
    with _serve(Router({"a": cut, "b": _ok("b", "ok")})):
        data = await or_client.complete_chat_json(_body(), fallback_models=allow)
    assert data["chain_model"] == "b"  # cut off by the token limit: moves on
    with _serve(Router({"a": empty, "b": _ok("b", "ok")})):
        data = await or_client.complete_chat_json(_body(), fallback_models=["a", "b"])
    assert data["chain_model"] == "b"  # other chains keep the old rule


@pytest.mark.unit
async def test_empty_stream_moves_on(routes, keys) -> None:
    router = Router({"a": _sse("a"), "b": _sse("b", "ok")})
    with _serve(router):
        pairs = [
            pair
            async for pair in or_client.stream_chat_deltas_with_usage(
                _body(), fallback_models=["a", "b"]
            )
        ]
    assert [delta for delta, _usage in pairs if delta] == ["ok"]
    assert pairs[-1][1]["chain_model"] == "b"
    assert router.models == ["a", "b"]


@pytest.mark.unit
async def test_direct_stream_sends_the_adapted_body(routes, keys) -> None:
    router = Router({"gpt-6-luna": _sse("gpt-6-luna", "ok")})
    with _serve(router), patch.object(Settings, "openai_direct_api_key", "oa-key"):
        deltas = [
            d
            async for d in or_client.stream_chat_deltas(
                _chat_body(), fallback_models=["direct:openai/gpt-6-luna"]
            )
        ]
    assert deltas == ["ok"]
    sent = json.loads(router.requests[0].content)
    assert sent["stream"] is True
    assert sent["stream_options"] == {"include_usage": True}
    assert "max_tokens" not in sent
    assert "temperature" not in sent
    assert router.requests[0].url.host == "api.openai.com"


@pytest.mark.unit
@pytest.mark.parametrize("prompt", PROMPT_FILES, ids=lambda path: path.stem)
def test_cheap_chains_start_their_direct_section_with_openai_luna(
    prompt: Path,
) -> None:
    raw = yaml.safe_load(prompt.read_text(encoding="utf-8"))
    if raw["cost_tier"] != "cheap":
        pytest.skip("quality prompt")
    # A fast Groq head in front of the rest (cleanup: gpt-oss-120b, owner
    # 2026-12-01) is not the Omniroute-down section: the first other direct
    # entry, wherever it sits, is the one that serves when Omniroute is down.
    models = PromptEngine().load_model_config(prompt)["models"]
    first_direct = next(
        m
        for m in models
        if direct.is_direct(m) and direct.split_direct(m)[0] != "groq"
    )
    assert first_direct == "direct:openai/gpt-6-luna"


@pytest.mark.unit
@pytest.mark.parametrize("prompt", PROMPT_FILES, ids=lambda path: path.stem)
def test_no_shipped_chain_uses_the_gemini_free_tier_key(prompt: Path) -> None:
    # Owner decision 2026-10-24: the Gemini key is free tier (429s, and the
    # free-tier terms let Google use prompts); gemini-3.8-flash also spent
    # 105 s thinking and returned a truncated reply. Provider support stays.
    providers = {direct.split_direct(m)[0] for m in _direct_entries(prompt)}
    assert "gemini" not in providers
