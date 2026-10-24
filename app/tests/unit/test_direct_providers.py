# Direct providers: prompt chains keep working when Omniroute is down.
#
# A chain entry ``direct:<provider>/<model>`` goes straight to that provider
# with its own key. When Omniroute stops answering, the chain skips its
# remaining Omniroute entries for the direct ones, and a breaker makes new
# chains start there for a cooldown. HTTP runs through httpx.MockTransport.

from __future__ import annotations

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


@pytest.fixture(autouse=True)
def _fresh_breaker():
    """Each test starts with Omniroute healthy and no missing-key warnings."""
    or_client.ROUTER_BREAKER.open_until = 0.0
    direct._warned_missing.clear()
    yield
    or_client.ROUTER_BREAKER.open_until = 0.0
    direct._warned_missing.clear()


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
