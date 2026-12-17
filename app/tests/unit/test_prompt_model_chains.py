# Per-prompt ordered model lists (`models:` in a prompt YAML).
#
# The prompt file is the single source of truth for which models a prompt
# may use and in what order: only those models are tried, the platform
# chain of DEFAULT_MODEL, FREE_CHAT_MODEL and openrouter/free is never
# appended, a chunked job stays on the model that served its first part,
# and a cheap prompt never lists a model above the cheap-tier price cap.
#
# HTTP tests drive the real httpx client through httpx.MockTransport, so
# classification, routing and logging run end to end.

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import yaml

from apps.language.promptic import services as promptic_services
from apps.language.promptic.engine import (
    PromptEngine,
    extract_model_config,
    parse_model_list,
)
from apps.language.promptic.engine.engine import PromptDataError
from server.config import Settings
from utils.integrations import openrouter as or_client

_REAL_CLIENT = httpx.AsyncClient
GATEWAY = "http://omniroute.test/v1"
PROMPTS_DIR = Path(__file__).resolve().parents[2] / "apps/language/promptic/prompts"
PRICES = Path(__file__).resolve().parents[2] / (
    "apps/language/promptic/model_prices.yaml"
)
PROMPT_FILES = sorted(PROMPTS_DIR.glob("*.yaml"))

RATE_LIMITED = (
    429,
    {"error": {"message": "slow down", "type": "rate_limit_error"}},
    {},
)
GATEWAY_502 = (502, {"error": {"message": "Bad gateway"}}, {})
NOT_FOUND_404 = (404, {"error": {"message": "Model not found"}}, {})
UNKNOWN_400 = (
    400,
    {"error": {"message": "Unknown model: x/y", "code": "model_not_found"}},
    {},
)
BAD_REQUEST_400 = (
    400,
    {"error": {"message": "Invalid request body", "type": "invalid_request_error"}},
    {},
)
# Exact Omniroute 3.8.52 answer seen in a live failover probe (2026-10-24):
# a model dropped from the catalog must fail over, not stop the chain.
OMNIROUTE_NOT_IN_CATALOG = (
    400,
    {
        "error": {
            "message": "Model 'does-not-exist-xyz' is not available in the active "
            "live catalog for provider 'codex'.",
            "type": "invalid_request_error",
        }
    },
    {},
)
# Exact Omniroute answer for an Antigravity account that must be verified
# (AI-TOOLKIT-34, 2026-12-09): a translation chain stopped here instead of
# trying the next model, and the user got an error.
VERIFY_ACCOUNT_403 = (
    403,
    {
        "error": {
            "message": "[antigravity/gemini-3.8-flash-tiered] [403]: Antigravity "
            "upstream error (403): Verify your account to continue. "
            "(reset after 1m 10s)",
            "retry_after": 70,
            "reset_at": "2026-12-09T04:14:55.223Z",
        }
    },
    {},
)
AUTH_401 = (401, {"error": {"message": "expired", "type": "authentication_error"}}, {})


def _ok(model: str, content: str = "سلام") -> tuple[int, dict, dict]:
    return (
        200,
        {
            "id": f"chatcmpl-{model}",
            "model": model,
            "choices": [{"message": {"role": "assistant", "content": content}}],
            "usage": {"total_tokens": 5},
        },
        {},
    )


class Router:
    """Fake router: answers by requested model and records every request."""

    def __init__(self, replies: dict[str, object]) -> None:
        self.replies = replies
        self.requests: list[httpx.Request] = []

    @property
    def models(self) -> list[str]:
        return [json.loads(request.content)["model"] for request in self.requests]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        reply = self.replies[json.loads(request.content)["model"]]
        if isinstance(reply, Exception):
            raise reply
        if callable(reply):
            return reply(request)
        status, body, headers = reply
        return httpx.Response(status, json=body, headers=headers)


def _serve(router: Router):
    transport = httpx.MockTransport(router)

    def factory(*args: object, **kwargs: object) -> httpx.AsyncClient:
        kwargs.pop("transport", None)
        return _REAL_CLIENT(*args, transport=transport, **kwargs)

    return patch("utils.integrations.openrouter.httpx.AsyncClient", side_effect=factory)


def _sse(model: str, *contents: str) -> Callable[[httpx.Request], httpx.Response]:
    def reply(_request: httpx.Request) -> httpx.Response:
        events = [
            {"id": "gen", "model": model, "choices": [{"delta": {"content": text}}]}
            for text in contents
        ]
        events.append({
            "id": "gen",
            "model": model,
            "choices": [{"delta": {}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 7},
        })
        payload = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        return httpx.Response(
            200,
            content=(payload + "data: [DONE]\n\n").encode(),
            headers={"Content-Type": "text/event-stream"},
        )

    return reply


def _in_band_failure(_request: httpx.Request) -> httpx.Response:
    """Return a stream that starts a reply and then fails in-band."""
    first = {"id": "gen", "model": "a", "choices": [{"delta": {"content": "x"}}]}
    error = {"error": {"message": "upstream died", "code": 502}}
    payload = f"data: {json.dumps(first)}\n\ndata: {json.dumps(error)}\n\n"
    return httpx.Response(
        200, content=payload.encode(), headers={"Content-Type": "text/event-stream"}
    )


@pytest.fixture
def routes():
    """Platform credentials on the gateway; the platform chain is configured."""
    with (
        patch.object(Settings, "platform_credits_fallback_enabled", True),
        patch.object(Settings, "default_model", "mirza-chat"),
        patch.object(Settings, "free_chat_model", "opencode-go/deepseek-v4.1-flash"),
        patch.object(Settings, "platform_credits_fallback_models", ["openrouter/free"]),
        patch.object(
            Settings, "llm_combo_first_steps", {"mirza-chat": "codex/gpt-6.1-sol"}
        ),
        patch.object(Settings, "openai_api_key", "gateway-key"),
        patch.object(Settings, "openai_base_url", GATEWAY),
        patch.object(Settings, "openrouter_api_key", None),
        patch.object(or_client, "logger") as logger,
        patch.object(or_client, "call_logger"),
    ):
        yield logger


def _body() -> dict:
    return {"model": "ignored", "messages": [{"role": "user", "content": "hi"}]}


def _chain_lines(logger: MagicMock) -> list[tuple[int, str]]:
    return [
        (call.args[0], call.args[1] % call.args[2:])
        for call in logger.log.call_args_list
        if str(call.args[1]).startswith("llm.chain")
    ]


# --------------------------------------------------------------------------
# Config parsing: `models:` vs `model:`
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_models_list_sets_models_and_primary(tmp_path: Path) -> None:
    prompt = tmp_path / "p.yaml"
    prompt.write_text("models:\n  - a/one\n  - b/two\ntemperature: 0.1\n")

    config = PromptEngine().load_model_config(prompt)

    assert config == {
        "models": ["a/one", "b/two"],
        "model": "a/one",
        "temperature": 0.1,
    }


@pytest.mark.unit
def test_single_model_keeps_platform_chain(tmp_path: Path) -> None:
    prompt = tmp_path / "p.yaml"
    prompt.write_text("model: a/one\n")

    config = PromptEngine().load_model_config(prompt)

    assert config == {"model": "a/one"}
    assert promptic_services.prompt_model_chain(config, "p") is None


@pytest.mark.unit
def test_model_must_match_first_entry_of_models() -> None:
    assert extract_model_config({"model": "a", "models": ["a", "b"]})["model"] == "a"
    with pytest.raises(PromptDataError, match="first entry"):
        extract_model_config({"model": "b", "models": ["a", "b"]}, source="x.yaml")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("value", "message"),
    [
        ([], "non-empty list"),
        ("a/one", "non-empty list"),
        (None, "non-empty list"),
        (["a/one", ""], "invalid model entry"),
        (["a/one", 3], "invalid model entry"),
        (["a/one", "a/one"], "duplicate model"),
        (["a/one", " a/one "], "duplicate model"),
    ],
)
def test_invalid_models_list_is_rejected(value: object, message: str) -> None:
    with pytest.raises(PromptDataError, match=message):
        parse_model_list(value, source="bad.yaml")


@pytest.mark.unit
def test_models_list_entries_are_stripped() -> None:
    assert parse_model_list([" a/one", "b/two "]) == ["a/one", "b/two"]


@pytest.mark.unit
def test_prompt_schema_reports_primary_model(tmp_path: Path) -> None:
    from apps.language.prompts.parser import parse_prompt_file

    prompt = tmp_path / "p.yaml"
    prompt.write_text("models:\n  - a/one\n  - b/two\n")

    assert parse_prompt_file(prompt)["model"] == "a/one"


# --------------------------------------------------------------------------
# Every shipped prompt file
# --------------------------------------------------------------------------


def _prices() -> dict[str, dict]:
    return yaml.safe_load(PRICES.read_text(encoding="utf-8"))["models"]


@pytest.mark.unit
def test_prompt_directory_is_found() -> None:
    assert len(PROMPT_FILES) >= 15


@pytest.mark.unit
@pytest.mark.parametrize("prompt", PROMPT_FILES, ids=lambda path: path.stem)
def test_every_prompt_has_a_valid_ordered_chain(prompt: Path) -> None:
    raw = yaml.safe_load(prompt.read_text(encoding="utf-8"))
    config = PromptEngine().load_model_config(prompt)

    # The file names its chain itself; a bare `model:` would silently
    # append the platform chain.
    assert "model" not in raw, "use models: (an ordered list), not model:"
    models = config["models"]
    assert models
    assert len(models) == len(set(models))
    assert config["model"] == models[0]
    assert raw.get("cost_tier") in {"cheap", "quality"}
    assert "# models: tried in this order" in prompt.read_text(encoding="utf-8")
    chain = promptic_services.prompt_model_chain(config, prompt.stem)
    assert chain is not None
    assert chain.models == tuple(models)


@pytest.mark.unit
@pytest.mark.parametrize("prompt", PROMPT_FILES, ids=lambda path: path.stem)
def test_every_listed_model_has_a_list_price(prompt: Path) -> None:
    prices = _prices()
    models = PromptEngine().load_model_config(prompt)["models"]

    for model in models:
        assert model in prices, f"{model} has no entry in model_prices.yaml"
        assert prices[model]["input"] >= 0
        assert prices[model]["output"] >= 0
        assert prices[model]["source"]


# Cost cap for the cheap tier (owner decision on PR #27, 2026-10-24): every
# model of a cheap chain, primary or fallback, must list at or below these
# prices (USD per 1M tokens). The quality tier has no cap.
CHEAP_TIER_MAX_INPUT_USD = 1.00
CHEAP_TIER_MAX_OUTPUT_USD = 4.00


@pytest.mark.unit
@pytest.mark.parametrize("prompt", PROMPT_FILES, ids=lambda path: path.stem)
def test_cheap_prompt_models_stay_under_the_price_cap(prompt: Path) -> None:
    raw = yaml.safe_load(prompt.read_text(encoding="utf-8"))
    if raw.get("cost_tier") != "cheap":
        pytest.skip("quality prompt")
    prices = _prices()

    for model in PromptEngine().load_model_config(prompt)["models"]:
        assert prices[model]["input"] <= CHEAP_TIER_MAX_INPUT_USD, model
        assert prices[model]["output"] <= CHEAP_TIER_MAX_OUTPUT_USD, model


@pytest.mark.unit
def test_price_cap_rejects_a_premium_model() -> None:
    # The cap is a real guard: the quality primaries would not pass it.
    prices = _prices()
    for model in ("codex/gpt-6.1-sol", "cc/claude-opus-5-5"):
        assert (
            prices[model]["input"] > CHEAP_TIER_MAX_INPUT_USD
            or prices[model]["output"] > CHEAP_TIER_MAX_OUTPUT_USD
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    "name", ["translate", "cleanup", "chat_session_title", "quiz", "ocr_refine"]
)
def test_owner_cheap_prompts_are_tagged_cheap(name: str) -> None:
    raw = yaml.safe_load((PROMPTS_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    assert raw["cost_tier"] == "cheap"


# Chain shape the owner asked for (PR #27 review): every prompt gets a long,
# multi-provider chain so one provider outage is skipped fast. Enforced per
# cost tier; a tier left out reports as xfail while its lists are drafted.
CHAIN_SHAPE_ENFORCED_TIERS = frozenset({"quality", "cheap"})
MIN_CHAIN_LENGTH = 5
MIN_DISTINCT_ROUTES = 4


def _tier(prompt: Path) -> str:
    return yaml.safe_load(prompt.read_text(encoding="utf-8")).get("cost_tier", "")


_SHAPE_CASES = [
    pytest.param(
        prompt,
        id=prompt.stem,
        marks=()
        if _tier(prompt) in CHAIN_SHAPE_ENFORCED_TIERS
        else pytest.mark.xfail(
            reason=f"{_tier(prompt)} chain pending (CHAIN_SHAPE_ENFORCED_TIERS)",
            strict=False,
        ),
    )
    for prompt in PROMPT_FILES
]
MODEL_IDS = Path(__file__).resolve().parents[1] / "fixtures/omniroute_model_ids.txt"
# Omniroute accepts several prefixes for one upstream connection; diversity
# counts the route (connection), not the prefix spelling.
_ROUTE_ALIASES = {
    "agy": "antigravity",
    "cc": "claude",
    "cinf": "cheaperinference",
    "cu": "cursor",
    "cx": "codex",
    "kr": "kiro",
}


def route_of(model: str) -> str:
    """Return the Omniroute route (provider connection) a model id goes to."""
    if "/" not in model:
        return f"combo:{model}"
    prefix = model.split("/", 1)[0]
    return _ROUTE_ALIASES.get(prefix, prefix)


def _chain(prompt: Path) -> list[str]:
    return PromptEngine().load_model_config(prompt)["models"]


def _known_model_ids() -> set[str]:
    lines = MODEL_IDS.read_text(encoding="utf-8").splitlines()
    return {line.strip() for line in lines if line.strip() and line[0] != "#"}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("model", "route"),
    [
        ("agy/gemini-3.8-flash-high", "antigravity"),
        ("antigravity/gemini-3.8-flash-high", "antigravity"),
        ("cc/claude-sonnet-5-5", "claude"),
        ("cursor/claude-sonnet-5-5", "cursor"),
        ("cinf/deepseek-v4-flash", "cheaperinference"),
        ("groq/openai/gpt-oss-120b", "groq"),
        ("openrouter/free", "openrouter"),
        ("auto/best-free", "auto"),
        ("routeway/deepseek-v4-flash:free", "routeway"),
        ("mirza-chat", "combo:mirza-chat"),
    ],
)
def test_route_of(model: str, route: str) -> None:
    assert route_of(model) == route


@pytest.mark.unit
@pytest.mark.parametrize("prompt", PROMPT_FILES, ids=lambda path: path.stem)
def test_every_listed_model_id_is_known(prompt: Path) -> None:
    # Omniroute snapshot, or a priced id routed elsewhere (openrouter/free
    # goes straight to OpenRouter, not through Omniroute).
    known = _known_model_ids() | set(_prices())
    unknown = [model for model in _chain(prompt) if model not in known]
    assert not unknown, f"not in the id snapshot or model_prices.yaml: {unknown}"


@pytest.mark.unit
@pytest.mark.parametrize("prompt", _SHAPE_CASES)
def test_chain_is_long_and_spans_providers(prompt: Path) -> None:
    models = _chain(prompt)
    routes = {route_of(model) for model in models}

    assert len(models) == len(set(models))
    assert len(models) >= MIN_CHAIN_LENGTH, models
    assert len(routes) >= MIN_DISTINCT_ROUTES, sorted(routes)


@pytest.mark.unit
@pytest.mark.parametrize("prompt", _SHAPE_CASES)
def test_adjacent_models_use_different_routes(prompt: Path) -> None:
    # One provider outage should cost one failed attempt, not several.
    routes = [route_of(model) for model in _chain(prompt)]
    same = [(routes[i], i) for i in range(1, len(routes)) if routes[i] == routes[i - 1]]
    assert not same, f"adjacent entries on one route: {same}"


@pytest.mark.unit
def test_summarize_chain_is_quality_first_and_deep() -> None:
    raw = yaml.safe_load((PROMPTS_DIR / "summarize.yaml").read_text(encoding="utf-8"))
    assert raw["cost_tier"] == "quality"
    assert len(raw["models"]) >= 3


# --------------------------------------------------------------------------
# ModelChain
# --------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("models", [(), ("a", "a"), ("a", ""), ("a", None)])
def test_model_chain_rejects_invalid_lists(models: tuple) -> None:
    with pytest.raises(or_client.ModelChainError):
        or_client.ModelChain(models, name="p")


@pytest.mark.unit
def test_model_chain_is_sticky_and_never_moves_back() -> None:
    chain = or_client.ModelChain(("a", "b", "c"))
    assert chain.current == "a"

    chain.served("b")
    assert chain.current == "b"
    chain.served("a")
    assert chain.current == "b"
    chain.served("not-listed")
    assert chain.current == "b"


@pytest.mark.unit
def test_model_chain_of() -> None:
    chain = or_client.ModelChain(("a",))
    assert or_client.ModelChain.of(None) is None
    assert or_client.ModelChain.of(chain) is chain
    assert or_client.ModelChain.of(["a", "b"], name="p").models == ("a", "b")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (404, "", True),
        (404, {"error": {"message": "Model not found"}}, True),
        (400, {"error": {"code": "model_not_found", "message": "x"}}, True),
        (400, {"error": {"message": "Unknown model 'x/y'"}}, True),
        (422, {"error": {"message": "The model `x` does not exist"}}, True),
        (OMNIROUTE_NOT_IN_CATALOG[0], OMNIROUTE_NOT_IN_CATALOG[1], True),
        (400, {"error": {"message": "The model `gpt-6.1-sol` does not exist"}}, True),
        (400, {"error": {"message": "No such model: foo/bar"}}, True),
        (400, {"error": {"message": "Model foo/bar was not found"}}, True),
        (400, {"error": {"message": "Unsupported model: x"}}, True),
        (400, {"error": {"message": "File does not exist"}}, False),
        (
            400,
            {"error": {"message": "This model's maximum context length is 128000"}},
            False,
        ),
        (
            400,
            {"error": {"message": "'temperature' is not supported with this model."}},
            False,
        ),
        (400, {"error": {"message": "Invalid request body"}}, False),
        (400, {"error": {"code": "context_length_exceeded"}}, False),
        (500, {"error": {"message": "model not found"}}, False),
        (None, "", False),
        (True, "", False),
    ],
)
def test_names_unavailable_model(status: object, body: object, expected: bool) -> None:
    detail = json.dumps(body) if isinstance(body, dict) else body
    assert or_client.names_unavailable_model(status, detail) is expected


@pytest.mark.unit
def test_chain_failure_reasons() -> None:
    retryable = or_client.OpenRouterRetryableError(429, "slow")
    assert or_client.chain_failure(retryable).reason == "rate_limited"
    missing = or_client._upstream_request_error(404, '{"error": "no model"}')
    assert or_client.chain_failure(missing).reason == "model_unavailable"
    bad = or_client._upstream_request_error(400, '{"error": "Invalid request"}')
    assert or_client.chain_failure(bad) is None
    assert or_client.chain_failure(RuntimeError("x")) is None


# --------------------------------------------------------------------------
# complete_chat_json with a chain
# --------------------------------------------------------------------------


@pytest.mark.unit
async def test_primary_serves_and_platform_chain_is_untouched(routes) -> None:
    router = Router({"a": _ok("a")})
    chain = or_client.ModelChain(("a", "b"), name="summarize")
    with _serve(router):
        data = await or_client.complete_chat_json(_body(), fallback_models=chain)

    assert data["model"] == "a"
    assert router.models == ["a"]
    assert _chain_lines(routes) == [
        (
            20,
            "llm.chain trace_id=- prompt=summarize chain=a>b served_by=a skipped=-",
        )
    ]


@pytest.mark.unit
@pytest.mark.parametrize(
    "failure",
    [
        RATE_LIMITED,
        GATEWAY_502,
        AUTH_401,
        NOT_FOUND_404,
        UNKNOWN_400,
        (402, {"error": {"message": "no credits"}}, {}),
        httpx.ReadTimeout("timed out"),
        httpx.ConnectError("refused"),
    ],
    ids=[
        "429",
        "502",
        "401",
        "404-unknown-model",
        "400-unknown-model",
        "402",
        "timeout",
        "connect",
    ],
)
async def test_chain_fails_over_in_order(routes, failure) -> None:
    router = Router({"a": failure, "b": _ok("b")})
    with _serve(router):
        data = await or_client.complete_chat_json(
            _body(), fallback_models=["a", "b", "c"]
        )

    assert data["model"] == "b"
    # `a` may be retried by the transport-level reconnect; never c, never
    # the platform chain (mirza-chat, FREE_CHAT_MODEL, openrouter/free).
    assert set(router.models) == {"a", "b"}
    assert router.models[-1] == "b"
    ((level, line),) = _chain_lines(routes)
    assert level == 30
    assert "chain=a>b>c served_by=b skipped=a:" in line


@pytest.mark.unit
async def test_only_listed_models_are_tried_when_all_fail(routes) -> None:
    router = Router({"a": RATE_LIMITED, "b": GATEWAY_502, "c": NOT_FOUND_404})
    with _serve(router), pytest.raises(or_client.OpenRouterRetryableError) as exc:
        await or_client.complete_chat_json(_body(), fallback_models=["a", "b", "c"])

    # The first model's error is raised.
    assert exc.value.status_code == 429
    assert router.models == ["a", "b", "c"]
    ((level, line),) = _chain_lines(routes)
    assert level == 30
    assert line.endswith(
        "served_by=- skipped=a:429/rate_limited,b:502/server_error,"
        "c:404/model_unavailable"
    )


@pytest.mark.unit
async def test_bad_request_on_first_model_is_not_retried(routes) -> None:
    router = Router({"a": BAD_REQUEST_400, "b": _ok("b")})
    with _serve(router), pytest.raises(or_client.OpenRouterRequestError):
        await or_client.complete_chat_json(_body(), fallback_models=["a", "b"])

    assert router.models == ["a"]
    assert "skipped=a:400/request_error" in _chain_lines(routes)[0][1]


@pytest.mark.unit
async def test_later_model_moves_on_for_any_request_error(routes) -> None:
    router = Router({"a": RATE_LIMITED, "b": BAD_REQUEST_400, "c": _ok("c")})
    with _serve(router):
        data = await or_client.complete_chat_json(
            _body(), fallback_models=["a", "b", "c"]
        )

    assert data["model"] == "c"
    assert router.models == ["a", "b", "c"]


@pytest.mark.unit
async def test_unknown_model_without_chain_keeps_platform_behaviour(routes) -> None:
    # A proxy client's typo must still get its 404, not a silent fallback.
    router = Router({"typo/model": NOT_FOUND_404})
    with _serve(router), pytest.raises(or_client.OpenRouterRequestError):
        await or_client.complete_chat_json({"model": "typo/model", "messages": []})

    assert router.models == ["typo/model"]


@pytest.mark.unit
async def test_explicit_api_key_or_disabled_fallback_uses_first_model_only(
    routes,
) -> None:
    router = Router({"a": RATE_LIMITED, "b": _ok("b")})
    with _serve(router), pytest.raises(or_client.OpenRouterRetryableError):
        await or_client.complete_chat_json(
            _body(), api_key="user-key", fallback_models=["a", "b"]
        )
    assert router.models == ["a"]

    router = Router({"a": RATE_LIMITED, "b": _ok("b")})
    with (
        _serve(router),
        patch.object(Settings, "platform_credits_fallback_enabled", False),
        pytest.raises(or_client.OpenRouterRetryableError),
    ):
        await or_client.complete_chat_json(_body(), fallback_models=["a", "b"])
    assert router.models == ["a"]


@pytest.mark.unit
async def test_combo_whose_first_step_failed_is_skipped(routes) -> None:
    router = Router({"codex/gpt-6.1-sol": GATEWAY_502, "x": _ok("x")})
    with _serve(router):
        data = await or_client.complete_chat_json(
            _body(), fallback_models=["codex/gpt-6.1-sol", "mirza-chat", "x"]
        )

    assert data["model"] == "x"
    assert router.models == ["codex/gpt-6.1-sol", "x"]
    assert "mirza-chat:combo_first_step_failed" in _chain_lines(routes)[0][1]


@pytest.mark.unit
async def test_chain_is_sticky_across_calls(routes) -> None:
    router = Router({"a": RATE_LIMITED, "b": _ok("b")})
    chain = or_client.ModelChain(("a", "b"), name="translate")
    with _serve(router):
        await or_client.complete_chat_json(_body(), fallback_models=chain)
        await or_client.complete_chat_json(_body(), fallback_models=chain)

    assert router.models == ["a", "b", "b"]
    assert chain.current == "b"
    assert "skipped=a:sticky" in _chain_lines(routes)[1][1]


# --------------------------------------------------------------------------
# Streaming with a chain
# --------------------------------------------------------------------------


@pytest.mark.unit
async def test_stream_fails_over_before_first_chunk(routes) -> None:
    router = Router({"a": GATEWAY_502, "b": _sse("b", "خلاصه")})
    chain = or_client.ModelChain(("a", "b"), name="summarize")
    with _serve(router):
        pairs = [
            pair
            async for pair in or_client.stream_chat_deltas_with_usage(
                _body(), fallback_models=chain
            )
        ]

    assert pairs[0] == ("خلاصه", None)
    assert pairs[-1][1]["model"] == "b"  # billing names the serving model
    assert router.models == ["a", "b"]
    assert chain.current == "b"
    assert "served_by=b skipped=a:502/server_error" in _chain_lines(routes)[0][1]


@pytest.mark.unit
async def test_stream_unknown_model_fails_over(routes) -> None:
    router = Router({"a": NOT_FOUND_404, "b": RATE_LIMITED, "c": _sse("c", "ok")})
    with _serve(router):
        deltas = [
            delta
            async for delta in or_client.stream_chat_deltas(
                _body(), fallback_models=["a", "b", "c"]
            )
        ]

    assert deltas == ["ok"]
    assert router.models == ["a", "b", "c"]


@pytest.mark.unit
async def test_stream_failure_after_reply_started_is_raised(routes) -> None:
    router = Router({"a": _in_band_failure, "b": _sse("b", "ok")})
    with _serve(router), pytest.raises(or_client.OpenRouterRequestError):
        _ = [
            pair
            async for pair in or_client.stream_chat_deltas_with_usage(
                _body(), fallback_models=["a", "b"]
            )
        ]

    assert router.models == ["a"]


@pytest.mark.unit
async def test_stream_bad_request_and_exhaustion(routes) -> None:
    router = Router({"a": BAD_REQUEST_400, "b": _sse("b", "ok")})
    with _serve(router), pytest.raises(or_client.OpenRouterRequestError):
        _ = [
            d
            async for d in or_client.stream_chat_deltas(
                _body(), fallback_models=["a", "b"]
            )
        ]
    assert router.models == ["a"]

    router = Router({
        "a": RATE_LIMITED,
        "mirza-chat": BAD_REQUEST_400,
        "b": GATEWAY_502,
    })
    with (
        _serve(router),
        patch.object(Settings, "llm_combo_first_steps", {"mirza-chat": "a"}),
        pytest.raises(or_client.OpenRouterRetryableError) as exc,
    ):
        _ = [
            d
            async for d in or_client.stream_chat_deltas(
                _body(), fallback_models=["a", "mirza-chat", "b"]
            )
        ]
    assert exc.value.status_code == 429
    assert router.models == ["a", "b"]


# --------------------------------------------------------------------------
# Promptic: call_openrouter, chunk stickiness, process_promptic, streams
# --------------------------------------------------------------------------


@pytest.mark.unit
async def test_call_openrouter_sends_chain_primary(routes) -> None:
    router = Router({"a": _ok("a", " text ")})
    with _serve(router):
        text = await promptic_services.call_openrouter(
            "system", "user", model="ignored", fallback_models=["a", "b"]
        )

    assert text == "text"
    assert router.models == ["a"]


def _chunked_prompt(tmp_path: Path, *, glossary: bool) -> Path:
    prompt = tmp_path / "chunky.yaml"
    prompt.write_text(
        "models:\n  - a\n  - b\n  - c\n"
        "chunk_max_chars: 20\n"
        f"use_glossary: {str(glossary).lower()}\n"
        "system: Rewrite.\n"
        "prompt: '{{ content }}'\n",
        encoding="utf-8",
    )
    return prompt


@pytest.mark.unit
@pytest.mark.parametrize("glossary", [False, True])
async def test_chunked_job_stays_on_the_model_that_served_first(
    routes, tmp_path: Path, glossary: bool
) -> None:
    prompt = _chunked_prompt(tmp_path, glossary=glossary)
    engine = PromptEngine(base_dir=tmp_path)
    model_cfg = engine.load_model_config(prompt)
    content = "\n\n".join(["first part ok", "second part", "third part"])
    task = SimpleNamespace(input_variables={"content": content}, prompt_name="chunky")
    router = Router({"a": RATE_LIMITED, "b": _ok("b", "done"), "c": _ok("c")})

    with _serve(router):
        text, meta = await promptic_services._process_chunked(
            engine, prompt, task, model_cfg, content
        )

    calls = meta["chunk_count"] + (1 if glossary else 0)
    # `a` failed once; every later call (glossary pass and all parts) starts
    # at `b`, so the document is not written by a mix of models.
    assert router.models == ["a"] + ["b"] * calls
    assert text.split("\n\n") == ["done"] * meta["chunk_count"]


@pytest.mark.unit
async def test_process_promptic_passes_the_prompt_chain(tmp_path: Path) -> None:
    prompt = tmp_path / "p.yaml"
    prompt.write_text("models:\n  - a\n  - b\nsystem: s\nprompt: '{{ content }}'\n")
    task = MagicMock()
    task.prompt_name = "p"
    task.input_variables = {"content": "hello"}
    task.update_and_emit = AsyncMock()
    call = AsyncMock(return_value=("result", {"model": "b", "usage": {}}))

    with (
        patch.object(promptic_services.Settings, "prompts_dir", tmp_path),
        patch.object(promptic_services, "call_openrouter", call),
        patch.object(
            promptic_services.finance, "check_quota", AsyncMock(return_value=100)
        ),
        patch.object(promptic_services.finance, "meter_cost", AsyncMock()),
    ):
        await promptic_services.process_promptic(task)

    chain = call.await_args.kwargs["fallback_models"]
    assert chain.models == ("a", "b")
    assert chain.name == "p"


@pytest.mark.unit
async def test_invoke_stream_passes_the_prompt_chain(tmp_path: Path) -> None:
    prompt = tmp_path / "p.yaml"
    prompt.write_text("models:\n  - a\n  - b\nsystem: s\nprompt: '{{ content }}'\n")
    task = MagicMock()
    task.prompt_name = "p"
    task.input_variables = {"content": "hello"}
    task.save = AsyncMock()
    seen: dict[str, object] = {}

    async def stream(*_args: object, **kwargs: object):
        seen.update(kwargs)
        yield "hi", None
        yield "", {"total_tokens": 3, "model": "b"}

    with (
        patch.object(promptic_services.Settings, "prompts_dir", tmp_path),
        patch.object(promptic_services, "call_openrouter_stream", stream),
        patch.object(
            promptic_services.finance, "check_quota", AsyncMock(return_value=100)
        ),
        patch.object(promptic_services.finance, "meter_cost", AsyncMock()),
    ):
        chunks = [chunk async for chunk in promptic_services.invoke_stream(task)]

    assert chunks == ["hi"]
    assert seen["fallback_models"].models == ("a", "b")


@pytest.mark.unit
async def test_call_openrouter_stream_sends_chain(routes) -> None:
    router = Router({"a": GATEWAY_502, "b": _sse("b", "ok")})
    with _serve(router):
        pairs = [
            pair
            async for pair in promptic_services.call_openrouter_stream(
                "s", "u", fallback_models=["a", "b"]
            )
        ]

    assert pairs[0] == ("ok", None)
    assert router.models == ["a", "b"]


# --------------------------------------------------------------------------
# Callers outside promptic: translate, chat titles, OCR refine
# --------------------------------------------------------------------------


@pytest.mark.unit
async def test_translate_uses_translate_yaml_chain() -> None:
    from apps.language.translate import services as translate_services

    task = MagicMock()
    task.text = "Hello"
    task.language = "Persian"
    task.save = AsyncMock(return_value=task)
    call = AsyncMock(return_value=("سلام", {"model": "codex/gpt-6-luna"}))

    with (
        patch.object(translate_services, "call_openrouter", call),
        patch.object(
            translate_services.finance, "check_quota", AsyncMock(return_value=100)
        ),
        patch.object(translate_services.finance, "meter_cost", AsyncMock()),
    ):
        await translate_services.process_translate(task)

    expected = PromptEngine().load_model_config(PROMPTS_DIR / "translate.yaml")
    chain = call.await_args.kwargs["fallback_models"]
    assert list(chain.models) == expected["models"]
    assert call.await_args.kwargs["model"] == expected["models"][0]


@pytest.mark.unit
async def test_session_title_uses_title_yaml_chain() -> None:
    from apps.language.chat import services as chat_services

    thread = MagicMock()
    thread.user_id = "u1"
    thread.uid = "t1"
    call = AsyncMock(
        return_value=(
            '{"session_title": {"has_title": true, "title": "عنوان"}}',
            {"model": "codex/gpt-6-luna"},
        )
    )
    with (
        patch.object(
            chat_services,
            "messages_as_openrouter",
            AsyncMock(return_value=[{"role": "user", "content": "سلام"}]),
        ),
        patch.object(chat_services, "call_openrouter", call),
        patch.object(chat_services.finance, "meter_cost", AsyncMock()),
    ):
        result = await chat_services.evaluate_session_title(user_id="u1", thread=thread)

    assert result.title == "عنوان"
    expected = PromptEngine().load_model_config(PROMPTS_DIR / "chat_session_title.yaml")
    chain = call.await_args.kwargs["fallback_models"]
    assert list(chain.models) == expected["models"]


@pytest.mark.unit
def test_ocr_refine_reads_its_prompt_file() -> None:
    from apps.ocr.refine import refine_model_chain

    expected = PromptEngine().load_model_config(PROMPTS_DIR / "ocr_refine.yaml")
    chain = refine_model_chain()

    assert list(chain.models) == expected["models"]
    assert chain.name == "ocr_refine"
    # OCR_REFINE_MODEL (prod: mirza-chat) is no longer a setting.
    assert not hasattr(Settings, "ocr_refine_model")


@pytest.mark.unit
async def test_ocr_refine_calls_use_one_shared_chain(tmp_path: Path) -> None:
    from apps.ocr import refine

    (tmp_path / "ocr_refine.yaml").write_text(
        "models:\n  - x/one\n  - y/two\nsystem: s\nprompt: '{{ content }}'\n"
    )
    call = AsyncMock(
        side_effect=[
            ("Topic.\nterm -> canonical", {"model": "y/two", "usage": {}}),
            ("refined", {"model": "y/two", "usage": {}}),
        ]
    )
    with (
        patch.object(refine.Settings, "prompts_dir", tmp_path),
        patch.object(refine, "call_openrouter", call),
        patch.object(refine.finance, "check_quota", AsyncMock(return_value=100)),
        patch.object(refine.finance, "meter_cost", AsyncMock(return_value=None)),
    ):
        text, meta = await refine.refine_ocr_markdown(
            "raw", user_id="u1", workspace_id=None, task_uid="t1"
        )

    assert text == "refined"
    assert meta["model"] == "x/one"
    assert meta["models"] == ["x/one", "y/two"]
    chains = {id(c.kwargs["fallback_models"]) for c in call.await_args_list}
    assert len(chains) == 1  # briefing and chunks share one sticky chain


@pytest.mark.unit
def test_model_chain_advance() -> None:
    chain = or_client.ModelChain(("a", "b"))
    assert chain.advance() is True
    assert chain.current == "b"
    assert chain.advance() is False
    assert chain.current == "b"


async def _title_with(replies: list[str]) -> tuple[object, AsyncMock]:
    from apps.language.chat import services as chat_services

    thread = MagicMock()
    thread.user_id = "u1"
    seen: list[str] = []

    async def call(*_args: object, **kwargs: object) -> tuple[str, dict]:
        seen.append(kwargs["fallback_models"].current)
        return replies[len(seen) - 1], {"model": seen[-1]}

    mock = AsyncMock(side_effect=call)
    with (
        patch.object(
            chat_services,
            "messages_as_openrouter",
            AsyncMock(return_value=[{"role": "user", "content": "سلام"}]),
        ),
        patch.object(chat_services, "call_openrouter", mock),
        patch.object(chat_services.finance, "meter_cost", AsyncMock()),
    ):
        result = await chat_services.evaluate_session_title(user_id="u1", thread=thread)
    mock.seen = seen
    return result, mock


@pytest.mark.unit
async def test_session_title_skips_a_model_that_ignores_json() -> None:
    title_json = '{"session_title": {"has_title": true, "title": "عنوان"}}'
    result, call = await _title_with(["Sure! The title is: عنوان", title_json])

    expected = PromptEngine().load_model_config(PROMPTS_DIR / "chat_session_title.yaml")
    assert result.title == "عنوان"
    assert call.seen == expected["models"][:2]


@pytest.mark.unit
async def test_session_title_gives_up_after_the_last_model() -> None:
    expected = PromptEngine().load_model_config(PROMPTS_DIR / "chat_session_title.yaml")
    bad = ["not json", "[1, 2]", "still prose", "{bad"]
    replies = [bad[i % len(bad)] for i in range(len(expected["models"]))]
    result, call = await _title_with(replies)

    assert result.has_title is False
    assert call.seen == expected["models"]


# --------------------------------------------------------------------------
# Free last-resort tail: billing, deadline, position
# --------------------------------------------------------------------------

MIN_FREE_TAIL = 2
RATE_LIMITED_FREE_ROUTE = "routeway"  # 5 req/min: only ever the last entry


def _is_free(model: str) -> bool:
    price = _prices()[model]
    return price["input"] == 0 and price["output"] == 0


@pytest.mark.unit
@pytest.mark.parametrize("prompt", PROMPT_FILES, ids=lambda path: path.stem)
def test_chain_ends_with_a_free_tail_from_several_routes(prompt: Path) -> None:
    models = _chain(prompt)
    free = [_is_free(model) for model in models]
    first_free = free.index(True)
    tail = models[first_free:]

    # Free models only at the end, after every paid or subscription one.
    assert all(free[first_free:]), models
    assert len(tail) >= MIN_FREE_TAIL, tail
    assert len({route_of(model) for model in tail}) >= MIN_FREE_TAIL, tail
    # routeway (5 req/min) is the last Omniroute entry; only direct entries
    # (another network path, used when Omniroute is down) may follow it.
    omniroute = [m for m in models if not m.startswith("direct:")]
    routeway = [m for m in omniroute if route_of(m) == RATE_LIMITED_FREE_ROUTE]
    assert routeway in ([], [omniroute[-1]]), models


@pytest.mark.unit
@pytest.mark.parametrize(
    "model",
    [
        "auto/best-free",
        "orcarouter/deepseek/deepseek-v4-flash-free",
        "routeway/deepseek-v4-flash:free",
        "openrouter/free",
        "some/model:free",
    ],
)
def test_free_models_are_billed_zero(model: str) -> None:
    from utils.billing import finance

    usage = {"total_tokens": 10_000}
    assert finance.estimate_text_cost(model=model, usage=usage) == pytest.approx(0)
    assert finance.estimate_text_cost(
        model=model, usage=usage, raw_cost=5
    ) == pytest.approx(0)


@pytest.mark.unit
@pytest.mark.parametrize(
    "model",
    ["codex/gpt-6-luna", "groq/openai/gpt-oss-120b", "x/paid-free-ish", "", None],
)
def test_paid_or_unknown_models_are_billed(model: str | None) -> None:
    from utils.billing import finance
    from utils.billing.free_models import is_free_model

    assert is_free_model(model) is False
    usage = {"total_tokens": 10_000}
    assert finance.estimate_text_cost(model=model, usage=usage) > 0


@pytest.mark.unit
def test_unreadable_price_table_frees_nothing(tmp_path: Path) -> None:
    from utils.billing.free_models import zero_priced_models

    assert zero_priced_models(tmp_path / "missing.yaml") == frozenset()
    bad = tmp_path / "bad.yaml"
    bad.write_text("models: [", encoding="utf-8")
    assert zero_priced_models(bad) == frozenset()
    flat = tmp_path / "flat.yaml"
    flat.write_text("- a\n", encoding="utf-8")
    assert zero_priced_models(flat) == frozenset()
    table = tmp_path / "table.yaml"
    table.write_text(
        "models:\n  f: {input: 0, output: 0}\n  p: {input: 0, output: 1}\n  x: 3\n",
        encoding="utf-8",
    )
    assert zero_priced_models(table) == frozenset({"f"})


@pytest.mark.unit
def test_billing_uses_the_chain_id_not_the_upstream_name() -> None:
    # auto/best-free answers as "openai/gpt-oss-120b"; it must still bill 0.
    meta = {
        "model": "openai/gpt-oss-120b",
        "chain_model": "auto/best-free",
        "usage": {"total_tokens": 10_000},
    }
    assert or_client.billed_model(meta) == "auto/best-free"
    assert promptic_services._cost_for(meta) == pytest.approx(0)
    assert promptic_services._cost_for({**meta, "chain_model": None}) > 0
    assert or_client.billed_model({}, "fallback") == "fallback"


@pytest.mark.unit
async def test_chain_reply_names_the_chain_model(routes) -> None:
    router = Router({"a": GATEWAY_502, "auto/best-free": _ok("openai/gpt-oss-120b")})
    with _serve(router):
        text, meta = await promptic_services.call_openrouter(
            "s", "u", fallback_models=["a", "auto/best-free"], return_meta=True
        )

    assert text == "سلام"
    assert meta["model"] == "openai/gpt-oss-120b"
    assert meta["chain_model"] == "auto/best-free"


@pytest.mark.unit
def _chat(chars: int, max_tokens: int | None = None) -> dict:
    body: dict = {"messages": [{"role": "user", "content": "x" * chars}]}
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    return body


@pytest.mark.unit
@pytest.mark.parametrize(
    ("body", "deadline"),
    [
        # A title: ~300 input tokens, 80 out -> the 60 s floor.
        (_chat(1200, 80), 60.0),
        # No max_tokens counts FREE_TAIL_DEFAULT_MAX_TOKENS (4000): 30 + 80.
        ({}, 110.0),
        # A 12,000-character chunk with max_tokens 8000: 30 + 20 * 11 = 250.
        (_chat(12_000, 8000), 250.0),
        # Huge input stops at the ceiling.
        (_chat(400_000, 8000), 600.0),
        # Multi-part content counts its text parts.
        (
            {
                "messages": [
                    {"content": [{"type": "text", "text": "x" * 12_000}, "skip"]},
                    "not a message",
                ],
                "max_tokens": 8000,
            },
            250.0,
        ),
        ({"max_tokens": True}, 110.0),
    ],
    ids=["title", "default", "long-chunk", "ceiling", "parts", "bad-max"],
)
def test_free_tail_deadline_scales_with_the_request(
    body: dict, deadline: float
) -> None:
    assert or_client.free_tail_deadline(body) == pytest.approx(deadline)


@pytest.mark.unit
def test_long_request_gets_a_longer_free_attempt_than_a_short_one() -> None:
    short = or_client._attempt_timeout("auto/best-free", 600.0, _chat(400, 80))
    long = or_client._attempt_timeout("auto/best-free", 600.0, _chat(12_000, 8000))

    assert short == pytest.approx(or_client.FREE_TAIL_TIMEOUT_S)
    assert long > short
    # A free attempt is not cut at the caller's 120 s (the docs' 250 s is
    # real); the chain budget caps it instead. Paid models keep their own.
    long_body = _chat(12_000, 8000)
    assert or_client._attempt_timeout(
        "auto/best-free", 120.0, long_body
    ) == pytest.approx(250)
    assert or_client._attempt_timeout(
        "codex/gpt-6-luna", 120.0, _chat(10)
    ) == pytest.approx(120)


@pytest.mark.unit
async def test_slow_free_model_is_cut_and_the_next_one_serves(routes) -> None:
    import asyncio

    tried: list[tuple[str, float]] = []

    async def post(body: dict, **kwargs: object) -> dict:
        model = body["model"]
        tried.append((model, kwargs["http_timeout"]))
        if model == "auto/best-free":
            await asyncio.sleep(5)
        return {"model": model, "choices": [{"message": {"content": "ok"}}]}

    with (
        patch.object(or_client, "_post_chat_json", post),
        patch.object(or_client, "free_tail_deadline", return_value=0.05),
    ):
        data = await or_client.complete_chat_json(
            _body(),
            fallback_models=[
                "auto/best-free",
                "orcarouter/deepseek/deepseek-v4-flash-free",
            ],
        )

    assert data["chain_model"] == "orcarouter/deepseek/deepseek-v4-flash-free"
    assert [model for model, _timeout in tried] == [
        "auto/best-free",
        "orcarouter/deepseek/deepseek-v4-flash-free",
    ]
    assert tried[0][1] == pytest.approx(0.05)
    line = _chain_lines(routes)[0][1]
    assert "auto/best-free:408/deadline" in line


# --------------------------------------------------------------------------
# Whole-chain deadline and router-down fail-fast
# --------------------------------------------------------------------------


def _connection_error(model: str) -> or_client.OpenRouterRetryableError:
    return or_client.OpenRouterRetryableError(
        503, f"{model}: connect failed", failure=or_client._CONNECTION_FAILURE
    )


def _fake_post(behaviour: dict[str, object], tried: list[str]):
    async def post(body: dict, **_kwargs: object) -> dict:
        import asyncio

        model = body["model"]
        tried.append(model)
        action = behaviour[model]
        if isinstance(action, Exception):
            raise action
        if isinstance(action, float):
            await asyncio.sleep(action)
        return {"model": model, "choices": [{"message": {"content": "ok"}}]}

    return post


@pytest.mark.unit
def test_chain_budget_defaults_to_the_interactive_deadline() -> None:
    assert or_client.ModelChain(("a",)).budget_s == pytest.approx(
        Settings.llm_chain_deadline_s
    )
    assert or_client.ModelChain(("a",), deadline_s=7.0).budget_s == pytest.approx(7)


@pytest.mark.unit
def test_background_paths_get_the_background_budget(tmp_path: Path) -> None:
    from apps.ocr.refine import refine_model_chain

    cfg = {"models": ["a", "b"]}
    interactive = promptic_services.prompt_model_chain(cfg, "p")
    background = promptic_services.prompt_model_chain(cfg, "p", background=True)

    assert interactive.budget_s == pytest.approx(Settings.llm_chain_deadline_s)
    assert background.budget_s == pytest.approx(
        Settings.llm_chain_background_deadline_s
    )
    assert refine_model_chain().budget_s == pytest.approx(
        Settings.llm_chain_background_deadline_s
    )


@pytest.mark.unit
def test_waiting_applies_the_prompt_deadline_only_inside() -> None:
    # dictation's plain keyboard cleanup runs inside waiting() (AI-TOOLKIT-3C:
    # the helper was missing and every such cleanup failed with a 500).
    cfg = {"models": ["a", "b"], "deadline_s": 12}
    with promptic_services.waiting():
        assert promptic_services.prompt_model_chain(cfg, "p").budget_s == 12
    outside = promptic_services.prompt_model_chain(cfg, "p")
    assert outside.budget_s == pytest.approx(Settings.llm_chain_deadline_s)


@pytest.mark.unit
async def test_chain_stops_when_its_overall_deadline_is_spent(routes) -> None:
    tried: list[str] = []
    chain = or_client.ModelChain(("a", "b", "c"), name="summarize", deadline_s=0.1)
    with (
        patch.object(or_client, "_post_chat_json", _fake_post({"a": 5.0}, tried)),
        pytest.raises(or_client.OpenRouterRetryableError) as exc,
    ):
        await or_client.complete_chat_json(_body(), fallback_models=chain)

    # `a` is cut at the chain budget; nothing else starts after it.
    assert tried == ["a"]
    assert exc.value.failure.reason == "deadline"
    line = _chain_lines(routes)[0][1]
    assert "a:408/deadline" in line
    assert line.endswith("stopped=chain_deadline")


@pytest.mark.unit
async def test_two_router_silences_in_a_row_fail_fast(routes) -> None:
    tried: list[str] = []
    behaviour = {
        "a": _connection_error("a"),
        "b": _connection_error("b"),
        "c": 0.0,
    }
    with (
        patch.object(or_client, "_post_chat_json", _fake_post(behaviour, tried)),
        pytest.raises(or_client.RouterUnavailableError),
    ):
        await or_client.complete_chat_json(_body(), fallback_models=["a", "b", "c"])

    assert tried == ["a", "b"]
    assert _chain_lines(routes)[0][1].endswith("stopped=router_unreachable")


@pytest.mark.unit
async def test_an_http_answer_resets_the_router_silence_count(routes) -> None:
    tried: list[str] = []
    behaviour = {
        "a": _connection_error("a"),
        "b": or_client.OpenRouterRetryableError(502, "bad gateway"),
        "c": _connection_error("c"),
        "d": 0.0,
    }
    with patch.object(or_client, "_post_chat_json", _fake_post(behaviour, tried)):
        data = await or_client.complete_chat_json(
            _body(), fallback_models=["a", "b", "c", "d"]
        )

    assert data["chain_model"] == "d"
    assert tried == ["a", "b", "c", "d"]


@pytest.mark.unit
async def test_direct_openrouter_failures_do_not_count_as_router_silence(
    routes,
) -> None:
    tried: list[str] = []
    behaviour = {
        "openrouter/a": _connection_error("openrouter/a"),
        "openrouter/b": _connection_error("openrouter/b"),
        "c": 0.0,
    }
    with (
        patch.object(Settings, "openrouter_api_key", "or-key"),
        patch.object(or_client, "_post_chat_json", _fake_post(behaviour, tried)),
    ):
        data = await or_client.complete_chat_json(
            _body(), fallback_models=["openrouter/a", "openrouter/b", "c"]
        )

    assert data["chain_model"] == "c"


@pytest.mark.unit
async def test_stream_fails_fast_when_the_router_is_silent(routes) -> None:
    router = Router({
        "a": httpx.ConnectError("refused"),
        "b": httpx.ReadTimeout("silent"),
        "c": _sse("c", "ok"),
    })
    with _serve(router), pytest.raises(or_client.RouterUnavailableError):
        _ = [
            d
            async for d in or_client.stream_chat_deltas(
                _body(), fallback_models=["a", "b", "c"]
            )
        ]

    assert router.models == ["a", "b"]


@pytest.mark.unit
async def test_stream_stops_when_its_overall_deadline_is_spent(routes) -> None:
    import time

    def slow_502(_request: httpx.Request) -> httpx.Response:
        time.sleep(0.05)
        return httpx.Response(502, json={"error": {"message": "bad gateway"}})

    router = Router({"a": slow_502, "b": _sse("b", "ok")})
    chain = or_client.ModelChain(("a", "b"), deadline_s=0.01)
    with _serve(router), pytest.raises(or_client.OpenRouterRetryableError):
        _ = [
            d
            async for d in or_client.stream_chat_deltas(_body(), fallback_models=chain)
        ]

    assert router.models == ["a"]
    assert _chain_lines(routes)[0][1].endswith("stopped=chain_deadline")


@pytest.mark.unit
async def test_sticky_skips_alone_log_at_info(routes) -> None:
    router = Router({"a": RATE_LIMITED, "b": _ok("b")})
    chain = or_client.ModelChain(("a", "b"), name="translate")
    with _serve(router):
        await or_client.complete_chat_json(_body(), fallback_models=chain)
        await or_client.complete_chat_json(_body(), fallback_models=chain)

    first, second = _chain_lines(routes)
    assert first[0] == 30  # a real failure on this call
    assert second[0] == 20  # only a:sticky
    assert "skipped=a:sticky" in second[1]


# --------------------------------------------------------------------------
# Stream billing names the serving model, also without a usage chunk
# --------------------------------------------------------------------------


def _sse_without_usage(model: str, text: str):
    def reply(_request: httpx.Request) -> httpx.Response:
        event = {"id": "gen", "model": model, "choices": [{"delta": {"content": text}}]}
        payload = f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n"
        return httpx.Response(
            200, content=payload.encode(), headers={"Content-Type": "text/event-stream"}
        )

    return reply


@pytest.mark.unit
def test_usage_has_tokens() -> None:
    assert or_client.usage_has_tokens({"total_tokens": 3}) is True
    assert or_client.usage_has_tokens({"completion_tokens": 0}) is True
    assert or_client.usage_has_tokens({"model": "x"}) is False
    assert or_client.usage_has_tokens({"total_tokens": True}) is False
    assert or_client.usage_has_tokens(None) is False


async def _stream_task(tmp_path: Path, routes_logger: MagicMock, replies: dict):
    prompt = tmp_path / "p.yaml"
    prompt.write_text(
        "models:\n  - codex/gpt-6-luna\n  - auto/best-free\n"
        "system: s\nprompt: '{{ content }}'\n",
        encoding="utf-8",
    )
    task = MagicMock()
    task.prompt_name = "p"
    task.input_variables = {"content": "hello " * 200}
    task.save = AsyncMock()
    meter = AsyncMock()
    router = Router(replies)
    with (
        _serve(router),
        patch.object(promptic_services.Settings, "prompts_dir", tmp_path),
        patch.object(
            promptic_services.finance, "check_quota", AsyncMock(return_value=1e9)
        ),
        patch.object(promptic_services.finance, "meter_cost", meter),
    ):
        chunks = [chunk async for chunk in promptic_services.invoke_stream(task)]
    return chunks, meter, router


@pytest.mark.unit
async def test_free_model_stream_without_usage_is_billed_zero(
    routes, tmp_path: Path
) -> None:
    chunks, meter, router = await _stream_task(
        tmp_path,
        routes,
        {
            "codex/gpt-6-luna": GATEWAY_502,
            "auto/best-free": _sse_without_usage("openai/gpt-oss-120b", "سلام"),
        },
    )

    assert chunks == ["سلام"]
    assert router.models == ["codex/gpt-6-luna", "auto/best-free"]
    amount = meter.await_args.args[1]
    assert amount == pytest.approx(0)
    meta = meter.await_args.kwargs["meta_data"]["provider_meta"]
    assert meta["model"] == "auto/best-free"


@pytest.mark.unit
async def test_paid_model_stream_without_usage_keeps_the_estimate(
    routes, tmp_path: Path
) -> None:
    _chunks, meter, _router = await _stream_task(
        tmp_path,
        routes,
        {"codex/gpt-6-luna": _sse_without_usage("gpt-6-luna", "hi")},
    )

    assert meter.await_args.args[1] > 0
    meta = meter.await_args.kwargs["meta_data"]["provider_meta"]
    assert meta["model"] == "codex/gpt-6-luna"


@pytest.mark.unit
async def test_model_missing_from_the_omniroute_catalog_fails_over(routes) -> None:
    router = Router({
        "codex/does-not-exist-xyz": OMNIROUTE_NOT_IN_CATALOG,
        "codex/gpt-6-luna": _ok("gpt-6-luna"),
    })
    with _serve(router):
        data = await or_client.complete_chat_json(
            _body(), fallback_models=["codex/does-not-exist-xyz", "codex/gpt-6-luna"]
        )

    assert data["chain_model"] == "codex/gpt-6-luna"
    assert router.models == ["codex/does-not-exist-xyz", "codex/gpt-6-luna"]
    line = _chain_lines(routes)[0][1]
    assert "codex/does-not-exist-xyz:400/model_unavailable" in line


@pytest.mark.unit
async def test_account_needing_verification_fails_over(routes) -> None:
    router = Router({
        "agy/gemini-3.8-flash-tiered": VERIFY_ACCOUNT_403,
        "codex/gpt-6-luna": _ok("gpt-6-luna"),
    })
    with _serve(router):
        data = await or_client.complete_chat_json(
            _body(),
            fallback_models=["agy/gemini-3.8-flash-tiered", "codex/gpt-6-luna"],
        )

    assert data["chain_model"] == "codex/gpt-6-luna"
    assert router.models == ["agy/gemini-3.8-flash-tiered", "codex/gpt-6-luna"]


@pytest.mark.unit
async def test_stream_model_missing_from_the_catalog_fails_over(routes) -> None:
    router = Router({
        "codex/does-not-exist-xyz": OMNIROUTE_NOT_IN_CATALOG,
        "codex/gpt-6-luna": _sse("gpt-6-luna", "ok"),
    })
    with _serve(router):
        deltas = [
            d
            async for d in or_client.stream_chat_deltas(
                _body(),
                fallback_models=["codex/does-not-exist-xyz", "codex/gpt-6-luna"],
            )
        ]

    assert deltas == ["ok"]


@pytest.mark.unit
def test_cleanup_chain_has_no_model_that_returns_the_text_unchanged() -> None:
    # Owner 2026-11-20: Groq qwen3.8-27b, first from 2026-11-15, changed almost
    # nothing (similarity 0.97 vs 0.59 for gpt-6-luna on real dictations).
    chain = PromptEngine().load_model_config(PROMPTS_DIR / "cleanup.yaml")["models"]
    assert "direct:groq/qwen/qwen3.8-27b" not in chain
    # Owner 2026-12-01: the fastest model first (tests/unit/test_fast_cleanup.py).
    assert chain[0] == "direct:groq/openai/gpt-oss-120b"


@pytest.mark.unit
def test_direct_provider_outcomes_are_counted_for_the_rate_limit_alert() -> None:
    # Owner 2026-11-15: tell me when Groq's per-minute cap is hit often, so I
    # can top it up. The alert reads rate_limited / (ok + rate_limited + failed).
    counter = or_client.DIRECT_CALLS
    counter.clear()
    report = or_client._ChainReport(or_client.ModelChain(("direct:groq/m", "b")))
    report.failed(
        "direct:groq/m", RuntimeError("x"), or_client.UpstreamFailure(429, "rate_limit")
    )
    report.failed(
        "direct:groq/m", RuntimeError("x"), or_client.UpstreamFailure(503, "upstream")
    )
    report.failed("b", RuntimeError("x"), or_client.UpstreamFailure(429, "rate_limit"))
    report.log("direct:groq/m")
    assert counter.value(provider="groq", outcome="rate_limited") == 1
    assert counter.value(provider="groq", outcome="failed") == 1
    assert counter.value(provider="groq", outcome="ok") == 1
    assert (
        counter.value(provider="other", outcome="rate_limited") == 0
    )  # "b" is not direct
