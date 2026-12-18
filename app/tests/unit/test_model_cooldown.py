# A model that answered 429 ("rate limit", "cooling down") is skipped by every
# later model-list walk of the process until its cooldown ends, instead of each
# page of an OCR job asking it again and waiting for the same refusal.
#
# HTTP is driven through httpx.MockTransport so classification, routing and
# the chain walk run end to end.

from __future__ import annotations

import json
from unittest.mock import patch

import httpx
import pytest

from server.config import Settings
from utils.integrations import openrouter as or_client

_REAL_CLIENT = httpx.AsyncClient
GATEWAY = "http://omniroute.test/v1"
COOLING = (
    429,
    {
        "error": {
            "message": "All credentials for model a are cooling down",
            "type": "rate_limit_error",
            "code": "model_cooldown",
        }
    },
)
BAD_GATEWAY = (502, {"error": {"message": "Bad gateway"}})
TOO_LARGE = (
    413,
    {
        "error": {
            "message": "Request too large for model b on tokens per minute (TPM)",
            "type": "tokens",
            "code": "rate_limit_exceeded",
        }
    },
)


def _ok(model: str) -> tuple[int, dict]:
    return (
        200,
        {
            "id": f"chatcmpl-{model}",
            "model": model,
            "choices": [{"message": {"role": "assistant", "content": "متن"}}],
            "usage": {"total_tokens": 5},
        },
    )


class Router:
    """Fake router: answers by requested model and records the order."""

    def __init__(self, replies: dict[str, tuple[int, dict]]) -> None:
        self.replies = replies
        self.models: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        self.models.append(model)
        status, body = self.replies[model]
        return httpx.Response(status, json=body)


class Clock:
    """Hand-moved clock for the cooldown."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock():
    fake = Clock()
    with patch.object(or_client.MODEL_COOLDOWNS, "clock", fake):
        yield fake


@pytest.fixture(autouse=True)
def _gateway():
    with (
        patch.object(Settings, "platform_credits_fallback_enabled", True),
        patch.object(Settings, "openai_api_key", "gateway-key"),
        patch.object(Settings, "openai_base_url", GATEWAY),
        patch.object(Settings, "openrouter_api_key", None),
        patch.object(Settings, "llm_model_cooldown_s", 60.0),
        patch.object(or_client, "call_logger"),
    ):
        yield


async def _call(router: Router, models: list[str]) -> dict:
    transport = httpx.MockTransport(router)

    def factory(*args: object, **kwargs: object) -> httpx.AsyncClient:
        kwargs.pop("transport", None)
        return _REAL_CLIENT(*args, transport=transport, **kwargs)

    body = {"model": "ignored", "messages": [{"role": "user", "content": "hi"}]}
    chain = or_client.ModelChain(tuple(models), name="t")
    with patch("utils.integrations.openrouter.httpx.AsyncClient", side_effect=factory):
        return await or_client.complete_chat_json(body, fallback_models=chain)


async def test_next_walk_skips_a_model_that_answered_429(clock) -> None:
    router = Router({"a": COOLING, "b": _ok("b")})

    await _call(router, ["a", "b"])
    await _call(router, ["a", "b"])
    await _call(router, ["a", "b"])

    # "a" is asked once; the other two walks (fresh lists, as every page of a
    # job gets) go straight to "b".
    assert router.models == ["a", "b", "b", "b"]


async def test_model_is_asked_again_when_its_cooldown_ends(clock) -> None:
    router = Router({"a": COOLING, "b": _ok("b")})

    await _call(router, ["a", "b"])
    clock.now += 59
    await _call(router, ["a", "b"])
    clock.now += 2
    await _call(router, ["a", "b"])

    assert router.models == ["a", "b", "b", "a", "b"]


async def test_all_models_cooling_are_still_tried(clock) -> None:
    router = Router({"a": COOLING, "b": COOLING})

    for _ in range(2):
        with pytest.raises(or_client.OpenRouterRequestError):
            await _call(router, ["a", "b"])

    # Nothing is left to prefer, so the list is walked in full as before.
    assert router.models == ["a", "b", "a", "b"]


async def test_cooling_model_is_tried_last_when_the_ready_ones_fail(clock) -> None:
    # Production 2026-12-13 (AI-TOOLKIT-38): every model but Groq was cooling,
    # Groq refused the request as too large for its per-minute limit, and the
    # chain failed without asking the cooling models, which answered again
    # seconds later.
    router = Router({"a": COOLING, "b": _ok("b")})
    await _call(router, ["a", "b"])  # "a" starts cooling
    router.replies = {"a": _ok("a"), "b": TOO_LARGE}

    data = await _call(router, ["a", "b"])

    assert router.models == ["a", "b", "b", "a"]
    assert data["choices"][0]["message"]["content"] == "متن"


async def test_other_failures_do_not_start_a_cooldown(clock) -> None:
    router = Router({"a": BAD_GATEWAY, "b": _ok("b")})

    await _call(router, ["a", "b"])
    await _call(router, ["a", "b"])

    assert router.models == ["a", "b", "a", "b"]
    assert not or_client.MODEL_COOLDOWNS.is_cooling("a")


async def test_cooldown_length_comes_from_settings(clock) -> None:
    router = Router({"a": COOLING, "b": _ok("b")})

    with patch.object(Settings, "llm_model_cooldown_s", 5.0):
        await _call(router, ["a", "b"])
    clock.now += 6
    await _call(router, ["a", "b"])

    assert router.models == ["a", "b", "a", "b"]
