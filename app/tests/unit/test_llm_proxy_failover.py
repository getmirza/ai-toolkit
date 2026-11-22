# Failover and per-attempt audit logging for the OpenAI-compatible chat proxy.
#
# These tests drive the real httpx client through httpx.MockTransport with the
# router's real error shapes (Omniroute 3.8.52: open-sse/utils/error.ts and
# src/sse/handlers/chatHelpers.ts), so status handling, streamed error bodies
# and routing are exercised end to end.

from __future__ import annotations

import json
from collections.abc import Callable
from unittest.mock import MagicMock, patch

import httpx
import pytest

from utils.integrations import openrouter as or_client
from utils.tracing import bind_trace_id, reset_trace_id

_REAL_CLIENT = httpx.AsyncClient
GATEWAY = "http://omniroute.test/v1"
OPENROUTER = "https://openrouter.test/api/v1"
PROMPT = "secret user prompt that must never be logged"

# Omniroute modelCooldownResponse (single-account model cooling down).
COOLDOWN_429 = (
    429,
    {
        "error": {
            "message": "All credentials for model gpt-6.1-sol are cooling down",
            "type": "rate_limit_error",
            "code": "model_cooldown",
            "model": "gpt-6.1-sol",
            "reset_seconds": 7970,
        }
    },
    {"Retry-After": "7970", "X-OmniRoute-Local-Cooldown": "model"},
)
# Omniroute handleNoCredentials, every connection expired (2026-10-20..22).
AUTH_EXPIRED_401 = (
    401,
    {
        "error": {
            "message": "[claude] All 1 connection(s) authentication expired — "
            "please reconnect in the dashboard",
            "type": "authentication_error",
            "code": "invalid_api_key",
        }
    },
    {},
)
# Anthropic through Omniroute (AI-TOOLKIT-7, 2026-10-18).
IDENTITY_400 = (
    400,
    {
        "error": {
            "message": "Identity verification is required to continue.",
            "type": "invalid_request_error",
        }
    },
    {},
)
KEY_POLICY_403 = (
    403,
    {
        "error": {
            "message": "[codex] 1 connection(s) exist but are excluded by policy",
            "type": "permission_error",
        }
    },
    {},
)
GATEWAY_502 = (502, {"error": {"message": "Bad gateway", "type": "server_error"}}, {})


def _ok(model: str, content: str = "سلام") -> tuple[int, dict, dict]:
    return (
        200,
        {
            "id": f"chatcmpl-{model.replace('/', '-')}",
            "object": "chat.completion",
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        },
        {"X-Correlation-Id": f"corr-{model}"},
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


def _client_factory(router: Router) -> Callable[..., httpx.AsyncClient]:
    transport = httpx.MockTransport(router)

    def factory(*args: object, **kwargs: object) -> httpx.AsyncClient:
        kwargs.pop("transport", None)
        return _REAL_CLIENT(*args, transport=transport, **kwargs)

    return factory


@pytest.fixture
def routes():
    """Production-like routing: Omniroute gateway plus a direct OpenRouter key."""
    with (
        patch.object(or_client.Settings, "platform_credits_fallback_enabled", True),
        patch.object(or_client.Settings, "default_model", "mirza-chat"),
        patch.object(
            or_client.Settings, "free_chat_model", "opencode-go/deepseek-v4.1-flash"
        ),
        patch.object(
            or_client.Settings, "platform_credits_fallback_models", ["openrouter/free"]
        ),
        patch.object(
            or_client.Settings,
            "llm_combo_first_steps",
            {"mirza-chat": "codex/gpt-6.1-sol"},
        ),
        patch.object(or_client.Settings, "openai_api_key", "gateway-key"),
        patch.object(or_client.Settings, "openai_base_url", GATEWAY),
        patch.object(or_client.Settings, "openrouter_api_key", "or-key"),
        patch.object(or_client.Settings, "openrouter_base_url", OPENROUTER),
        # These tests cover the platform fallback chain and use "mirza-chat"
        # as a router combo name. A request for the automatic chat model
        # walks its own list instead (tests/unit/test_chat_chain.py).
        patch.object(or_client, "auto_chat_chain", return_value=None),
        patch.object(or_client, "logger") as logger,
        patch.object(or_client, "call_logger") as call_logger,
    ):
        yield logger, call_logger


def _serve(router: Router):
    return patch(
        "utils.integrations.openrouter.httpx.AsyncClient",
        side_effect=_client_factory(router),
    )


def _body(model: str) -> dict:
    return {"model": model, "messages": [{"role": "user", "content": PROMPT}]}


def _call_lines(call_logger: MagicMock) -> list[tuple[int, str]]:
    return [
        (call.args[0], call.args[1] % call.args[2:])
        for call in call_logger.log.call_args_list
    ]


def _warning_messages(logger: MagicMock) -> list[str]:
    return [call.args[0] % call.args[1:] for call in logger.warning.call_args_list]


# --------------------------------------------------------------------------
# Failure classification
# --------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("status", "body", "headers", "reason"),
    [
        (*COOLDOWN_429, "rate_limited"),
        (429, {"error": {"message": "slow down"}}, {}, "rate_limited"),
        (408, "", {}, "timeout"),
        (500, "", {}, "server_error"),
        (502, "", {}, "server_error"),
        (503, "", {}, "server_error"),
        (504, "", {}, "server_error"),
        (529, "", {}, "server_error"),
        (*AUTH_EXPIRED_401, "account"),
        (*IDENTITY_400, "account"),
        (*KEY_POLICY_403, "account"),
        (
            403,
            {
                "error": {
                    "message": "[opencode-go/deepseek-v4.1-flash] [403]: An active "
                    "OpenCode Go subscription is required to use OpenCode Go models."
                }
            },
            {},
            "account",
        ),
        (
            400,
            {"error": {"message": "[opencode-go/x] model_capacity (reset after 28m)"}},
            {"Retry-After": "1680"},
            "cooldown",
        ),
        (402, "no credits", {}, "credits"),
    ],
)
def test_failover_failures_are_classified(status, body, headers, reason) -> None:
    detail = json.dumps(body) if isinstance(body, dict) else body
    failure = or_client.classify_upstream_failure(
        status, detail, httpx.Headers(headers)
    )
    assert failure is not None
    assert failure.reason == reason
    assert failure.status == status


@pytest.mark.unit
@pytest.mark.parametrize(
    ("status", "body"),
    [
        (
            400,
            {
                "error": {
                    "message": "Invalid request body",
                    "type": "invalid_request_error",
                }
            },
        ),
        (
            400,
            {
                "error": {
                    "message": "maximum context length is 128000 tokens",
                    "code": "context_length_exceeded",
                }
            },
        ),
        (404, {"error": {"message": "Model not found"}}),
        (
            403,
            {
                "error": {
                    "code": 403,
                    "message": "Your input was flagged",
                    "metadata": {"reasons": ["x"]},
                }
            },
        ),
        (413, "Stream response exceeded 10 bytes"),
        (200, ""),
    ],
)
def test_request_errors_are_not_failover(status, body) -> None:
    detail = json.dumps(body) if isinstance(body, dict) else body
    assert or_client.classify_upstream_failure(status, detail) is None


@pytest.mark.unit
def test_router_cooldown_is_detected_from_header_or_code() -> None:
    by_header = or_client.classify_upstream_failure(
        429, "{}", httpx.Headers({"X-OmniRoute-Local-Cooldown": "model"})
    )
    by_code = or_client.classify_upstream_failure(
        429, json.dumps({"error": {"code": "model_cooldown"}})
    )
    upstream = or_client.classify_upstream_failure(429, "rate limited upstream")
    assert by_header is not None and by_header.router_cooldown
    assert by_code is not None and by_code.router_cooldown
    assert upstream is not None and not upstream.router_cooldown


@pytest.mark.unit
@pytest.mark.usefixtures("routes")
def test_combo_whose_first_step_failed_is_skipped_unless_router_cooldown() -> None:
    body = _body("codex/gpt-6.1-sol")
    failed = or_client.UpstreamFailure(502, "server_error")
    cooling = or_client.UpstreamFailure(429, "rate_limited", router_cooldown=True)

    skipped = or_client.platform_fallback_bodies(body, api_key=None, failure=failed)
    kept = or_client.platform_fallback_bodies(body, api_key=None, failure=cooling)

    assert [b["model"] for b in skipped] == [
        "opencode-go/deepseek-v4.1-flash",
        "openrouter/free",
    ]
    assert [b["model"] for b in kept] == [
        "mirza-chat",
        "opencode-go/deepseek-v4.1-flash",
        "openrouter/free",
    ]


@pytest.mark.unit
def test_combo_first_steps_setting_parses_pairs() -> None:
    from server.config import Settings, parse_model_pairs

    assert parse_model_pairs(" mirza-chat = codex/gpt-6.1-sol ,bad, x=,=y") == {
        "mirza-chat": "codex/gpt-6.1-sol"
    }
    assert parse_model_pairs("") == {}
    assert isinstance(Settings.llm_combo_first_steps, dict)


# --------------------------------------------------------------------------
# Non-streaming proxy: post_chat_completion_unchecked (MIRZA-BOT-3)
# --------------------------------------------------------------------------


@pytest.mark.unit
async def test_proxy_cooldown_429_is_served_by_default_combo(routes) -> None:
    logger, _ = routes
    router = Router({
        "codex/gpt-6.1-sol": COOLDOWN_429,
        "mirza-chat": _ok("kr/claude-sonnet-4.5"),
    })
    with _serve(router):
        resp = await or_client.post_chat_completion_unchecked(
            _body("codex/gpt-6.1-sol")
        )

    assert resp.status_code == 200
    assert resp.json()["model"] == "kr/claude-sonnet-4.5"
    # The router skips its own cooling step, so the combo is a valid fallback.
    assert router.models == ["codex/gpt-6.1-sol", "mirza-chat"]
    started = _warning_messages(logger)
    assert started == [
        (
            "platform_provider.fallback_started requested_model=codex/gpt-6.1-sol "
            "status=429 reason=rate_limited fallback_models=mirza-chat,"
            "opencode-go/deepseek-v4.1-flash,openrouter/free"
        )
    ]
    logger.critical.assert_not_called()


@pytest.mark.unit
async def test_proxy_server_error_does_not_retry_failed_model_via_combo(routes) -> None:
    router = Router({
        "codex/gpt-6.1-sol": GATEWAY_502,
        "opencode-go/deepseek-v4.1-flash": _ok("opencode-go/deepseek-v4.1-flash"),
    })
    with _serve(router):
        resp = await or_client.post_chat_completion_unchecked(
            _body("codex/gpt-6.1-sol")
        )

    assert resp.status_code == 200
    # mirza-chat starts with codex/gpt-6.1-sol, which just failed: skipped.
    assert router.models == ["codex/gpt-6.1-sol", "opencode-go/deepseek-v4.1-flash"]


@pytest.mark.unit
@pytest.mark.parametrize(
    "failure",
    [AUTH_EXPIRED_401, IDENTITY_400, KEY_POLICY_403, GATEWAY_502],
    ids=["auth-expired-401", "identity-400", "key-policy-403", "gateway-502"],
)
async def test_proxy_account_and_server_errors_fail_over(routes, failure) -> None:
    router = Router({
        "cc/claude-sonnet-5-5": failure,
        "mirza-chat": _ok("kr/claude-sonnet-4.5"),
    })
    with _serve(router):
        resp = await or_client.post_chat_completion_unchecked(
            _body("cc/claude-sonnet-5-5")
        )

    assert resp.status_code == 200
    assert router.models == ["cc/claude-sonnet-5-5", "mirza-chat"]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("status", "body"),
    [
        (400, {"error": {"message": "Invalid request body"}}),
        (
            400,
            {
                "error": {
                    "message": "maximum context length exceeded",
                    "code": "context_length_exceeded",
                }
            },
        ),
        (404, {"error": {"message": "Model not found"}}),
    ],
)
async def test_proxy_request_errors_are_returned_unchanged(
    routes, status, body
) -> None:
    router = Router({"codex/gpt-6.1-sol": (status, body, {})})
    with _serve(router):
        resp = await or_client.post_chat_completion_unchecked(
            _body("codex/gpt-6.1-sol")
        )

    assert resp.status_code == status
    assert router.models == ["codex/gpt-6.1-sol"]


@pytest.mark.unit
async def test_proxy_explicit_api_key_never_falls_back(routes) -> None:
    router = Router({"codex/gpt-6.1-sol": COOLDOWN_429})
    with _serve(router):
        resp = await or_client.post_chat_completion_unchecked(
            _body("codex/gpt-6.1-sol"), api_key="caller-key"
        )

    assert resp.status_code == 429
    assert router.models == ["codex/gpt-6.1-sol"]
    assert router.requests[0].headers["Authorization"] == "Bearer caller-key"


@pytest.mark.unit
async def test_proxy_connection_error_falls_back(routes) -> None:
    router = Router({
        "mirza-chat": httpx.ConnectError("Connection refused"),
        "opencode-go/deepseek-v4.1-flash": _ok("opencode-go/deepseek-v4.1-flash"),
    })
    with _serve(router):
        resp = await or_client.post_chat_completion_unchecked(_body("mirza-chat"))

    assert resp.status_code == 200
    assert router.models == ["mirza-chat", "opencode-go/deepseek-v4.1-flash"]


@pytest.mark.unit
async def test_proxy_connection_error_is_raised_when_no_fallback_serves(routes) -> None:
    router = Router({
        "mirza-chat": httpx.ConnectError("Connection refused"),
        "opencode-go/deepseek-v4.1-flash": GATEWAY_502,
        "openrouter/free": httpx.ConnectError("Connection refused"),
    })
    with _serve(router), pytest.raises(httpx.ConnectError):
        await or_client.post_chat_completion_unchecked(_body("mirza-chat"))

    assert router.models == [
        "mirza-chat",
        "opencode-go/deepseek-v4.1-flash",
        "openrouter/free",
    ]


@pytest.mark.unit
async def test_proxy_returns_primary_error_when_every_fallback_fails(routes) -> None:
    logger, _ = routes
    router = Router({
        "paid/model": COOLDOWN_429,
        "mirza-chat": GATEWAY_502,
        "opencode-go/deepseek-v4.1-flash": GATEWAY_502,
        "openrouter/free": GATEWAY_502,
    })
    with _serve(router):
        resp = await or_client.post_chat_completion_unchecked(_body("paid/model"))

    assert resp.status_code == 429
    assert resp.headers["Retry-After"] == "7970"
    assert len(router.models) == 4
    logger.critical.assert_called_once()
    assert logger.critical.call_args.args[0].startswith(
        "platform_credits.fallback_failed"
    )


@pytest.mark.unit
async def test_proxy_primary_call_routes_by_model(routes) -> None:
    router = Router({"google/gemini-3-flash": _ok("google/gemini-3-flash")})
    with _serve(router):
        resp = await or_client.post_chat_completion_unchecked(
            _body("google/gemini-3-flash")
        )

    assert resp.status_code == 200
    request = router.requests[0]
    assert str(request.url) == f"{OPENROUTER}/chat/completions"
    assert request.headers["Authorization"] == "Bearer or-key"


@pytest.mark.unit
async def test_openrouter_models_use_gateway_without_openrouter_key(routes) -> None:
    router = Router({"google/gemini-3-flash": _ok("google/gemini-3-flash")})
    with (
        patch.object(or_client.Settings, "openrouter_api_key", None),
        _serve(router),
    ):
        await or_client.post_chat_completion_unchecked(_body("google/gemini-3-flash"))

    request = router.requests[0]
    assert str(request.url) == f"{GATEWAY}/chat/completions"
    assert request.headers["Authorization"] == "Bearer gateway-key"


# --------------------------------------------------------------------------
# One llm.call line per attempt
# --------------------------------------------------------------------------


@pytest.mark.unit
async def test_each_attempt_logs_one_llm_call_line(routes) -> None:
    _, call_logger = routes
    router = Router({
        "codex/gpt-6.1-sol": (
            *COOLDOWN_429[:2],
            {**COOLDOWN_429[2], "X-Correlation-Id": "corr-429"},
        ),
        "mirza-chat": _ok("kr/claude-sonnet-4.5"),
    })
    token = bind_trace_id("01a15441-6b25-7298-9090-43a7133b0d26")
    try:
        with _serve(router):
            await or_client.post_chat_completion_unchecked(_body("codex/gpt-6.1-sol"))
    finally:
        reset_trace_id(token)

    (level0, line0), (level1, line1) = _call_lines(call_logger)
    assert level0 == or_client.logging.WARNING
    assert line0.startswith(
        "llm.call trace_id=01a15441-6b25-7298-9090-43a7133b0d26 step=0 "
        "requested_model=codex/gpt-6.1-sol served_model=- status=429 latency_ms="
    )
    assert "host=omniroute.test router_request_id=corr-429" in line0
    assert (
        "outcome=error error=rate_limit_error model_cooldown All credentials" in line0
    )
    assert level1 == or_client.logging.INFO
    assert (
        "step=1 requested_model=mirza-chat served_model=kr/claude-sonnet-4.5 status=200"
        in line1
    )
    assert "router_request_id=corr-kr/claude-sonnet-4.5" in line1
    assert "response_id=chatcmpl-kr-claude-sonnet-4.5 outcome=ok error=-" in line1
    assert all(PROMPT not in line for _, line in _call_lines(call_logger))


@pytest.mark.unit
async def test_complete_chat_json_logs_attempts_and_served_fallback(routes) -> None:
    logger, call_logger = routes
    router = Router({
        "cc/claude-sonnet-5-5": AUTH_EXPIRED_401,
        "mirza-chat": _ok("kr/claude-sonnet-4.5"),
    })
    with _serve(router):
        data = await or_client.complete_chat_json(_body("cc/claude-sonnet-5-5"))

    assert data["model"] == "kr/claude-sonnet-4.5"
    lines = [line for _, line in _call_lines(call_logger)]
    assert "step=0 requested_model=cc/claude-sonnet-5-5" in lines[0]
    assert "status=401" in lines[0]
    assert "authentication expired" in lines[0]
    assert (
        "step=1 requested_model=mirza-chat served_model=kr/claude-sonnet-4.5"
        in lines[1]
    )
    info = [call.args[0] % call.args[1:] for call in logger.info.call_args_list]
    assert (
        "platform_provider.fallback_served requested_model=cc/claude-sonnet-5-5 "
        "served_by=mirza-chat step=1"
    ) in info


# --------------------------------------------------------------------------
# Streaming: deltas (promptic/chat) and raw bytes (openai_compat proxy)
# --------------------------------------------------------------------------


def _sse(model: str, *contents: str) -> Callable[[httpx.Request], httpx.Response]:
    def reply(_request: httpx.Request) -> httpx.Response:
        events = [
            {
                "id": f"gen-{model}",
                "model": model,
                "choices": [{"delta": {"content": text}}],
            }
            for text in contents
        ]
        events.append({
            "id": f"gen-{model}",
            "model": model,
            "choices": [{"delta": {}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 7},
        })
        payload = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        return httpx.Response(
            200,
            content=(payload + "data: [DONE]\n\n").encode(),
            headers={
                "Content-Type": "text/event-stream",
                "X-Correlation-Id": "corr-sse",
            },
        )

    return reply


@pytest.mark.unit
@pytest.mark.parametrize(
    "failure",
    [COOLDOWN_429, IDENTITY_400, AUTH_EXPIRED_401, GATEWAY_502],
    ids=["cooldown-429", "identity-400", "auth-expired-401", "gateway-502"],
)
async def test_stream_deltas_fail_over_before_first_chunk(routes, failure) -> None:
    router = Router({
        "cc/claude-sonnet-5-5": failure,
        "mirza-chat": _sse("kr/claude-sonnet-4.5", "خلاصه"),
    })
    with _serve(router):
        pairs = [
            pair
            async for pair in or_client.stream_chat_deltas_with_usage(
                _body("cc/claude-sonnet-5-5")
            )
        ]

    assert pairs[0] == ("خلاصه", None)
    # Billing names the model that served the call (the fallback).
    assert pairs[-1][1]["model"] == "mirza-chat"
    assert router.models == ["cc/claude-sonnet-5-5", "mirza-chat"]


class _UnreadBody(httpx.AsyncByteStream):
    """A network-like body: nothing is read until the client asks for it."""

    def __init__(self, data: bytes) -> None:
        self._data = data

    async def __aiter__(self):
        yield self._data

    async def aclose(self) -> None:
        return None


@pytest.mark.unit
async def test_stream_error_body_is_read_before_it_is_classified(routes) -> None:
    # A real streamed 400 arrives unread; without reading it, the account
    # error in its body cannot be told apart from a bad request.
    body = json.dumps(IDENTITY_400[1]).encode()
    router = Router({
        "cc/claude-sonnet-5-5": lambda _request: httpx.Response(
            400, stream=_UnreadBody(body), headers={"Content-Type": "application/json"}
        ),
        "mirza-chat": _sse("kr/claude-sonnet-4.5", "ok"),
    })
    with _serve(router):
        deltas = [
            delta
            async for delta in or_client.stream_chat_deltas(
                _body("cc/claude-sonnet-5-5")
            )
        ]

    assert deltas == ["ok"]
    assert router.models == ["cc/claude-sonnet-5-5", "mirza-chat"]


@pytest.mark.unit
async def test_stream_deltas_connection_error_falls_back(routes) -> None:
    router = Router({
        "mirza-chat": httpx.ConnectError("Connection refused"),
        "opencode-go/deepseek-v4.1-flash": _sse("deepseek-v4.1-flash", "ok"),
    })
    with _serve(router):
        deltas = [
            delta async for delta in or_client.stream_chat_deltas(_body("mirza-chat"))
        ]

    assert deltas == ["ok"]


@pytest.mark.unit
async def test_stream_deltas_bad_request_is_not_retried(routes) -> None:
    router = Router({
        "codex/gpt-6.1-sol": (400, {"error": {"message": "Invalid request body"}}, {}),
    })
    with _serve(router), pytest.raises(or_client.OpenRouterRequestError) as exc:
        _ = [
            pair
            async for pair in or_client.stream_chat_deltas_with_usage(
                _body("codex/gpt-6.1-sol")
            )
        ]

    assert "Invalid request body" in str(exc.value)
    assert router.models == ["codex/gpt-6.1-sol"]


@pytest.mark.unit
async def test_stream_bytes_fail_over_and_log_served_model(routes) -> None:
    _, call_logger = routes
    router = Router({
        "codex/gpt-6.1-sol": GATEWAY_502,
        "opencode-go/deepseek-v4.1-flash": _sse("deepseek-v4.1-flash", "a", "b"),
    })
    with _serve(router):
        chunks = [
            chunk
            async for chunk in or_client.stream_chat_completion_bytes(
                _body("codex/gpt-6.1-sol")
            )
        ]

    joined = b"".join(chunks)
    assert b'"content": "a"' in joined
    assert b"[DONE]" in joined
    assert router.models == ["codex/gpt-6.1-sol", "opencode-go/deepseek-v4.1-flash"]
    lines = _call_lines(call_logger)
    assert len(lines) == 2
    assert "step=0 requested_model=codex/gpt-6.1-sol" in lines[0][1]
    assert "status=502" in lines[0][1]
    assert "stream=true" in lines[0][1]
    assert lines[1][0] == or_client.logging.INFO
    assert (
        "step=1 requested_model=opencode-go/deepseek-v4.1-flash "
        "served_model=deepseek-v4.1-flash status=200"
    ) in lines[1][1]
    assert (
        "router_request_id=corr-sse response_id=gen-deepseek-v4.1-flash" in lines[1][1]
    )


@pytest.mark.unit
async def test_stream_bytes_connection_error_becomes_upstream_error(routes) -> None:
    router = Router({"codex/gpt-6.1-sol": httpx.ConnectError("Connection refused")})
    with (
        patch.object(or_client.Settings, "platform_credits_fallback_enabled", False),
        _serve(router),
        pytest.raises(or_client.OpenRouterError) as exc,
    ):
        _ = [
            chunk
            async for chunk in or_client.stream_chat_completion_bytes(
                _body("codex/gpt-6.1-sol")
            )
        ]

    assert exc.value.status_code == 503
    assert "ConnectError" in exc.value.detail


@pytest.mark.unit
async def test_stream_that_started_is_not_restarted_on_error(routes) -> None:
    async def broken(body, *, url, headers, http_timeout, call=None):
        yield b"data: partial\n\n"
        raise or_client.OpenRouterError(502, "upstream reset")

    with patch.object(
        or_client, "_iter_completion_bytes", side_effect=broken
    ) as opened:
        stream = or_client.stream_chat_completion_bytes(_body("codex/gpt-6.1-sol"))
        first = await anext(stream)
        with pytest.raises(or_client.OpenRouterError):
            await anext(stream)

    assert first == b"data: partial\n\n"
    assert opened.call_count == 1


@pytest.mark.unit
async def test_stream_closed_by_consumer_logs_aborted_attempt(routes) -> None:
    _, call_logger = routes
    router = Router({"mirza-chat": _sse("kr/claude-sonnet-4.5", "a", "b", "c")})
    with _serve(router):
        stream = or_client.stream_chat_deltas_with_usage(_body("mirza-chat"))
        first = await anext(stream)
        await stream.aclose()

    assert first == ("a", None)
    ((level, line),) = _call_lines(call_logger)
    assert level == or_client.logging.INFO
    assert "outcome=aborted" in line
    assert "served_model=kr/claude-sonnet-4.5" in line


# --------------------------------------------------------------------------
# Omniroute's slow stream path: HTTP 200, keepalives, then an in-band error
# --------------------------------------------------------------------------

# open-sse/utils/earlyStreamKeepalive.ts (Omniroute 3.8.52): a stream without
# a first byte after ~1 s is committed to HTTP 200 and starts with this frame
# (OPENAI_KEEPALIVE_FRAME), repeated until the handler answers.
OMNIROUTE_KEEPALIVE = (
    b'data: {"id":"chatcmpl-keepalive","object":"chat.completion.chunk",'
    b'"created":0,"model":"keepalive","choices":[{"index":0,"delta":{},'
    b'"finish_reason":null}]}\n\n'
)
# A handler that then rejects sends OPENAI_CHAT_ERROR_FRAME ...
OMNIROUTE_STREAM_ERROR = (
    b'data: {"error":{"message":"Upstream stream failed before completion.",'
    b'"type":"stream_error"}}\n\n'
)


def _in_band(body: dict) -> bytes:
    """... and a handler error response is framed in-band as its JSON body."""
    return b"data: " + json.dumps(body, separators=(",", ":")).encode() + b"\n\n"


IN_BAND_502 = _in_band({
    "error": {"message": "Bad gateway", "type": "server_error", "code": "bad_gateway"}
})
IN_BAND_IDENTITY_400 = _in_band(IDENTITY_400[1])
IN_BAND_AUTH_EXPIRED_401 = _in_band(AUTH_EXPIRED_401[1])
IN_BAND_CONTEXT_400 = _in_band({
    "error": {
        "message": "maximum context length is 128000 tokens",
        "type": "invalid_request_error",
        "code": "context_length_exceeded",
    }
})


class _ChunkedBody(httpx.AsyncByteStream):
    """A network body that arrives in pieces of ``size`` bytes."""

    def __init__(self, data: bytes, size: int) -> None:
        self._data = data
        self._size = size

    async def __aiter__(self):
        for start in range(0, len(self._data), self._size):
            yield self._data[start : start + self._size]

    async def aclose(self) -> None:
        return None


def _sse_events(model: str, *contents: str) -> bytes:
    events = [
        {"id": f"gen-{model}", "model": model, "choices": [{"delta": {"content": c}}]}
        for c in contents
    ]
    return b"".join(
        b"data: " + json.dumps(event, ensure_ascii=False).encode() + b"\n\n"
        for event in events
    )


def _slow_stream(
    *frames: bytes, size: int = 1 << 20
) -> Callable[[httpx.Request], httpx.Response]:
    """Omniroute's slow path: HTTP 200, two keepalives, then ``frames``."""

    def reply(_request: httpx.Request) -> httpx.Response:
        payload = OMNIROUTE_KEEPALIVE * 2 + b"".join(frames)
        return httpx.Response(
            200,
            stream=_ChunkedBody(payload, size),
            headers={
                "Content-Type": "text/event-stream",
                "X-Correlation-Id": "corr-slow",
            },
        )

    return reply


async def _collect_deltas(model: str) -> list[tuple[str, dict | None]]:
    return [
        pair async for pair in or_client.stream_chat_deltas_with_usage(_body(model))
    ]


async def _collect_bytes(model: str) -> list[bytes]:
    return [
        chunk async for chunk in or_client.stream_chat_completion_bytes(_body(model))
    ]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("in_band", "logged_error"),
    [
        (
            OMNIROUTE_STREAM_ERROR,
            "error=in_band stream_error Upstream stream failed before completion.",
        ),
        (IN_BAND_502, "error=in_band server_error bad_gateway Bad gateway"),
        (IN_BAND_IDENTITY_400, "error=in_band invalid_request_error Identity"),
        (
            IN_BAND_AUTH_EXPIRED_401,
            (
                "error=in_band authentication_error invalid_api_key "
                "(authentication expired; please reconnect)"
            ),
        ),
    ],
    ids=["stream-error", "bad-gateway", "identity-400", "auth-expired-401"],
)
async def test_slow_stream_in_band_error_fails_over_deltas(
    routes, in_band, logged_error
) -> None:
    _, call_logger = routes
    router = Router({
        "cc/claude-sonnet-5-5": _slow_stream(in_band),
        "mirza-chat": _slow_stream(_sse_events("kr/claude-sonnet-4.5", "ok")),
    })
    with _serve(router):
        pairs = await _collect_deltas("cc/claude-sonnet-5-5")

    # Before: no exception and pairs == [], a silently empty reply.
    assert pairs == [("ok", None)]
    assert router.models == ["cc/claude-sonnet-5-5", "mirza-chat"]
    (level0, line0), (level1, line1) = _call_lines(call_logger)
    assert level0 == or_client.logging.WARNING
    assert "step=0 requested_model=cc/claude-sonnet-5-5 served_model=-" in line0
    assert "status=200" in line0
    assert "router_request_id=corr-slow response_id=- outcome=error" in line0
    assert logged_error in line0
    assert level1 == or_client.logging.INFO
    # The keepalive frame never names the served model.
    assert "served_model=kr/claude-sonnet-4.5 status=200" in line1
    assert "response_id=gen-kr/claude-sonnet-4.5 outcome=ok" in line1


@pytest.mark.unit
async def test_slow_stream_in_band_error_fails_over_bytes(routes) -> None:
    _, call_logger = routes
    router = Router({
        "cc/claude-sonnet-5-5": _slow_stream(OMNIROUTE_STREAM_ERROR),
        "mirza-chat": _slow_stream(_sse_events("kr/claude-sonnet-4.5", "a", "b")),
    })
    with _serve(router):
        chunks = await _collect_bytes("cc/claude-sonnet-5-5")

    joined = b"".join(chunks)
    # Before: the keepalive counted as a started reply, so the error frame was
    # forwarded and the proxy dropped it: an empty "successful" completion.
    assert router.models == ["cc/claude-sonnet-5-5", "mirza-chat"]
    assert b'"content": "a"' in joined
    assert b'"content": "b"' in joined
    assert b"stream_error" not in joined
    # Keepalives are still relayed (as plain bytes) to keep the client alive.
    assert OMNIROUTE_KEEPALIVE in joined
    assert all(type(chunk) is bytes for chunk in chunks)
    (level0, line0), (level1, line1) = _call_lines(call_logger)
    assert level0 == or_client.logging.WARNING
    assert "served_model=- status=200" in line0
    assert "outcome=error error=in_band stream_error" in line0
    assert level1 == or_client.logging.INFO
    assert "served_model=kr/claude-sonnet-4.5" in line1
    assert "outcome=ok" in line1


@pytest.mark.unit
async def test_slow_stream_request_error_is_raised_not_empty(routes) -> None:
    router = Router({"cc/claude-sonnet-5-5": _slow_stream(IN_BAND_CONTEXT_400)})
    with _serve(router):
        with pytest.raises(or_client.OpenRouterRequestError) as deltas_error:
            await _collect_deltas("cc/claude-sonnet-5-5")
        with pytest.raises(or_client.OpenRouterError) as bytes_error:
            await _collect_bytes("cc/claude-sonnet-5-5")

    # A bad request of ours is not retried on another model, but surfaced.
    assert not isinstance(deltas_error.value, or_client.OpenRouterRetryableError)
    assert "context_length_exceeded" in str(deltas_error.value)
    assert bytes_error.value.status_code == 400
    assert bytes_error.value.failure is None
    assert router.models == ["cc/claude-sonnet-5-5", "cc/claude-sonnet-5-5"]


@pytest.mark.unit
async def test_slow_stream_error_after_content_is_raised_not_restarted(
    routes,
) -> None:
    content = _sse_events("kr/claude-sonnet-4.5", "part")
    router = Router({
        "mirza-chat": _slow_stream(content, OMNIROUTE_STREAM_ERROR),
        "opencode-go/deepseek-v4.1-flash": _sse("deepseek-v4.1-flash", "x"),
    })
    with _serve(router):
        deltas = or_client.stream_chat_deltas_with_usage(_body("mirza-chat"))
        assert await anext(deltas) == ("part", None)
        with pytest.raises(or_client.OpenRouterRetryableError):
            await anext(deltas)

        raw = or_client.stream_chat_completion_bytes(_body("mirza-chat"))
        first = await anext(raw)
        with pytest.raises(or_client.OpenRouterError) as exc:
            await anext(raw)

    assert first == OMNIROUTE_KEEPALIVE * 2 + content
    assert exc.value.status_code == 502
    assert "stream_error" in exc.value.detail
    assert router.models == ["mirza-chat", "mirza-chat"]


@pytest.mark.unit
@pytest.mark.parametrize("path", ["deltas", "bytes"])
async def test_keepalive_prefixed_stream_logs_real_served_model(routes, path) -> None:
    _, call_logger = routes
    events = _sse_events("kr/claude-sonnet-4.5", "سلام", " دنیا")
    router = Router({"mirza-chat": _slow_stream(events, size=7)})
    with _serve(router):
        if path == "deltas":
            pairs = await _collect_deltas("mirza-chat")
            assert "".join(delta for delta, _ in pairs) == "سلام دنیا"
        else:
            chunks = await _collect_bytes("mirza-chat")
            assert b"".join(chunks) == OMNIROUTE_KEEPALIVE * 2 + events

    ((level, line),) = _call_lines(call_logger)
    assert level == or_client.logging.INFO
    assert "served_model=kr/claude-sonnet-4.5 status=200" in line
    assert "response_id=gen-kr/claude-sonnet-4.5 outcome=ok error=-" in line
    assert "keepalive" not in line


@pytest.mark.unit
def test_sse_relay_reframes_split_events_and_marks_keepalives() -> None:
    call = or_client._LlmCall("m", "http://gw/v1/chat/completions", stream=True)
    relay = or_client._SseEventRelay(call)
    content = _sse_events("served/model", "hi")
    stream = b": comment\n\n" + OMNIROUTE_KEEPALIVE + content + b"data: [DONE]\n\n"

    items = []
    for start in range(0, len(stream), 5):
        items.extend(relay.feed(stream[start : start + 5]))
    items.extend(relay.flush())

    assert b"".join(items) == stream
    # Every item is a run of whole events.
    assert all(item.endswith(b"\n\n") for item in items)
    replies = [item for item in items if or_client._opens_reply(item)]
    assert replies == [content]
    assert call.served_model == "served/model"
    assert call.response_id == "gen-served/model"


@pytest.mark.unit
def test_sse_relay_stops_at_an_in_band_error() -> None:
    relay = or_client._SseEventRelay(None)
    items = relay.feed(OMNIROUTE_KEEPALIVE + OMNIROUTE_STREAM_ERROR + b"data: x\n\n")

    keepalive, error = items
    assert isinstance(keepalive, or_client.KeepaliveBytes)
    assert isinstance(error, or_client.OpenRouterError)
    assert error.status_code == 502
    assert error.failure == or_client.UpstreamFailure(502, "server_error")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("chunk", "status", "stated", "reason"),
    [
        ({"error": {"type": "stream_error"}}, 502, False, "server_error"),
        ({"error": "socket hang up"}, 502, False, "server_error"),
        (
            {"error": {"type": "rate_limit_error", "code": "model_cooldown"}},
            429,
            False,
            "rate_limited",
        ),
        # OpenRouter mid-stream error (numeric code), with finish_reason error.
        (
            {
                "error": {"code": 502, "message": "Provider returned error"},
                "choices": [{"delta": {"content": ""}, "finish_reason": "error"}],
            },
            502,
            True,
            "server_error",
        ),
        (
            {"error": {"code": 403, "message": "Your input was flagged"}},
            403,
            True,
            None,
        ),
        (IDENTITY_400[1], 400, False, "account"),
        (
            {"error": {"code": "context_length_exceeded", "message": "too long"}},
            400,
            False,
            None,
        ),
    ],
)
def test_in_band_errors_are_classified(chunk, status, stated, reason) -> None:
    in_band = or_client._in_band_error(chunk)

    assert in_band is not None
    assert (in_band.status, in_band.stated) == (status, stated)
    failure = or_client.classify_upstream_failure(in_band.status, in_band.body)
    assert (failure.reason if failure else None) == reason


@pytest.mark.unit
@pytest.mark.parametrize(
    "chunk",
    [
        json.loads(OMNIROUTE_KEEPALIVE[len(b"data: ") :]),
        {"choices": [{"delta": {"content": "hi"}}]},
        {"error": None, "choices": []},
    ],
)
def test_chunks_without_error_are_not_in_band_errors(chunk) -> None:
    assert or_client._in_band_error(chunk) is None


@pytest.mark.unit
def test_keepalive_chunk_is_not_a_served_model() -> None:
    keepalive = json.loads(OMNIROUTE_KEEPALIVE[len(b"data: ") :])
    call = or_client._LlmCall("mirza-chat", "http://gw", stream=True)

    call.observe_payload(keepalive)
    assert (call.served_model, call.response_id) == (None, None)
    call.observe_payload({"id": "gen-1", "model": "kr/claude-sonnet-4.5"})
    assert (call.served_model, call.response_id) == ("kr/claude-sonnet-4.5", "gen-1")
    # A keepalive that carries content or usage is not a keepalive.
    assert not or_client._is_keepalive_chunk({**keepalive, "usage": {"x": 1}})


@pytest.mark.unit
async def test_openai_compat_proxy_surfaces_in_band_error(routes) -> None:
    from apps.openai_compat import services

    async def collect(model: str) -> list[bytes]:
        return [
            out
            async for out, _usage, _meta in services._iter_openai_sse_bytes(
                _body(model),
                resp_id="chatcmpl-test",
                created=0,
                model=model,
                full_content=[],
            )
        ]

    events = _sse_events("kr/claude-sonnet-4.5", "سلام", " دنیا")
    router = Router({
        "mirza-chat": _slow_stream(OMNIROUTE_STREAM_ERROR),
        "cc/claude-sonnet-5-5": _slow_stream(events, size=5),
    })
    with (
        patch.object(or_client.Settings, "platform_credits_fallback_enabled", False),
        _serve(router),
    ):
        # Before: an empty "successful" completion; now the caller's error path
        # (_stream_chat_events) turns it into an SSE error chunk.
        with pytest.raises(or_client.OpenRouterError):
            await collect("mirza-chat")
        # Events split across network chunks reach the proxy whole.
        outs = await collect("cc/claude-sonnet-5-5")

    content = "".join(
        json.loads(out[len(b"data: ") :])["choices"][0]["delta"].get("content", "")
        for out in outs
    )
    assert content == "سلام دنیا"


@pytest.mark.unit
@pytest.mark.parametrize("path", ["deltas", "bytes"])
async def test_stream_transport_error_is_logged_without_synthetic_status(
    routes, path
) -> None:
    _, call_logger = routes
    router = Router({"mirza-chat": httpx.ConnectError("Connection refused")})
    with (
        patch.object(or_client.Settings, "platform_credits_fallback_enabled", False),
        _serve(router),
        pytest.raises((or_client.OpenRouterError, or_client.OpenRouterRequestError)),
    ):
        if path == "deltas":
            await _collect_deltas("mirza-chat")
        else:
            await _collect_bytes("mirza-chat")

    ((level, line),) = _call_lines(call_logger)
    assert level == or_client.logging.WARNING
    assert "status=- " in line
    assert "error=ConnectError: Connection refused" in line


@pytest.mark.unit
async def test_key_echoing_401_message_is_not_logged(routes) -> None:
    logger, call_logger = routes
    openai_401 = (
        401,
        {
            "error": {
                "message": "Incorrect API key provided: sk-proj-abc***wxyz.",
                "type": "invalid_request_error",
                "code": "invalid_api_key",
            }
        },
        {},
    )
    router = Router({
        "cc/claude-sonnet-5-5": AUTH_EXPIRED_401,
        "mirza-chat": openai_401,
        "opencode-go/deepseek-v4.1-flash": _ok("opencode-go/deepseek-v4.1-flash"),
    })
    with _serve(router):
        resp = await or_client.post_chat_completion_unchecked(
            _body("cc/claude-sonnet-5-5")
        )

    assert resp.status_code == 200
    lines = [line for _, line in _call_lines(call_logger)]
    # Router markers are kept; provider free text for 401/403 is not.
    assert lines[0].endswith(
        "error=authentication_error invalid_api_key "
        "(authentication expired; please reconnect)"
    )
    assert lines[1].endswith("error=invalid_request_error invalid_api_key")
    logged = "\n".join([*lines, *_warning_messages(logger)])
    assert "sk-proj" not in logged
    assert (
        "platform_credits.fallback_model_failed model=mirza-chat status=401 "
        "error=invalid_request_error invalid_api_key"
    ) in _warning_messages(logger)


@pytest.mark.unit
@pytest.mark.usefixtures("routes")
def test_non_string_model_gets_fallbacks_and_bounded_log() -> None:
    body = {"model": ["codex/gpt-6.1-sol"] * 3, "messages": []}
    fallbacks = or_client.platform_fallback_bodies(
        body, api_key=None, failure=or_client.UpstreamFailure(502, "server_error")
    )
    assert [b["model"] for b in fallbacks] == [
        "mirza-chat",
        "opencode-go/deepseek-v4.1-flash",
        "openrouter/free",
    ]


@pytest.mark.unit
def test_requested_model_is_logged_bounded_on_one_line(routes) -> None:
    _, call_logger = routes
    call = or_client._LlmCall("x\nfake=line " + "m" * 500, "http://gw")
    call.finish()

    ((_, line),) = _call_lines(call_logger)
    assert "\n" not in line
    requested = line.split("requested_model=", 1)[1].split(" served_model=")[0]
    assert len(requested) == or_client._LOG_TEXT_LIMIT
