# Unit tests for OpenRouter client helpers.

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from utils.integrations import openrouter as or_client


@pytest.mark.unit
class TestOpenRouterHelpers:
    def test_chat_completions_url(self) -> None:
        with patch.object(
            or_client.Settings, "openai_base_url", "https://omni.example/v1"
        ):
            assert (
                or_client.chat_completions_url()
                == "https://omni.example/v1/chat/completions"
            )

    def test_resolve_api_key_from_settings(self) -> None:
        with patch.object(or_client.Settings, "openai_api_key", "secret"):
            assert or_client.resolve_api_key() == "secret"

    def test_resolve_api_key_missing_raises(self) -> None:
        with (
            patch.object(or_client.Settings, "openai_api_key", None),
            pytest.raises(
                or_client.OpenRouterConfigurationError,
                match="OpenAI API key not configured",
            ),
        ):
            or_client.resolve_api_key()

    def test_build_headers(self) -> None:
        with patch.object(or_client.Settings, "openai_api_key", "secret"):
            headers = or_client.build_headers()
        assert headers == {
            "Authorization": "Bearer secret",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://getmirza.ir",
            "X-Title": "Mirza",
        }

    def test_extract_provider_meta(self) -> None:
        meta = or_client.extract_provider_meta(
            {"id": "1", "model": "m", "usage": {"total_tokens": 3}, "cost": 0.1},
            provider="openrouter",
        )
        assert meta["provider"] == "openrouter"
        assert meta["raw_cost"] == pytest.approx(0.1)

    def test_parse_sse_delta_line(self) -> None:
        payload = json.dumps({"choices": [{"delta": {"content": "hi"}}]})
        assert or_client.parse_sse_delta_line(f"data: {payload}") == "hi"
        assert or_client.parse_sse_delta_line("data: [DONE]") == "[DONE]"
        assert or_client.parse_sse_delta_line("") is None


@pytest.mark.unit
class TestOpenRouterHTTP:
    async def test_complete_chat_json_success(self) -> None:
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"id": "x"}
        mock_resp.raise_for_status = MagicMock()

        with patch(
            "utils.integrations.openrouter.httpx.AsyncClient",
        ) as client_cls:
            client = AsyncMock()
            client.__aenter__.return_value = client
            client.__aexit__.return_value = None
            client.post = AsyncMock(return_value=mock_resp)
            client_cls.return_value = client

            data = await or_client.complete_chat_json({"model": "m", "messages": []})

        assert data["id"] == "x"

    async def test_complete_chat_json_http_error(self) -> None:
        request = httpx.Request("POST", "https://example.com")
        response = httpx.Response(500, request=request, text="fail")
        error = httpx.HTTPStatusError("fail", request=request, response=response)

        with (
            patch(
                "utils.integrations.openrouter.httpx.AsyncClient",
            ) as client_cls,
            pytest.raises(or_client.OpenRouterRequestError),
        ):
            client = AsyncMock()
            client.__aenter__.return_value = client
            client.__aexit__.return_value = None
            client.post = AsyncMock(side_effect=error)
            client_cls.return_value = client

            await or_client.complete_chat_json({"model": "m", "messages": []})

    async def test_complete_chat_json_402_is_credits_exhausted(self) -> None:
        request = httpx.Request("POST", "https://example.com")
        response = httpx.Response(402, request=request, text="no credits")
        error = httpx.HTTPStatusError("no credits", request=request, response=response)

        with (
            patch(
                "utils.integrations.openrouter.httpx.AsyncClient",
            ) as client_cls,
            pytest.raises(or_client.OpenRouterCreditsExhaustedError),
        ):
            client = AsyncMock()
            client.__aenter__.return_value = client
            client.__aexit__.return_value = None
            client.post = AsyncMock(side_effect=error)
            client_cls.return_value = client

            await or_client.complete_chat_json({"model": "m", "messages": []})

    async def test_post_chat_completion_unchecked(self) -> None:
        mock_resp = MagicMock(status_code=200)
        with patch(
            "utils.integrations.openrouter.httpx.AsyncClient",
        ) as client_cls:
            client = AsyncMock()
            client.__aenter__.return_value = client
            client.__aexit__.return_value = None
            client.post = AsyncMock(return_value=mock_resp)
            client_cls.return_value = client

            resp = await or_client.post_chat_completion_unchecked({"model": "m"})

        assert resp.status_code == 200

    async def test_stream_chat_deltas_yields_content(self) -> None:
        async def fake_iter(*args, **kwargs):
            yield {"choices": [{"delta": {"content": "hello"}}]}

        with patch(
            "utils.integrations.openrouter._iter_chat_chunks",
            side_effect=fake_iter,
        ):
            chunks = [
                chunk async for chunk in or_client.stream_chat_deltas({"model": "m"})
            ]

        assert chunks == ["hello"]

    async def test_stream_chat_deltas_with_usage_yields_terminal_usage(self) -> None:
        async def fake_iter(*args, **kwargs):
            yield {"choices": [{"delta": {"content": "hello"}}]}
            yield {"choices": [{"delta": {}}], "usage": {"total_tokens": 12}}

        with patch(
            "utils.integrations.openrouter._iter_chat_chunks",
            side_effect=fake_iter,
        ):
            pairs = [
                pair
                async for pair in or_client.stream_chat_deltas_with_usage({
                    "model": "m"
                })
            ]

        assert pairs == [("hello", None), ("", {"total_tokens": 12, "model": "m"})]


def _status_error(status: int, text: str = "") -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://example.com")
    response = httpx.Response(status, request=request, text=text)
    return httpx.HTTPStatusError(text, request=request, response=response)


def _mock_client(client_cls: MagicMock, post: AsyncMock) -> AsyncMock:
    client = AsyncMock()
    client.__aenter__.return_value = client
    client.__aexit__.return_value = None
    client.post = post
    client_cls.return_value = client
    return client


@pytest.fixture
def platform_fallback():
    """Platform fallback on, free model and direct OpenRouter key configured."""
    with (
        patch.object(or_client.Settings, "platform_credits_fallback_enabled", True),
        patch.object(
            or_client.Settings, "free_chat_model", "opencode-go/deepseek-v4.1-flash"
        ),
        patch.object(
            or_client.Settings, "platform_credits_fallback_models", ["openrouter/free"]
        ),
        patch.object(or_client.Settings, "default_model", "omni/model"),
        patch.object(or_client.Settings, "openai_api_key", "gateway-key"),
        patch.object(or_client.Settings, "openai_base_url", "https://gw/v1"),
        patch.object(or_client.Settings, "openrouter_api_key", "or-key"),
        patch.object(or_client.Settings, "openrouter_base_url", "https://or/v1"),
        # The older platform chain, kept for images, caller keys and an
        # unreadable list; otherwise the automatic chat list serves
        # (tests/unit/test_chat_chain.py).
        patch.object(or_client, "auto_chat_chain", return_value=None),
    ):
        yield


@pytest.mark.unit
@pytest.mark.usefixtures("platform_fallback")
class TestPlatformCreditsFallback:
    """Upstream HTTP 402 (platform credits empty) is served by the free model."""

    async def test_identity_verification_400_recovers_with_default_model(self) -> None:
        ok = MagicMock()
        ok.json.return_value = {"model": "omni/model", "choices": [{"message": {"content": "summary"}}]}
        ok.raise_for_status = MagicMock()
        post = AsyncMock(side_effect=[_status_error(400, "Identity verification is required"), ok])

        with (
            patch("utils.integrations.openrouter.httpx.AsyncClient") as client_cls,
            patch.object(or_client, "logger"),
        ):
            _mock_client(client_cls, post)
            result = await or_client.complete_chat_json({
                "model": "claude/claude-sonnet-5-5",
                "messages": [{"role": "user", "content": "long transcript"}],
            })

        assert result["choices"][0]["message"]["content"] == "summary"
        assert post.await_count == 2
        assert post.await_args_list[1].kwargs["json"]["model"] == "omni/model"

    async def test_identity_verification_400_does_not_fallback_for_explicit_key(self) -> None:
        post = AsyncMock(side_effect=_status_error(400, "Identity verification is required"))
        with (
            patch("utils.integrations.openrouter.httpx.AsyncClient") as client_cls,
            patch.object(or_client, "logger"),
            pytest.raises(or_client.OpenRouterRetryableError),
        ):
            _mock_client(client_cls, post)
            await or_client.complete_chat_json(
                {"model": "claude/claude-sonnet-5-5", "messages": []},
                api_key="explicit-user-key",
            )
        assert post.await_count == 1

    async def test_unrelated_400_does_not_fall_back(self) -> None:
        post = AsyncMock(side_effect=_status_error(400, "Invalid request body"))
        with (
            patch("utils.integrations.openrouter.httpx.AsyncClient") as client_cls,
            patch.object(or_client, "logger"),
            pytest.raises(or_client.OpenRouterRequestError),
        ):
            _mock_client(client_cls, post)
            await or_client.complete_chat_json({"model": "paid/model"})
        assert post.await_count == 1

    async def test_complete_chat_json_402_recovers_with_free_model(self) -> None:
        ok = MagicMock()
        ok.json.return_value = {"model": "omni/model", "choices": []}
        ok.raise_for_status = MagicMock()
        post = AsyncMock(side_effect=[_status_error(402, "no credits"), ok])

        with (
            patch.object(or_client, "logger") as logger,
            patch("utils.integrations.openrouter.httpx.AsyncClient") as client_cls,
        ):
            _mock_client(client_cls, post)
            data = await or_client.complete_chat_json({
                "model": "paid/model",
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 0.2,
            })

        # The Omniroute default model is tried first, through the gateway.
        assert data["model"] == "omni/model"
        retry = post.await_args_list[1]
        assert retry.args[0] == "https://gw/v1/chat/completions"
        assert retry.kwargs["json"]["model"] == "omni/model"
        assert retry.kwargs["json"]["temperature"] == pytest.approx(0.2)
        assert retry.kwargs["headers"]["Authorization"] == "Bearer gateway-key"
        # CRITICAL alert without exc_info, so the Sentry 402 filter keeps it.
        logger.critical.assert_called_once()
        message, *args = logger.critical.call_args.args
        assert message.startswith("platform_credits.exhausted")
        assert args == [
            "paid/model",
            "omni/model,opencode-go/deepseek-v4.1-flash,openrouter/free",
        ]
        assert "exc_info" not in logger.critical.call_args.kwargs

    async def test_gateway_used_when_no_direct_openrouter_key(self) -> None:
        ok = MagicMock()
        ok.json.return_value = {"model": "google/free:free"}
        ok.raise_for_status = MagicMock()
        post = AsyncMock(side_effect=[_status_error(402), ok])

        with (
            patch.object(or_client.Settings, "openrouter_api_key", None),
            patch("utils.integrations.openrouter.httpx.AsyncClient") as client_cls,
        ):
            _mock_client(client_cls, post)
            await or_client.complete_chat_json({"model": "paid/model"})

        retry = post.await_args_list[1]
        assert retry.args[0] == "https://gw/v1/chat/completions"
        assert retry.kwargs["headers"]["Authorization"] == "Bearer gateway-key"

    @pytest.mark.parametrize(
        ("patches", "kwargs", "body"),
        [
            ({"platform_credits_fallback_enabled": False}, {}, {"model": "paid"}),
            ({}, {"api_key": "caller-key"}, {"model": "paid"}),
        ],
        ids=["disabled", "caller-key"],
    )
    async def test_402_without_fallback_raises(
        self, patches: dict, kwargs: dict, body: dict
    ) -> None:
        post = AsyncMock(side_effect=_status_error(402))
        with (
            patch.multiple(or_client.Settings, **patches)
            if patches
            else patch.object(or_client, "logger"),
            patch("utils.integrations.openrouter.httpx.AsyncClient") as client_cls,
            pytest.raises(or_client.OpenRouterCreditsExhaustedError),
        ):
            _mock_client(client_cls, post)
            await or_client.complete_chat_json(body, **kwargs)
        assert post.await_count == 1

    async def test_rate_limited_free_model_moves_to_next(self) -> None:
        ok = MagicMock()
        ok.json.return_value = {"model": "some/model:free"}
        ok.raise_for_status = MagicMock()
        post = AsyncMock(side_effect=[_status_error(402), _status_error(429), ok])

        with (
            patch.object(or_client, "logger") as logger,
            patch("utils.integrations.openrouter.httpx.AsyncClient") as client_cls,
        ):
            _mock_client(client_cls, post)
            data = await or_client.complete_chat_json({"model": "paid/model"})

        assert data["model"] == "some/model:free"
        tried = [c.kwargs["json"]["model"] for c in post.await_args_list]
        assert tried == ["paid/model", "omni/model", "opencode-go/deepseek-v4.1-flash"]
        logger.warning.assert_called_once()
        assert "fallback_model_failed" in logger.warning.call_args.args[0]

    async def test_request_on_a_free_model_skips_it(self) -> None:
        ok = MagicMock()
        ok.json.return_value = {"model": "x:free"}
        ok.raise_for_status = MagicMock()
        post = AsyncMock(side_effect=[_status_error(402), _status_error(429), ok])
        with patch("utils.integrations.openrouter.httpx.AsyncClient") as client_cls:
            _mock_client(client_cls, post)
            await or_client.complete_chat_json({"model": "opencode-go/deepseek-v4.1-flash"})
        tried = [c.kwargs["json"]["model"] for c in post.await_args_list]
        assert tried == ["opencode-go/deepseek-v4.1-flash", "omni/model", "openrouter/free"]

    async def test_all_free_models_fail_raises_credits_exhausted(self) -> None:
        post = AsyncMock(
            side_effect=[
                _status_error(402),
                _status_error(429),
                _status_error(429),
                _status_error(402),
            ]
        )
        with (
            patch.object(or_client, "logger") as logger,
            patch("utils.integrations.openrouter.httpx.AsyncClient") as client_cls,
            pytest.raises(or_client.OpenRouterCreditsExhaustedError),
        ):
            _mock_client(client_cls, post)
            await or_client.complete_chat_json({"model": "paid/model"})
        assert post.await_count == 4
        messages = [c.args[0] for c in logger.critical.call_args_list]
        assert messages[0].startswith("platform_credits.exhausted")
        assert messages[1].startswith("platform_credits.fallback_failed")

    async def test_429_falls_back_to_platform_default(self) -> None:
        success = MagicMock()
        success.json.return_value = {"model": "openai/gpt-5.6-luna"}
        success.raise_for_status = MagicMock()
        post = AsyncMock(side_effect=[_status_error(429), success])
        with (
            patch.object(or_client.Settings, "default_model", "openai/gpt-5.6-luna"),
            patch.object(or_client.Settings, "free_chat_model", "google/free:free"),
            patch.object(or_client.Settings, "platform_credits_fallback_models", []),
            patch("utils.integrations.openrouter.httpx.AsyncClient") as client_cls,
        ):
            _mock_client(client_cls, post)
            result = await or_client.complete_chat_json({"model": "claude/sonnet"})
        assert result["model"] == "openai/gpt-5.6-luna"
        assert post.await_count == 2

    async def test_429_does_not_fall_back_for_caller_api_key(self) -> None:
        post = AsyncMock(side_effect=_status_error(429))
        with (
            patch("utils.integrations.openrouter.httpx.AsyncClient") as client_cls,
            pytest.raises(or_client.OpenRouterRetryableError),
        ):
            _mock_client(client_cls, post)
            await or_client.complete_chat_json(
                {"model": "claude/sonnet"}, api_key="service-key"
            )
        assert post.await_count == 1

    async def test_other_4xx_does_not_fall_back_on_platform_creds(self) -> None:
        post = AsyncMock(side_effect=_status_error(418, "unprocessable"))
        with (
            patch("utils.integrations.openrouter.httpx.AsyncClient") as client_cls,
            pytest.raises(or_client.OpenRouterRequestError),
        ):
            _mock_client(client_cls, post)
            await or_client.complete_chat_json({"model": "paid/model"})
        assert post.await_count == 1

    async def test_connect_error_falls_back_on_platform_creds(self) -> None:
        ok = MagicMock()
        ok.json.return_value = {"model": "google/free:free", "choices": [{"message": {"content": "ok"}}]}
        ok.raise_for_status = MagicMock()
        post = AsyncMock(side_effect=[httpx.ConnectError("Connection refused"), ok])
        with (
            patch("utils.integrations.openrouter.httpx.AsyncClient") as client_cls,
            patch.object(or_client, "logger"),
        ):
            _mock_client(client_cls, post)
            res = await or_client.complete_chat_json({"model": "paid/model"})
        assert res["choices"][0]["message"]["content"] == "ok"
        assert post.await_count == 2

    async def test_stream_402_recovers_with_free_model(self) -> None:
        calls: list[tuple[str, str]] = []

        async def fake_iter(body, *, url, headers, http_timeout, call=None):
            calls.append((body["model"], url))
            if body["model"] == "paid/model":
                raise _status_error(402)
            if body["model"] == "omni/model":
                raise _status_error(429)
            yield {"choices": [{"delta": {"content": "hello"}}]}
            yield {"choices": [{"delta": {}}], "usage": {"total_tokens": 5}}

        with patch(
            "utils.integrations.openrouter._iter_chat_chunks", side_effect=fake_iter
        ):
            pairs = [
                pair
                async for pair in or_client.stream_chat_deltas_with_usage({
                    "model": "paid/model"
                })
            ]

        # Terminal usage names the serving model, so callers bill it at 0.
        assert pairs == [
            ("hello", None),
            ("", {"total_tokens": 5, "model": "opencode-go/deepseek-v4.1-flash"}),
        ]
        assert calls == [
            ("paid/model", "https://gw/v1/chat/completions"),
            ("omni/model", "https://gw/v1/chat/completions"),
            ("opencode-go/deepseek-v4.1-flash", "https://gw/v1/chat/completions"),
        ]

    async def test_stream_error_after_first_chunk_is_not_retried(self) -> None:
        async def fake_iter(body, *, url, headers, http_timeout, call=None):
            yield {"choices": [{"delta": {"content": "par"}}]}
            raise _status_error(402)

        received: list[str] = []
        with (
            patch(
                "utils.integrations.openrouter._iter_chat_chunks", side_effect=fake_iter
            ),
            pytest.raises(or_client.OpenRouterCreditsExhaustedError),
        ):
            async for delta, _ in or_client.stream_chat_deltas_with_usage({
                "model": "paid/model"
            }):
                received.append(delta)
        assert received == ["par"]

    async def test_proxy_unchecked_402_recovers_with_free_model(self) -> None:
        paid = MagicMock(status_code=402)
        limited = MagicMock(status_code=429, is_success=False, text="busy")
        free = MagicMock(status_code=200, is_success=True)
        post = AsyncMock(side_effect=[paid, limited, free])
        with patch("utils.integrations.openrouter.httpx.AsyncClient") as client_cls:
            _mock_client(client_cls, post)
            resp = await or_client.post_chat_completion_unchecked({"model": "paid"})
        assert resp is free
        assert (
            post.await_args_list[2].kwargs["json"]["model"]
            == "opencode-go/deepseek-v4.1-flash"
        )

    async def test_proxy_byte_stream_402_recovers_with_free_model(self) -> None:
        async def fake_bytes(body, *, url, headers, http_timeout, call=None):
            if body["model"] == "paid":
                raise or_client.OpenRouterError(402, "no credits")
                yield  # pragma: no cover - makes this an async generator
            yield b"data: ok\n\n"

        with patch(
            "utils.integrations.openrouter._iter_completion_bytes",
            side_effect=fake_bytes,
        ):
            chunks = [
                c
                async for c in or_client.stream_chat_completion_bytes({"model": "paid"})
            ]
        assert chunks == [b"data: ok\n\n"]

    async def test_promptic_call_recovers_from_402(self) -> None:
        from apps.language.promptic.services import call_openrouter

        ok = MagicMock()
        ok.json.return_value = {
            "model": "omni/model",
            "choices": [{"message": {"content": " summary "}}],
        }
        ok.raise_for_status = MagicMock()
        post = AsyncMock(side_effect=[_status_error(402), ok])
        with patch("utils.integrations.openrouter.httpx.AsyncClient") as client_cls:
            _mock_client(client_cls, post)
            content, meta = await call_openrouter(
                "system", "user", model="paid/model", return_meta=True
            )
        assert content == "summary"
        assert meta["model"] == "omni/model"


@pytest.mark.unit
def test_free_model_replies_are_not_billed() -> None:
    from utils.billing import finance

    usage = {"total_tokens": 10_000}
    assert finance.estimate_text_cost(model="free/model:free", usage=usage) == 0
    assert finance.estimate_text_cost(model="openrouter/free", usage=usage) == 0
    assert finance.estimate_text_cost(model="paid/model", usage=usage) > 0
