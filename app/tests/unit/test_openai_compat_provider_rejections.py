# Provider catalog auth failures and image-model rejections are logged and
# explained (MIRZA-BOT-C: blog image 400s; the direct OpenAI key returns 401
# since 2026-10-22 while its stale catalog rows were still advertised).

from __future__ import annotations

import time
from collections.abc import Callable
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi_mongo_base.core.exceptions import BaseHTTPException

from apps.openai_compat import catalog, images

_REAL_CLIENT = httpx.AsyncClient


def _serve(handler: Callable[[httpx.Request], httpx.Response]):
    transport = httpx.MockTransport(handler)

    def factory(*args: object, **kwargs: object) -> httpx.AsyncClient:
        return _REAL_CLIENT(*args, transport=transport, **kwargs)

    return patch.object(catalog.httpx, "AsyncClient", side_effect=factory)


@pytest.fixture
def clean_catalog(monkeypatch):
    monkeypatch.setattr(catalog, "_RAW_CACHE", {})
    monkeypatch.setattr(catalog, "_AUTH_FAILURES", {})
    with patch.object(catalog, "_LOGGER") as logger:
        yield logger


def _logged(mock_method: MagicMock) -> list[str]:
    return [call.args[1] % call.args[2:] for call in mock_method.call_args_list]


@pytest.mark.unit
async def test_rejected_credentials_hide_stale_rows_and_warn_once(clean_catalog):
    logger = clean_catalog
    catalog._RAW_CACHE["openai"] = (0.0, [{"id": "gpt-image-2"}])
    requests: list[httpx.Request] = []

    def unauthorized(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(401, json={"error": {"code": "invalid_api_key"}})

    with _serve(unauthorized):
        first = await catalog._get_rows(
            "openai", "https://api.openai.com/v1/models", headers={}
        )
        again = await catalog._get_rows(
            "openai", "https://api.openai.com/v1/models", headers={}
        )
        other_key = await catalog._get_rows(
            "openai:other", "https://api.openai.com/v1/other", headers={}
        )

    # Models that cannot be served are no longer advertised.
    assert first == again == other_key == []
    # The empty result is cached briefly, so the provider is not hammered.
    assert len(requests) == 2
    assert catalog.provider_auth_failure("openai") == 401
    assert catalog.provider_auth_failure("OpenAI") == 401
    levels = [call.args[0] for call in logger.log.call_args_list]
    assert levels == [catalog.logging.WARNING, catalog.logging.DEBUG]
    assert _logged(logger.log)[0] == (
        "model_catalog.credentials_rejected provider=openai key=openai status=401 "
        "dropped_stale_rows=true action=models_hidden_until_credentials_work"
    )


@pytest.mark.unit
async def test_rejected_credentials_are_retried_and_cleared(clean_catalog):
    logger = clean_catalog
    catalog._AUTH_FAILURES["openai"] = (403, time.monotonic() + 600)

    def ok(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"id": "gpt-image-2"}]})

    with _serve(ok):
        rows = await catalog._get_rows(
            "openai", "https://api.openai.com/v1/models", headers={}
        )

    assert rows == [{"id": "gpt-image-2"}]
    assert catalog.provider_auth_failure("openai") is None
    logger.info.assert_called_once()


@pytest.mark.unit
async def test_one_model_refusing_our_key_does_not_mark_the_provider(clean_catalog):
    logger = clean_catalog
    model_key = "openrouter:image-endpoints:openai/gpt-5-image-mini"
    catalog._RAW_CACHE[model_key] = (0.0, [{"provider_name": "OpenAI"}])

    def forbidden(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"error": {"message": "not allowed"}})

    with _serve(forbidden):
        rows = await catalog._get_rows(
            model_key, "https://openrouter.test/api/v1/x", headers={}
        )

    # That model is hidden, but the provider and its other models are not.
    assert rows == []
    assert catalog.provider_auth_failure("openrouter") is None
    logger.log.assert_not_called()
    logged = [call.args[0] % call.args[1:] for call in logger.info.call_args_list]
    assert logged == [
        (
            f"model_catalog.model_rejected provider=openrouter key={model_key} "
            "status=403 action=model_hidden"
        )
    ]


@pytest.mark.unit
async def test_one_model_working_does_not_clear_a_provider_rejection(clean_catalog):
    catalog._AUTH_FAILURES["openrouter"] = (401, time.monotonic() + 600)

    def ok(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"endpoints": [{"provider_name": "OpenAI"}]})

    with _serve(ok):
        rows = await catalog._get_rows(
            "openrouter:image-endpoints:openai/gpt-5-image-mini",
            "https://openrouter.test/api/v1/x",
            headers={},
            row_key="endpoints",
        )

    assert rows == [{"provider_name": "OpenAI"}]
    assert catalog.provider_auth_failure("openrouter") == 401


@pytest.mark.unit
def test_expired_auth_failure_is_forgotten(clean_catalog):
    catalog._AUTH_FAILURES["openai"] = (401, time.monotonic() - 1)
    assert catalog.provider_auth_failure("openai") is None


def _image_catalog(*rows: dict) -> AsyncMock:
    return AsyncMock(return_value={"data": list(rows)})


@pytest.mark.unit
async def test_unknown_image_model_is_logged_and_explained() -> None:
    available = _image_catalog(
        {"id": "openrouter/openai/gpt-5-image-mini", "capabilities": ["image"]},
        {"id": "openai/gpt-image-2", "capabilities": ["image"]},
    )
    with (
        patch.object(images.finance, "estimate_image_cost", return_value=1.0),
        patch.object(images.finance, "check_quota_or_error", AsyncMock()),
        patch.object(images.catalog_api, "list_models", available),
        patch.object(images.catalog_api, "provider_auth_failure", return_value=None),
        patch.object(images, "logger") as logger,
        pytest.raises(BaseHTTPException) as exc,
    ):
        await images.create_generation(
            {
                "prompt": "blog cover",
                "model": "openai/gpt-5-image-mini",
                "response_format": "url",
            },
            user_id="blog-automation",
        )

    assert exc.value.status_code == 400
    assert exc.value.detail == (
        "Unknown or unavailable image model: openai/gpt-5-image-mini; "
        "did you mean openrouter/openai/gpt-5-image-mini?"
    )
    assert exc.value.data["error"]["param"] == "model"
    message = logger.warning.call_args.args[0] % logger.warning.call_args.args[1:]
    assert message == (
        "image_model.rejected model=openai/gpt-5-image-mini capability=image "
        "provider_auth_status=- suggestion=openrouter/openai/gpt-5-image-mini "
        "user_id=blog-automation"
    )


@pytest.mark.unit
async def test_image_model_of_rejected_provider_names_the_provider() -> None:
    with (
        patch.object(images.finance, "estimate_image_cost", return_value=1.0),
        patch.object(images.finance, "check_quota_or_error", AsyncMock()),
        patch.object(images.catalog_api, "list_models", _image_catalog()),
        patch.object(images.catalog_api, "provider_auth_failure", return_value=401),
        patch.object(images, "logger") as logger,
        pytest.raises(BaseHTTPException) as exc,
    ):
        await images.create_generation(
            {"prompt": "cat", "model": "openai/gpt-image-2"}, user_id="u1"
        )

    assert exc.value.status_code == 400
    assert "provider openai is temporarily unavailable" in exc.value.detail
    assert "provider_auth_status=401" in (
        logger.warning.call_args.args[0] % logger.warning.call_args.args[1:]
    )


@pytest.mark.unit
async def test_unknown_streaming_image_model_is_explained() -> None:
    with (
        patch.object(images.finance, "estimate_image_cost", return_value=1.0),
        patch.object(images.finance, "check_quota_or_error", AsyncMock()),
        patch.object(images.catalog_api, "list_models", _image_catalog()),
        patch.object(images.catalog_api, "provider_auth_failure", return_value=None),
        patch.object(images, "logger"),
        pytest.raises(BaseHTTPException) as exc,
    ):
        await images.create_generation(
            {"prompt": "cat", "model": "openrouter/unknown/model", "stream": True},
            user_id="u1",
        )

    assert exc.value.status_code == 400
    assert exc.value.detail.startswith(
        "Unknown or unavailable image model: openrouter/unknown/model"
    )


@pytest.mark.unit
def test_provider_rejection_logs_model_status_and_type() -> None:
    body = (
        '{"error": {"message": "Invalid size 1536x1024 for this model",'
        ' "type": "invalid_request_error", "code": "invalid_size"}}'
    )
    with patch.object(images, "logger") as logger:
        error = images._upstream_error(400, body, model="openrouter/openai/x")

    assert error.status_code == 400
    message = logger.warning.call_args.args[0] % logger.warning.call_args.args[1:]
    assert message == (
        "image_provider.rejected model=openrouter/openai/x status=400 "
        "type=invalid_request_error code=invalid_size "
        "message=Invalid size 1536x1024 for this model"
    )


@pytest.mark.unit
def test_provider_auth_rejection_is_an_error_without_provider_message() -> None:
    body = (
        '{"error": {"message": "Incorrect API key provided: sk-proj-****abcd",'
        ' "type": "invalid_request_error", "code": "invalid_api_key"}}'
    )
    with patch.object(images, "logger") as logger:
        error = images._upstream_error(401, body, model="openai/gpt-image-2")

    assert error.status_code == 502
    message = logger.error.call_args.args[0] % logger.error.call_args.args[1:]
    assert "model=openai/gpt-image-2 status=401" in message
    assert "code=invalid_api_key" in message
    assert "sk-proj" not in message
    logger.warning.assert_not_called()
