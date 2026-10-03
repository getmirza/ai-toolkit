from __future__ import annotations

import base64
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from apps.openai_compat import images


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generation_uses_unified_image_api() -> None:
    response = MagicMock(status_code=200)
    response.json.return_value = {"data": [{"b64_json": "image"}]}
    client = AsyncMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=None)
    client.post = AsyncMock(return_value=response)

    with (
        patch.object(images.finance, "estimate_image_cost", return_value=1.0),
        patch.object(images.finance, "check_quota_or_error", AsyncMock()),
        patch.object(images.finance, "meter_cost", AsyncMock()),
        patch.object(images.Settings, "openai_direct_api_key", "key"),
        patch.object(
            images.catalog_api,
            "list_models",
            AsyncMock(
                return_value={
                    "data": [{"id": "openai/gpt-image-2", "capabilities": ["image"]}]
                }
            ),
        ),
        patch.object(images.httpx, "AsyncClient", return_value=client),
    ):
        result = await images.create_generation({"prompt": "cat", "n": 2}, user_id="u1")

    assert result.body
    client.post.assert_awaited_once_with(
        "https://api.openai.com/v1/images/generations",
        json={
            "model": "gpt-image-2",
            "prompt": "cat",
            "n": 2,
            "size": "1024x1024",
            "quality": "low",
        },
        headers={"Authorization": "Bearer key"},
    )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_edit_rejects_model_without_edit_capability() -> None:
    with (
        patch.object(images.finance, "check_quota_or_error", AsyncMock()),
        patch.object(
            images.catalog_api,
            "list_models",
            AsyncMock(
                return_value={
                    "data": [
                        {"id": "openrouter/example/image", "capabilities": ["image"]}
                    ]
                }
            ),
        ),
        pytest.raises(Exception) as exc,
    ):
        await images.create_edit(
            {"prompt": "change background", "model": "openrouter/example/image"},
            user_id="u1",
            image_bytes=b"image",
        )

    assert exc.value.status_code == 400


@pytest.mark.unit
@pytest.mark.asyncio
async def test_openrouter_edit_uses_unified_image_api_reference_input() -> None:
    response = MagicMock(status_code=200)
    response.json.return_value = {
        "created": 10,
        "data": [{"b64_json": "AQID", "media_type": "image/png"}],
        "usage": {"cost": 0.03},
    }
    client = AsyncMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=None)
    client.post = AsyncMock(return_value=response)
    image = b"source-image"

    with (
        patch.object(images.finance, "estimate_image_cost", return_value=1.0),
        patch.object(images.finance, "check_quota_or_error", AsyncMock()),
        patch.object(images.finance, "meter_cost", AsyncMock()) as meter_cost,
        patch.object(images.Settings, "openrouter_api_key", "key"),
        patch.object(
            images.catalog_api,
            "list_models",
            AsyncMock(
                return_value={
                    "data": [
                        {
                            "id": "openrouter/google/gemini-image",
                            "capabilities": ["image", "image_edit"],
                        }
                    ]
                }
            ),
        ),
        patch.object(images.httpx, "AsyncClient", return_value=client),
    ):
        result = await images.create_edit(
            {
                "prompt": "make the sky blue",
                "model": "openrouter/google/gemini-image",
            },
            user_id="u1",
            image_bytes=image,
        )

    request = client.post.await_args
    assert request.args[0] == "https://openrouter.ai/api/v1/images"
    assert request.kwargs["json"]["model"] == "google/gemini-image"
    reference = request.kwargs["json"]["input_references"][0]["image_url"]["url"]
    assert reference == f"data:image/png;base64,{base64.b64encode(image).decode()}"
    result_body = json.loads(result.body)
    assert result_body["data"][0]["url"].startswith("data:image/png;base64,")
    assert meter_cost.await_args.kwargs["meta_data"]["upstream_cost"] == pytest.approx(
        0.03
    )


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "exception"),
    [
        ("replicate", images.replicate_api.ReplicateError("prediction failed")),
        ("fal", images.fal_api.FalError("request failed")),
    ],
)
async def test_generation_returns_openai_error_for_image_provider_failure(
    provider: str, exception: Exception
) -> None:
    model = f"{provider}/owner/model"
    with (
        patch.object(images.finance, "check_quota_or_error", AsyncMock()),
        patch.object(
            images.catalog_api,
            "list_models",
            AsyncMock(
                return_value={"data": [{"id": model, "capabilities": ["image"]}]}
            ),
        ),
        patch.object(
            images, "_generate_provider_image", AsyncMock(side_effect=exception)
        ),
        pytest.raises(Exception) as exc,
    ):
        await images.create_generation(
            {"prompt": "a small test image", "model": model}, user_id="u1"
        )

    assert exc.value.status_code == 502


def _image_client(payload: dict) -> AsyncMock:
    response = MagicMock(status_code=200)
    response.json.return_value = payload
    client = AsyncMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=None)
    client.post = AsyncMock(return_value=response)
    return client


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("response_format", ["url", "b64_json"])
async def test_gpt_image_generation_omits_unsupported_response_format(
    response_format: str,
) -> None:
    # GPT image models reject response_format upstream and always return b64_json;
    # the OpenAI-compatible response_format is applied locally instead.
    client = _image_client({"data": [{"b64_json": "AQID"}]})
    with (
        patch.object(images.finance, "estimate_image_cost", return_value=1.0),
        patch.object(images.finance, "check_quota_or_error", AsyncMock()),
        patch.object(images.finance, "meter_cost", AsyncMock()),
        patch.object(images.Settings, "openai_direct_api_key", "key"),
        patch.object(
            images.catalog_api,
            "list_models",
            AsyncMock(
                return_value={
                    "data": [
                        {"id": "openai/gpt-image-1-mini", "capabilities": ["image"]}
                    ]
                }
            ),
        ),
        patch.object(images.httpx, "AsyncClient", return_value=client),
    ):
        result = await images.create_generation(
            {
                "prompt": "cat",
                "model": "openai/gpt-image-1-mini",
                "response_format": response_format,
            },
            user_id="u1",
        )

    assert "response_format" not in client.post.await_args.kwargs["json"]
    item = json.loads(result.body)["data"][0]
    if response_format == "url":
        assert item["url"] == "data:image/png;base64,AQID"
    else:
        assert item["b64_json"] == "AQID"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_gpt_image_edit_omits_unsupported_response_format() -> None:
    client = _image_client({"data": [{"b64_json": "AQID"}]})
    with (
        patch.object(images.finance, "estimate_image_cost", return_value=1.0),
        patch.object(images.finance, "check_quota_or_error", AsyncMock()),
        patch.object(images.finance, "meter_cost", AsyncMock()),
        patch.object(images.Settings, "openai_direct_api_key", "key"),
        patch.object(
            images.catalog_api,
            "list_models",
            AsyncMock(
                return_value={
                    "data": [
                        {
                            "id": "openai/gpt-image-1-mini",
                            "capabilities": ["image", "image_edit"],
                        }
                    ]
                }
            ),
        ),
        patch.object(images.httpx, "AsyncClient", return_value=client),
    ):
        result = await images.create_edit(
            {
                "prompt": "make it blue",
                "model": "openai/gpt-image-1-mini",
                "response_format": "b64_json",
            },
            user_id="u1",
            image_bytes=b"png",
        )

    assert "response_format" not in client.post.await_args.kwargs["data"]
    assert json.loads(result.body)["data"][0]["b64_json"] == "AQID"


def _gpt_image_catalog(capabilities: list[str]) -> AsyncMock:
    return AsyncMock(
        return_value={
            "data": [{"id": "openai/gpt-image-1-mini", "capabilities": capabilities}]
        }
    )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_gpt_image_generation_defaults_to_b64_json_like_openai() -> None:
    # OpenAI SDK clients omit response_format for GPT image models and read b64_json.
    client = _image_client({"data": [{"b64_json": "AQID"}]})
    with (
        patch.object(images.finance, "estimate_image_cost", return_value=1.0),
        patch.object(images.finance, "check_quota_or_error", AsyncMock()),
        patch.object(images.finance, "meter_cost", AsyncMock()),
        patch.object(images.Settings, "openai_direct_api_key", "key"),
        patch.object(images.catalog_api, "list_models", _gpt_image_catalog(["image"])),
        patch.object(images.httpx, "AsyncClient", return_value=client),
    ):
        result = await images.create_generation(
            {"prompt": "cat", "model": "openai/gpt-image-1-mini"}, user_id="u1"
        )

    assert json.loads(result.body)["data"][0] == {"b64_json": "AQID"}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_gpt_image_edit_defaults_to_b64_json_and_low_quality() -> None:
    client = _image_client({"data": [{"b64_json": "AQID"}]})
    with (
        patch.object(images.finance, "estimate_image_cost", return_value=1.0),
        patch.object(images.finance, "check_quota_or_error", AsyncMock()),
        patch.object(images.finance, "meter_cost", AsyncMock()),
        patch.object(images.Settings, "openai_direct_api_key", "key"),
        patch.object(
            images.catalog_api,
            "list_models",
            _gpt_image_catalog(["image", "image_edit"]),
        ),
        patch.object(images.httpx, "AsyncClient", return_value=client),
    ):
        result = await images.create_edit(
            {"prompt": "make it blue", "model": "openai/gpt-image-1-mini"},
            user_id="u1",
            image_bytes=b"png",
        )

    # Low quality matches generation and keeps edits inside the CDN timeout.
    assert client.post.await_args.kwargs["data"]["quality"] == "low"
    assert json.loads(result.body)["data"][0] == {"b64_json": "AQID"}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_edit_rejects_empty_image_before_quota_or_upstream() -> None:
    check_quota = AsyncMock()
    with (
        patch.object(images.finance, "check_quota_or_error", check_quota),
        pytest.raises(Exception) as exc,
    ):
        await images.create_edit(
            {"prompt": "make it blue", "model": "openai/gpt-image-1-mini"},
            user_id="u1",
            image_bytes=b"",
        )

    assert exc.value.status_code == 400
    assert exc.value.data["error"]["param"] == "image"
    check_quota.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(("requested", "sent"), [(None, "low"), ("medium", "medium")])
async def test_openrouter_edit_sends_quality(requested, sent) -> None:
    # Without quality, OpenRouter GPT image edits default to high and exceed the
    # CDN timeout (seen live as a 504 after the upstream call was charged).
    client = _image_client({"data": [{"b64_json": "AQID"}]})
    body = {"prompt": "make it blue", "model": "openrouter/openai/gpt-image-1-mini"}
    if requested:
        body["quality"] = requested
    with (
        patch.object(images.finance, "estimate_image_cost", return_value=1.0),
        patch.object(images.finance, "check_quota_or_error", AsyncMock()),
        patch.object(images.finance, "meter_cost", AsyncMock()),
        patch.object(images.Settings, "openrouter_api_key", "key"),
        patch.object(
            images.catalog_api,
            "list_models",
            AsyncMock(
                return_value={
                    "data": [
                        {
                            "id": "openrouter/openai/gpt-image-1-mini",
                            "capabilities": ["image", "image_edit"],
                        }
                    ]
                }
            ),
        ),
        patch.object(images.httpx, "AsyncClient", return_value=client),
    ):
        await images.create_edit(body, user_id="u1", image_bytes=b"png")

    assert client.post.await_args.kwargs["json"]["quality"] == sent


async def _generate_with_payload(payload: dict, body: dict) -> AsyncMock:
    meter_cost = AsyncMock()
    model = "openai/gpt-image-2"
    with (
        patch.object(images.finance, "check_quota_or_error", AsyncMock()),
        patch.object(images.finance, "meter_cost", meter_cost),
        patch.object(images.Settings, "openai_direct_api_key", "key"),
        patch.object(
            images.catalog_api,
            "list_models",
            AsyncMock(
                return_value={"data": [{"id": model, "capabilities": ["image"]}]}
            ),
        ),
        patch.object(images.httpx, "AsyncClient", return_value=_image_client(payload)),
    ):
        await images.create_generation({"prompt": "cat", **body}, user_id="u1")
    return meter_cost


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generation_bills_images_returned_not_requested() -> None:
    meter_cost = await _generate_with_payload({"data": [{"b64_json": "a"}]}, {"n": 3})

    meter_cost.assert_awaited_once()
    assert meter_cost.await_args.kwargs["meta_data"]["n"] == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generation_with_no_images_is_502_and_not_billed() -> None:
    with pytest.raises(Exception) as exc:
        await _generate_with_payload({"data": []}, {})

    assert exc.value.status_code == 502


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generation_url_only_provider_with_b64_json_is_not_billed() -> None:
    meter = AsyncMock()
    with (
        patch.object(images.finance, "check_quota_or_error", AsyncMock()),
        patch.object(images.finance, "meter_cost", meter),
        patch.object(
            images.catalog_api,
            "list_models",
            AsyncMock(
                return_value={"data": [{"id": "fal/x/y", "capabilities": ["image"]}]}
            ),
        ),
        patch.object(
            images,
            "_generate_provider_image",
            AsyncMock(return_value={"data": [{"url": "https://x/y.png"}]}),
        ),
        pytest.raises(Exception) as exc,
    ):
        await images.create_generation(
            {"prompt": "cat", "model": "fal/x/y", "response_format": "b64_json"},
            user_id="u1",
        )

    assert exc.value.status_code == 502
    meter.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("n", ["x", 0, 50, True])
async def test_generation_rejects_invalid_n_before_quota(n) -> None:
    quota = AsyncMock()
    with (
        patch.object(images.finance, "check_quota_or_error", quota),
        pytest.raises(Exception) as exc,
    ):
        await images.create_generation({"prompt": "cat", "n": n}, user_id="u1")

    assert exc.value.status_code == 400
    quota.assert_not_awaited()
