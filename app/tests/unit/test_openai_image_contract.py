from __future__ import annotations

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
                    "data": [
                        {"id": "openai/gpt-image-2", "capabilities": ["image"]}
                    ]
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
        patch.object(images, "_generate_provider_image", AsyncMock(side_effect=exception)),
        pytest.raises(Exception) as exc,
    ):
        await images.create_generation(
            {"prompt": "a small test image", "model": model}, user_id="u1"
        )

    assert exc.value.status_code == 502
