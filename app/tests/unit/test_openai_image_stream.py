"""Image catalog pricing gates and OpenRouter image streaming (SSE and WebSocket)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from fastapi_mongo_base.core.exceptions import BaseHTTPException

from apps.openai_compat import catalog, images
from apps.openai_compat import routes as openai_routes
from apps.openai_compat import websocket as ws_api

_PRICED_STREAMING = {
    "provider_slug": "openai",
    "supports_streaming": True,
    "pricing": [{"billable": "output_image", "unit": "image", "cost_usd": 0.01}],
}
_PRICED_PLAIN = {
    "provider_slug": "recraft",
    "supports_streaming": False,
    "pricing": [{"billable": "output_image", "unit": "image", "cost_usd": 0.04}],
}


def _image_row(model_id: str) -> dict[str, object]:
    return {
        "id": model_id,
        "name": model_id,
        "architecture": {"input_modalities": ["text"], "output_modalities": ["image"]},
        "supported_parameters": {"quality": {"type": "enum"}},
    }


async def _openrouter_catalog(monkeypatch, endpoints_by_model):
    monkeypatch.setattr(catalog.Settings, "openrouter_api_key", "key")

    async def get_rows(key, url, **kwargs):
        if key == "openrouter:image":
            return [_image_row(model_id) for model_id in endpoints_by_model]
        if key.startswith("openrouter:image-endpoints:"):
            return endpoints_by_model[key.removeprefix("openrouter:image-endpoints:")]
        return []

    monkeypatch.setattr(catalog, "_get_rows", get_rows)
    rows = await catalog._openrouter_models()
    return {row["id"]: row for row in rows}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_catalog_hides_image_models_without_a_priced_endpoint(monkeypatch):
    rows = await _openrouter_catalog(
        monkeypatch,
        {
            "meta/muse-image": [],
            "krea/krea-2-large": [
                {"provider_slug": "krea", "supports_streaming": False, "pricing": []}
            ],
            "recraft/recraft-v4": [_PRICED_PLAIN],
        },
    )

    assert set(rows) == {"openrouter/recraft/recraft-v4"}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_catalog_advertises_image_streaming_only_for_streaming_endpoints(
    monkeypatch,
):
    rows = await _openrouter_catalog(
        monkeypatch,
        {"openai/gpt-image-1-mini": [_PRICED_STREAMING], "recraft/v4": [_PRICED_PLAIN]},
    )

    streaming = rows["openrouter/openai/gpt-image-1-mini"]
    assert streaming["supports_streaming"] is True
    assert streaming["stream_protocols"] == ["sse"]
    assert streaming["stream_endpoints"] == ["/openai/v1/images/generations"]
    assert {"stream", "partial_images"} <= set(streaming["request_fields"])
    assert streaming["websocket_modes"] == ["request_response", "stream"]
    plain = rows["openrouter/recraft/v4"]
    assert plain["supports_streaming"] is False
    assert "stream" not in plain["request_fields"]
    assert "stream_protocols" not in plain


class _StreamResponse:
    def __init__(self, status_code: int, lines: list[str], body: bytes = b"") -> None:
        self.status_code = status_code
        self._lines = lines
        self._body = body
        self.closed = False

    async def aiter_lines(self):
        for line in self._lines:
            yield line

    async def aread(self) -> bytes:
        return self._body

    async def aclose(self) -> None:
        self.closed = True


def _stream_client(response: _StreamResponse) -> MagicMock:
    client = MagicMock()
    client.build_request = MagicMock(
        side_effect=lambda method, url, **kwargs: SimpleNamespace(
            method=method, url=url, **kwargs
        )
    )
    client.send = AsyncMock(return_value=response)
    client.aclose = AsyncMock()
    return client


def _sent_request(client: MagicMock) -> SimpleNamespace:
    request = client.send.await_args.args[0]
    assert client.send.await_args.kwargs == {"stream": True}
    return request


_PARTIAL = {"type": "image_generation.partial_image", "partial_image_index": 0}
_COMPLETED = {
    "type": "image_generation.completed",
    "b64_json": "AQID",
    "usage": {"cost": 0.003},
}
_SSE_LINES = [
    ": ",
    f"data: {json.dumps({**_PARTIAL, 'b64_json': 'AA'})}",
    "",
    f"data: {json.dumps(_COMPLETED)}",
    "",
    "data: [DONE]",
]


def _catalog(model_id: str, *, streaming: bool, edit: bool = False) -> AsyncMock:
    capabilities = ["image", "image_edit"] if edit else ["image"]
    return AsyncMock(
        return_value={
            "data": [
                {
                    "id": model_id,
                    "capabilities": capabilities,
                    "supports_streaming": streaming,
                    "supported_parameters": {"quality": {"type": "enum"}},
                }
            ]
        }
    )


async def _body_text(response: StreamingResponse) -> str:
    chunks = [chunk async for chunk in response.body_iterator]
    return "".join(c if isinstance(c, str) else c.decode() for c in chunks)


def _events(text: str) -> list[dict]:
    return [
        json.loads(line.removeprefix("data: "))
        for line in text.splitlines()
        if line.startswith("data: {")
    ]


_MODEL = "openrouter/openai/gpt-image-1-mini"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generation_stream_proxies_openrouter_sse_and_meters_once():
    client = _stream_client(_StreamResponse(200, _SSE_LINES))
    with (
        patch.object(images.finance, "estimate_image_cost", return_value=1.0),
        patch.object(images.finance, "check_quota_or_error", AsyncMock()),
        patch.object(images.finance, "meter_cost", AsyncMock()) as meter_cost,
        patch.object(images.Settings, "openrouter_api_key", "key"),
        patch.object(
            images.catalog_api, "list_models", _catalog(_MODEL, streaming=True)
        ),
        patch.object(images.httpx, "AsyncClient", return_value=client),
    ):
        response = await images.create_generation(
            {"prompt": "cat", "model": _MODEL, "stream": True, "partial_images": 1},
            user_id="u1",
        )
        assert isinstance(response, StreamingResponse)
        assert response.media_type == "text/event-stream"
        text = await _body_text(response)

    request = _sent_request(client)
    sent = request.json
    assert (request.method, request.url) == (
        "POST",
        "https://openrouter.ai/api/v1/images",
    )
    assert sent["stream"] is True
    assert sent["partial_images"] == 1
    assert sent["model"] == "openai/gpt-image-1-mini"
    assert "event: image_generation.partial_image" in text
    assert "event: image_generation.completed" in text
    assert text.rstrip().endswith("data: [DONE]")
    assert [event["type"] for event in _events(text)] == [
        "image_generation.partial_image",
        "image_generation.completed",
    ]
    meter_cost.assert_awaited_once()
    meta = meter_cost.await_args.kwargs["meta_data"]
    assert meta["upstream_cost"] == pytest.approx(0.003)
    assert meta["stream"] is True
    # The upstream connection is closed once the stream is fully relayed.
    assert client.send.await_args.args[0] is not None
    client.aclose.assert_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generation_stream_rejects_model_without_streaming():
    with (
        patch.object(images.finance, "estimate_image_cost", return_value=1.0),
        patch.object(images.finance, "check_quota_or_error", AsyncMock()),
        patch.object(images.Settings, "openrouter_api_key", "key"),
        patch.object(
            images.catalog_api,
            "list_models",
            _catalog("openrouter/recraft/v4", streaming=False),
        ),
        patch.object(images.httpx, "AsyncClient") as client_cls,
        pytest.raises(BaseHTTPException) as exc,
    ):
        await images.create_generation(
            {"prompt": "cat", "model": "openrouter/recraft/v4", "stream": True},
            user_id="u1",
        )

    assert exc.value.status_code == 400
    assert exc.value.data["error"]["param"] == "stream"
    client_cls.assert_not_called()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generation_stream_rejects_url_response_format():
    with pytest.raises(BaseHTTPException) as exc:
        await images.create_generation(
            {
                "prompt": "cat",
                "model": _MODEL,
                "stream": True,
                "response_format": "url",
            },
            user_id="u1",
        )

    assert exc.value.status_code == 400
    assert exc.value.data["error"]["param"] == "response_format"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generation_stream_upstream_error_is_http_error_and_not_metered():
    client = _stream_client(
        _StreamResponse(402, [], body=b'{"error":{"message":"credits"}}')
    )
    with (
        patch.object(images.finance, "estimate_image_cost", return_value=1.0),
        patch.object(images.finance, "check_quota_or_error", AsyncMock()),
        patch.object(images.finance, "meter_cost", AsyncMock()) as meter_cost,
        patch.object(images.Settings, "openrouter_api_key", "key"),
        patch.object(
            images.catalog_api, "list_models", _catalog(_MODEL, streaming=True)
        ),
        patch.object(images.httpx, "AsyncClient", return_value=client),
        pytest.raises(BaseHTTPException) as exc,
    ):
        await images.create_generation(
            {"prompt": "cat", "model": _MODEL, "stream": True}, user_id="u1"
        )

    assert exc.value.status_code == 502
    assert "credits" not in str(exc.value.detail)
    meter_cost.assert_not_awaited()
    client.aclose.assert_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("n", ["x", 0, 50, 2.5, True])
async def test_generation_stream_validates_n_before_quota_or_upstream(n):
    quota = AsyncMock()
    with (
        patch.object(images.finance, "check_quota_or_error", quota),
        pytest.raises(BaseHTTPException) as exc,
    ):
        await images.create_generation(
            {"prompt": "cat", "model": _MODEL, "stream": True, "n": n}, user_id="u1"
        )

    assert exc.value.status_code == 400
    quota.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generation_stream_meters_when_client_disconnects_after_completed():
    upstream = _StreamResponse(200, _SSE_LINES)
    client = _stream_client(upstream)
    with (
        patch.object(images.finance, "estimate_image_cost", return_value=1.0),
        patch.object(images.finance, "check_quota_or_error", AsyncMock()),
        patch.object(images.finance, "meter_cost", AsyncMock()) as meter_cost,
        patch.object(images.Settings, "openrouter_api_key", "key"),
        patch.object(
            images.catalog_api, "list_models", _catalog(_MODEL, streaming=True)
        ),
        patch.object(images.httpx, "AsyncClient", return_value=client),
    ):
        events = await images.open_generation_stream(
            {"prompt": "cat", "model": _MODEL, "stream": True}, user_id="u1"
        )
        await anext(events)
        completed = await anext(events)
        await events.aclose()

    assert completed["type"] == "image_generation.completed"
    assert upstream.closed is True
    meter_cost.assert_awaited_once()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generation_stream_without_completed_event_is_not_metered():
    lines = [f"data: {json.dumps(_PARTIAL)}", "data: [DONE]"]
    client = _stream_client(_StreamResponse(200, lines))
    with (
        patch.object(images.finance, "estimate_image_cost", return_value=1.0),
        patch.object(images.finance, "check_quota_or_error", AsyncMock()),
        patch.object(images.finance, "meter_cost", AsyncMock()) as meter_cost,
        patch.object(images.Settings, "openrouter_api_key", "key"),
        patch.object(
            images.catalog_api, "list_models", _catalog(_MODEL, streaming=True)
        ),
        patch.object(images.httpx, "AsyncClient", return_value=client),
    ):
        response = await images.create_generation(
            {"prompt": "cat", "model": _MODEL, "stream": True}, user_id="u1"
        )
        await _body_text(response)

    meter_cost.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_edit_rejects_stream_before_quota_or_upstream():
    # OpenRouter: "Streaming is not supported for image-to-image (edit) requests".
    check_quota = AsyncMock()
    with (
        patch.object(images.finance, "check_quota_or_error", check_quota),
        patch.object(images.httpx, "AsyncClient") as client_cls,
        pytest.raises(BaseHTTPException) as exc,
    ):
        await images.create_edit(
            {"prompt": "make it blue", "model": _MODEL, "stream": True},
            user_id="u1",
            image_bytes=b"png",
        )

    assert exc.value.status_code == 400
    assert exc.value.data["error"]["param"] == "stream"
    check_quota.assert_not_awaited()
    client_cls.assert_not_called()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_websocket_image_stream_relays_each_event():
    async def events():
        yield None
        yield {"type": "image_generation.partial_image", "b64_json": "AA"}
        yield {"type": "image_generation.completed", "b64_json": "AQID"}

    websocket = MagicMock()
    websocket.send_json = AsyncMock()
    with patch.object(
        ws_api.images_api,
        "open_generation_stream",
        AsyncMock(return_value=events()),
    ):
        event_type, payload = await ws_api.dispatch_request(
            {
                "type": "request.create",
                "path": "/images/generations",
                "body": {"prompt": "cat", "model": _MODEL, "stream": True},
            },
            websocket=websocket,
            user_id="u1",
            workspace_id=None,
        )

    sent = [call.args[0]["type"] for call in websocket.send_json.await_args_list]
    assert sent == ["image_generation.partial_image", "image_generation.completed"]
    assert (event_type, payload) == ("response.done", {"status": "completed"})


@pytest.mark.unit
def test_image_edits_route_forwards_stream_flag():
    app = FastAPI()
    app.include_router(openai_routes.router)
    app.dependency_overrides[openai_routes.auth] = lambda: SimpleNamespace(
        user_id="user-1"
    )
    create_edit = AsyncMock(return_value={"data": []})
    with (
        patch.object(openai_routes.images_api, "create_edit", create_edit),
        TestClient(app) as client,
    ):
        response = client.post(
            "/openai/v1/images/edits",
            data={"prompt": "make it blue", "model": _MODEL, "stream": "true"},
            files={"image": ("in.png", b"png", "image/png")},
        )

    assert response.status_code == 200, response.text
    assert create_edit.await_args.args[0]["stream"] is True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_generation_stream_closes_upstream_when_client_disconnects():
    upstream = _StreamResponse(200, _SSE_LINES)
    client = _stream_client(upstream)
    with (
        patch.object(images.finance, "estimate_image_cost", return_value=1.0),
        patch.object(images.finance, "check_quota_or_error", AsyncMock()),
        patch.object(images.finance, "meter_cost", AsyncMock()) as meter_cost,
        patch.object(images.Settings, "openrouter_api_key", "key"),
        patch.object(
            images.catalog_api, "list_models", _catalog(_MODEL, streaming=True)
        ),
        patch.object(images.httpx, "AsyncClient", return_value=client),
    ):
        events = await images.open_generation_stream(
            {"prompt": "cat", "model": _MODEL, "stream": True}, user_id="u1"
        )
        first = await anext(events)
        await events.aclose()

    assert first["type"] == "image_generation.partial_image"
    assert upstream.closed is True
    client.aclose.assert_awaited()
    meter_cost.assert_not_awaited()
