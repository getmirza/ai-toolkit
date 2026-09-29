from __future__ import annotations

import base64
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect, WebSocketState

from apps.openai_compat import routes
from apps.openai_compat import websocket as websocket_api


@pytest.mark.unit
@pytest.mark.asyncio
async def test_websocket_dispatch_transcription_uses_openai_payload_and_model():
    envelope = {
        "type": "request.create",
        "path": "/audio/transcriptions",
        "body": {
            "model": "groq/whisper-large-v3-turbo",
            "language": "fa",
            "response_format": "json",
            "file": {
                "filename": "sample.wav",
                "data": base64.b64encode(b"audio-bytes").decode("ascii"),
            },
        },
    }
    with patch.object(
        websocket_api.audio_api,
        "create_transcription",
        AsyncMock(return_value={"text": "سلام"}),
    ) as transcribe:
        event_type, result = await websocket_api.dispatch_request(
            envelope, websocket=AsyncMock(), user_id="u1", workspace_id="w1"
        )

    assert event_type == "response.completed"
    assert result == {"text": "سلام"}
    assert transcribe.await_args.kwargs == {
        "filename": "sample.wav",
        "user_id": "u1",
        "model": "groq/whisper-large-v3-turbo",
        "language": "fa",
        "response_format": "json",
        "workspace_id": "w1",
    }
    assert transcribe.await_args.args == (b"audio-bytes",)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_websocket_dispatch_speech_sends_audio_delta_events():
    socket = AsyncMock()
    response = Response(content=b"audio-bytes", media_type="audio/mpeg")
    envelope = {
        "type": "request.create",
        "path": "/openai/v1/audio/speech",
        "body": {"model": "openai/tts-1", "input": "hello"},
    }
    with patch.object(
        websocket_api.audio_api, "create_speech", AsyncMock(return_value=response)
    ):
        event_type, result = await websocket_api.dispatch_request(
            envelope, websocket=socket, user_id="u1", workspace_id=None
        )

    assert event_type == "response.done"
    assert result["status"] == "completed"
    assert [call.args[0]["type"] for call in socket.send_json.await_args_list] == [
        "response.created",
        "response.output_audio.delta",
        "response.output_audio.done",
    ]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_websocket_dispatch_image_generation_returns_openai_response():
    envelope = {
        "type": "request.create",
        "path": "/images/generations",
        "body": {"model": "openai/gpt-image-2", "prompt": "small icon"},
    }
    response = JSONResponse({"created": 1, "data": [{"b64_json": "aW1hZ2U="}]})
    with patch.object(
        websocket_api.images_api,
        "create_generation",
        AsyncMock(return_value=response),
    ):
        event_type, result = await websocket_api.dispatch_request(
            envelope, websocket=AsyncMock(), user_id="u1", workspace_id=None
        )

    assert event_type == "response.completed"
    assert result == {"created": 1, "data": [{"b64_json": "aW1hZ2U="}]}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_websocket_dispatch_image_edit_decodes_image_and_mask():
    envelope = {
        "type": "request.create",
        "path": "/images/edits",
        "body": {
            "model": "openai/gpt-image-2",
            "prompt": "remove background",
            "image": {"filename": "image.png", "data": "aW1hZ2U="},
            "mask": {"filename": "mask.png", "data": "bWFzaw=="},
        },
    }
    response = JSONResponse({"created": 1, "data": [{"b64_json": "ZWRpdA=="}]})
    with patch.object(
        websocket_api.images_api, "create_edit", AsyncMock(return_value=response)
    ) as edit:
        event_type, result = await websocket_api.dispatch_request(
            envelope, websocket=AsyncMock(), user_id="u1", workspace_id=None
        )

    assert event_type == "response.completed"
    assert result == {"created": 1, "data": [{"b64_json": "ZWRpdA=="}]}
    assert edit.await_args.kwargs["image_bytes"] == b"image"
    assert edit.await_args.kwargs["mask_bytes"] == b"mask"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_websocket_dispatch_rejects_invalid_base64():
    envelope = {
        "type": "request.create",
        "path": "/audio/transcriptions",
        "body": {"file": {"filename": "sample.wav", "data": "%%%"}},
    }
    with pytest.raises(Exception) as exc:
        await websocket_api.dispatch_request(
            envelope, websocket=AsyncMock(), user_id="u1", workspace_id=None
        )

    assert exc.value.status_code == 400


@pytest.mark.unit
def test_openai_compat_websocket_route_authenticates_and_handles_requests():
    app = FastAPI()
    app.include_router(routes.router)
    envelope = {
        "type": "request.create",
        "path": "/images/generations",
        "body": {"model": "openai/gpt-image-2", "prompt": "small icon"},
    }
    response = JSONResponse({"created": 1, "data": [{"b64_json": "aW1hZ2U="}]})
    with (
        patch.object(
            websocket_api,
            "authenticate_websocket",
            return_value=SimpleNamespace(workspace_id=None),
        ),
        patch.object(websocket_api, "require_user_id", return_value="u1"),
        patch.object(
            websocket_api.images_api,
            "create_generation",
            AsyncMock(return_value=response),
        ),
        TestClient(app) as client, client.websocket_connect("/openai/v1/ws") as socket
    ):
        socket.send_json(envelope)
        result = socket.receive_json()

    assert result == {
        "type": "response.completed",
        "response": {"created": 1, "data": [{"b64_json": "aW1hZ2U="}]},
    }


@pytest.mark.unit
@pytest.mark.asyncio
async def test_websocket_sends_one_completion_event_per_request():
    envelope = {
        "type": "request.create",
        "path": "/images/generations",
        "body": {"model": "openai/gpt-image-2", "prompt": "small icon"},
    }
    socket = AsyncMock()
    socket.client_state = WebSocketState.CONNECTED
    socket.receive_json = AsyncMock(
        side_effect=[envelope, WebSocketDisconnect(code=1000)]
    )
    response = JSONResponse({"created": 1, "data": []})
    with (
        patch.object(
            websocket_api, "authenticate_websocket", return_value=SimpleNamespace()
        ),
        patch.object(websocket_api, "require_user_id", return_value="u1"),
        patch.object(
            websocket_api.images_api,
            "create_generation",
            AsyncMock(return_value=response),
        ),
    ):
        await websocket_api.handle_openai_compat_websocket(socket)

    assert [call.args[0]["type"] for call in socket.send_json.await_args_list] == [
        "response.completed"
    ]


@pytest.mark.unit
def test_openai_realtime_websocket_routes_transcription_model():
    app = FastAPI()
    app.include_router(routes.router)
    catalog = {
        "data": [
            {"id": "groq/whisper-large-v3-turbo", "capabilities": ["transcription"]}
        ]
    }
    with (
        patch.object(
            websocket_api,
            "authenticate_websocket",
            return_value=SimpleNamespace(workspace_id=None),
        ),
        patch.object(websocket_api, "require_user_id", return_value="u1"),
        patch.object(websocket_api.catalog_api, "list_models", AsyncMock(return_value=catalog)),
        patch.object(
            websocket_api.audio_api,
            "create_transcription",
            AsyncMock(return_value={"text": "hello"}),
        ) as transcribe,
        TestClient(app) as client,
        client.websocket_connect(
            "/openai/v1/realtime?model=groq/whisper-large-v3-turbo"
        ) as socket,
    ):
        assert socket.receive_json()["type"] == "session.created"
        socket.send_json(
            {"type": "session.update", "session": {"type": "transcription"}}
        )
        assert socket.receive_json()["type"] == "session.updated"
        socket.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(b"\x00\x00").decode("ascii"),
            }
        )
        socket.send_json({"type": "input_audio_buffer.commit"})
        assert socket.receive_json()["type"] == "input_audio_buffer.committed"
        assert socket.receive_json()["type"] == (
            "conversation.item.input_audio_transcription.delta"
        )
        completed = socket.receive_json()

    assert completed["type"] == "conversation.item.input_audio_transcription.completed"
    assert completed["transcript"] == "hello"
    assert transcribe.await_args.kwargs["model"] == "groq/whisper-large-v3-turbo"
