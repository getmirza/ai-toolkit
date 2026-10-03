from __future__ import annotations

import asyncio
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
async def test_websocket_close_tolerates_client_disconnect_race():
    socket = AsyncMock()
    socket.client_state = WebSocketState.CONNECTED
    socket.close.side_effect = WebSocketDisconnect(code=1000)

    await websocket_api._close_websocket(socket)

    socket.close.assert_awaited_once()


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("protocol", "adapter"),
    [
        ("google.live.transcription", "apps.openai_compat.gemini_live.proxy_realtime"),
        ("google.live.session", "apps.openai_compat.gemini_live.proxy_realtime"),
        (
            "elevenlabs.realtime.transcription",
            "apps.openai_compat.elevenlabs_live.proxy_realtime",
        ),
    ],
)
async def test_realtime_routes_provider_specific_protocols_to_the_correct_adapter(
    protocol, adapter
):
    socket = AsyncMock()
    with (
        patch.object(
            websocket_api,
            "_openai_realtime_protocol",
            AsyncMock(return_value=protocol),
        ),
        patch(adapter, new_callable=AsyncMock) as proxy,
    ):
        handled = await websocket_api._route_openai_realtime_model(
            socket,
            requested_model="provider/model-id",
            user_id="user-id",
            workspace_id="workspace-id",
        )

    assert handled is True
    proxy.assert_awaited_once_with(
        socket,
        requested_model="provider/model-id",
        user_id="user-id",
        workspace_id="workspace-id",
    )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_soniox_realtime_commit_sends_text_end_of_audio_frame():
    socket = AsyncMock()
    upstream = AsyncMock()

    await websocket_api._process_openai_soniox_audio_event(
        {"type": "input_audio_buffer.commit"},
        websocket=socket,
        upstream=upstream,
        stop=asyncio.Event(),
        state={"bytes": 2, "max_bytes": 100},
    )

    assert upstream.send.await_args.args == ("",)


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
        TestClient(app) as client,
        client.websocket_connect("/openai/v1/ws") as socket,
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
        patch.object(
            websocket_api.catalog_api, "list_models", AsyncMock(return_value=catalog)
        ),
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
        socket.send_json({
            "type": "session.update",
            "session": {"type": "transcription"},
        })
        assert socket.receive_json()["type"] == "session.updated"
        socket.send_json({
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(b"\x00\x00").decode("ascii"),
        })
        socket.send_json({"type": "input_audio_buffer.commit"})
        assert socket.receive_json()["type"] == "input_audio_buffer.committed"
        assert socket.receive_json()["type"] == (
            "conversation.item.input_audio_transcription.delta"
        )
        completed = socket.receive_json()

    assert completed["type"] == "conversation.item.input_audio_transcription.completed"
    assert completed["transcript"] == "hello"
    assert transcribe.await_args.kwargs["model"] == "groq/whisper-large-v3-turbo"


@pytest.mark.unit
def test_native_openai_realtime_event_uses_catalog_model():
    event = {"type": "session.update", "session": {"type": "realtime"}}

    result = websocket_api._prepare_openai_realtime_event(
        event, "openai/gpt-live-transcribe"
    )

    assert result["session"]["type"] == "transcription"
    assert result["session"]["audio"]["input"]["transcription"]["model"] == (
        "gpt-live-transcribe"
    )


@pytest.mark.unit
def test_openai_realtime_session_event_locks_catalog_model():
    event = {"type": "session.update", "session": {"model": "wrong/model"}}

    result = websocket_api._prepare_openai_realtime_session_event(
        event, "gpt-realtime-2.1"
    )

    assert result["session"]["type"] == "realtime"
    assert result["session"]["model"] == "gpt-realtime-2.1"


@pytest.mark.unit
def test_openai_live_session_start_maps_voice_and_pcm_format():
    event = {
        "type": "session.update",
        "session": {
            "type": "realtime",
            "instructions": "Answer briefly.",
            "audio": {
                "input": {"format": {"type": "audio/pcm", "rate": 16000}},
                "output": {"voice": "marin"},
            },
        },
    }

    result = websocket_api._prepare_openai_live_start(event)

    assert result["type"] == "session.start"
    assert result["session"]["model"] == "gpt-live-1"
    assert result["session"]["instructions"] == "Answer briefly."
    assert result["session"]["audio"]["format"] == {
        "type": "audio/pcm",
        "rate": 16000,
    }


@pytest.mark.unit
def test_openai_live_audio_delta_maps_to_realtime_audio_event():
    state = {"response_id": "resp_1", "item_id": "item_1"}

    event = websocket_api._translate_openai_live_session_event(
        {"type": "session.output_audio.delta", "delta": "AQID"}, state
    )

    assert event["type"] == "response.output_audio.delta"
    assert event["delta"] == "AQID"
    assert event["response_id"] == "resp_1"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_native_openai_realtime_checks_quota_before_audio_commit():
    state = {
        "audio_bytes": 0,
        "sample_rate": 24000,
        "pending_seconds": [],
        "item_seconds": {},
    }
    audio = base64.b64encode(bytes(48000)).decode("ascii")
    with (
        patch.object(
            websocket_api.finance, "estimate_transcribe_cost", return_value=2.5
        ),
        patch.object(
            websocket_api.finance,
            "check_quota_or_error",
            AsyncMock(),
        ) as check_quota,
    ):
        await websocket_api._track_openai_client_audio(
            {"type": "input_audio_buffer.append", "audio": audio},
            requested_model="openai/gpt-live-transcribe",
            usage_state=state,
            user_id="u1",
            workspace_id="w1",
        )
        await websocket_api._track_openai_client_audio(
            {"type": "input_audio_buffer.commit"},
            requested_model="openai/gpt-live-transcribe",
            usage_state=state,
            user_id="u1",
            workspace_id="w1",
        )

    check_quota.assert_awaited_once_with("u1", 2.5, workspace_id="w1")
    assert state["pending_seconds"] == [1.0]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_native_openai_realtime_meters_only_completed_transcriptions():
    state = {"pending_seconds": [2.0], "item_seconds": {}}
    with (
        patch.object(
            websocket_api.finance, "estimate_transcribe_cost", return_value=1.0
        ),
        patch.object(websocket_api.finance, "meter_cost", AsyncMock()) as meter,
    ):
        await websocket_api._track_openai_server_usage(
            '{"type":"input_audio_buffer.committed","item_id":"it_1"}',
            requested_model="openai/gpt-live-transcribe",
            usage_state=state,
            user_id="u1",
            workspace_id=None,
        )
        await websocket_api._track_openai_server_usage(
            '{"type":"conversation.item.input_audio_transcription.completed",'
            '"item_id":"it_1","usage":{"audio_seconds":2}}',
            requested_model="openai/gpt-live-transcribe",
            usage_state=state,
            user_id="u1",
            workspace_id=None,
        )

    meter.assert_awaited_once()
    assert meter.await_args.kwargs["meta_data"]["audio_duration_seconds"] == (
        pytest.approx(2.0)
    )
    assert meter.await_args.kwargs["meta_data"]["upstream_usage"] == {
        "audio_seconds": 2
    }


@pytest.mark.unit
@pytest.mark.asyncio
async def test_soniox_realtime_tts_streams_audio_and_meters_on_completion(monkeypatch):
    class FakeUpstream:
        def __init__(self):
            self.sent = []
            self.responses = iter([
                '{"audio":"AQID"}',
                '{"terminated":true}',
            ])

        async def send(self, message):
            self.sent.append(message)

        async def recv(self):
            return next(self.responses)

    upstream = FakeUpstream()
    websocket = AsyncMock()
    state = {
        "language": "en",
        "voice": "Adrian",
        "audio_format": "pcm_s16le",
        "sample_rate": 24000,
        "text": "Hello",
    }
    with (
        patch("server.config.Settings.soniox_api_key", "secret"),
        patch.object(websocket_api.finance, "estimate_speech_cost", return_value=1.5),
        patch.object(
            websocket_api.finance, "check_quota_or_error", AsyncMock()
        ) as check_quota,
        patch.object(websocket_api.finance, "meter_cost", AsyncMock()) as meter,
    ):
        await websocket_api._generate_soniox_realtime_speech(
            websocket,
            upstream,
            state,
            user_id="u1",
            workspace_id="w1",
        )

    check_quota.assert_awaited_once_with("u1", 1.5, workspace_id="w1")
    meter.assert_awaited_once()
    assert '"api_key": "secret"' in upstream.sent[0]
    sent_events = [call.args[0]["type"] for call in websocket.send_json.await_args_list]
    assert sent_events == [
        "response.created",
        "response.output_audio.delta",
        "response.output_audio.done",
        "response.done",
    ]
