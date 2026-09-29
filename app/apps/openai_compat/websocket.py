"""WebSocket transport for OpenAI-compatible media requests."""

from __future__ import annotations

import base64
import binascii
import json
import logging
import wave
from collections.abc import Mapping
from io import BytesIO
from typing import Any
from uuid import uuid4

from fastapi import WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from usso.exceptions import USSOException

from apps.transcribe.ws_auth import authenticate_websocket
from utils.auth import require_user_id

from . import audio as audio_api
from . import catalog as catalog_api
from . import images as images_api
from .services import openai_error

logger = logging.getLogger(__name__)
_MAX_FILE_BYTES = 10 * 1024 * 1024


def _decode_file(value: object, *, field: str) -> tuple[bytes, str]:
    if not isinstance(value, Mapping):
        raise openai_error(
            400, "invalid_request_error", f"{field} must include filename and data"
        )
    filename = value.get("filename")
    encoded = value.get("data")
    if not isinstance(filename, str) or not filename:
        raise openai_error(
            400, "invalid_request_error", f"{field}.filename is required"
        )
    if not isinstance(encoded, str) or not encoded:
        raise openai_error(
            400, "invalid_request_error", f"{field}.data must be base64"
        )
    if encoded.startswith("data:"):
        _, separator, encoded = encoded.partition(",")
        if not separator:
            raise openai_error(
                400, "invalid_request_error", f"{field}.data is invalid"
            )
    if len(encoded) > ((_MAX_FILE_BYTES + 2) // 3) * 4:
        raise openai_error(
            413, "request_too_large", f"{field} exceeds the WebSocket file limit"
        )
    try:
        content = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise openai_error(
            400, "invalid_request_error", f"{field}.data must be valid base64"
        ) from exc
    if not content:
        raise openai_error(400, "invalid_request_error", f"{field} must not be empty")
    if len(content) > _MAX_FILE_BYTES:
        raise openai_error(
            413, "request_too_large", f"{field} exceeds the WebSocket file limit"
        )
    return content, filename


async def dispatch_request(
    envelope: object,
    *,
    websocket: WebSocket,
    user_id: str,
    workspace_id: str | None,
) -> tuple[str, object]:
    """Dispatch one OpenAI-shaped media request on a WebSocket connection."""
    if not isinstance(envelope, dict) or envelope.get("type") != "request.create":
        raise openai_error(
            400,
            "invalid_request_error",
            "Each WebSocket message must be a request.create object",
        )
    path = envelope.get("path")
    body = envelope.get("body")
    if not isinstance(path, str) or not isinstance(body, dict):
        raise openai_error(400, "invalid_request_error", "path and body are required")
    path = path.removeprefix("/openai/v1")

    if path == "/audio/transcriptions":
        content, filename = _decode_file(body.get("file"), field="file")
        response_format = body.get("response_format", "json")
        result = await audio_api.create_transcription(
            content,
            filename=filename,
            user_id=user_id,
            model=body.get("model") if isinstance(body.get("model"), str) else None,
            language=body.get("language")
            if isinstance(body.get("language"), str)
            else None,
            response_format=str(response_format),
            workspace_id=workspace_id,
        )
        return "response.completed", result

    if path == "/audio/speech":
        response = await audio_api.create_speech(
            body, user_id=user_id, workspace_id=workspace_id
        )
        if not isinstance(response, Response):
            raise openai_error(
                502, "upstream_error", "Speech provider returned an invalid response"
            )
        response_id = f"resp_{uuid4().hex}"
        item_id = f"item_{uuid4().hex}"
        await _send_audio_events(
            websocket, response, response_id=response_id, item_id=item_id
        )
        return "response.done", {
            "id": response_id,
            "status": "completed",
            "output": [
                {
                    "id": item_id,
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "audio",
                            "format": body.get("response_format", "mp3"),
                        }
                    ],
                }
            ],
        }

    if path == "/images/generations":
        response = await images_api.create_generation(
            body, user_id=user_id, workspace_id=workspace_id
        )
        return "response.completed", json.loads(bytes(response.body))

    if path == "/images/edits":
        image_content, _ = _decode_file(body.get("image"), field="image")
        mask_value = body.get("mask")
        mask_content = (
            _decode_file(mask_value, field="mask")[0]
            if mask_value is not None
            else None
        )
        response = await images_api.create_edit(
            body,
            user_id=user_id,
            image_bytes=image_content,
            mask_bytes=mask_content,
            workspace_id=workspace_id,
        )
        return "response.completed", json.loads(bytes(response.body))

    raise openai_error(
        404,
        "invalid_request_error",
        "Unsupported path; use an OpenAI-compatible audio or image endpoint",
    )


async def _send_audio_events(
    websocket: WebSocket, response: Response, *, response_id: str, item_id: str
) -> None:
    await websocket.send_json(
        {
            "type": "response.created",
            "response": {"id": response_id, "status": "in_progress"},
        }
    )
    content = response.body
    for offset in range(0, len(content), 48 * 1024):
        await websocket.send_json(
            {
                "type": "response.output_audio.delta",
                "response_id": response_id,
                "item_id": item_id,
                "output_index": 0,
                "content_index": 0,
                "delta": base64.b64encode(content[offset : offset + 48 * 1024]).decode(
                    "ascii"
                ),
            }
        )
    await websocket.send_json(
        {
            "type": "response.output_audio.done",
            "response_id": response_id,
            "item_id": item_id,
            "output_index": 0,
            "content_index": 0,
        }
    )


def _error_event(exc: BaseHTTPException) -> dict[str, object]:
    return {
        "type": "error",
        "error": {
            "message": str(exc.detail),
            "type": str(exc.error_code),
            "code": str(exc.error_code),
        },
    }


async def handle_openai_compat_websocket(websocket: WebSocket) -> None:
    """Authenticate a WebSocket and handle media request events."""
    try:
        user = authenticate_websocket(websocket)
    except USSOException:
        await websocket.close(code=4401, reason="Unauthorized")
        return

    await websocket.accept()
    user_id = require_user_id(user)
    workspace_raw: Any = getattr(user, "workspace_id", None)
    workspace_id = workspace_raw if isinstance(workspace_raw, str) else None

    try:
        while True:
            try:
                envelope = await websocket.receive_json()
            except WebSocketDisconnect:
                return
            try:
                event_type, response = await dispatch_request(
                    envelope,
                    websocket=websocket,
                    user_id=user_id,
                    workspace_id=workspace_id,
                )
                await websocket.send_json({"type": event_type, "response": response})
            except BaseHTTPException as exc:
                await websocket.send_json(_error_event(exc))
            except Exception:
                logger.exception("OpenAI-compatible WebSocket request failed")
                await websocket.send_json(
                    {
                        "type": "error",
                        "error": {
                            "message": "Media provider request failed",
                            "type": "upstream_error",
                            "code": "upstream_error",
                        },
                    }
                )
    finally:
        if websocket.client_state.value == 1:
            await websocket.close()


def _realtime_error(code: str, message: str) -> dict[str, object]:
    return {
        "event_id": f"event_{uuid4().hex}",
        "type": "error",
        "error": {"type": code, "code": code, "message": message, "param": None},
    }


def _has_transcription_model(catalog: dict[str, object], model: str) -> bool:
    rows = catalog.get("data")
    return isinstance(rows, list) and any(
        isinstance(row, dict)
        and row.get("id") == model
        and "transcription" in row.get("capabilities", [])
        for row in rows
    )


def _audio_file(content: bytes, audio_format: object) -> tuple[bytes, str]:
    format_config = audio_format if isinstance(audio_format, dict) else {}
    mime_type = format_config.get("type", "audio/pcm")
    if mime_type == "audio/pcm":
        sample_rate = format_config.get("rate", 24000)
        channels = format_config.get("channels", 1)
        if (
            not isinstance(sample_rate, int)
            or not 8000 <= sample_rate <= 96000
            or not isinstance(channels, int)
            or channels not in {1, 2}
            or len(content) % (2 * channels) != 0
        ):
            raise openai_error(
                400, "invalid_request_error", "Invalid PCM format or audio length"
            )
        buffer = BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setnchannels(channels)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate)
            wav.writeframes(content)
        return buffer.getvalue(), "realtime.wav"
    extensions = {
        "audio/wav": "wav",
        "audio/mpeg": "mp3",
        "audio/mp3": "mp3",
        "audio/ogg": "ogg",
        "audio/flac": "flac",
        "audio/webm": "webm",
        "audio/aac": "aac",
    }
    extension = extensions.get(mime_type)
    if extension is None:
        raise openai_error(
            400, "invalid_request_error", "Unsupported Realtime input audio format"
        )
    return content, f"realtime.{extension}"


async def handle_openai_realtime_websocket(websocket: WebSocket) -> None:
    """Handle OpenAI Realtime transcription events across configured providers."""
    try:
        user = authenticate_websocket(websocket)
    except USSOException:
        await websocket.close(code=4401, reason="Unauthorized")
        return

    await websocket.accept()
    user_id = require_user_id(user)
    workspace_raw: Any = getattr(user, "workspace_id", None)
    workspace_id = workspace_raw if isinstance(workspace_raw, str) else None
    requested_model = websocket.query_params.get("model")
    audio_buffer = bytearray()
    session: dict[str, object] = {}
    session_id = f"sess_{uuid4().hex}"
    await websocket.send_json(
        {
            "event_id": f"event_{uuid4().hex}",
            "type": "session.created",
            "session": {
                "id": session_id,
                "object": "realtime.session",
                "type": "transcription",
                "model": requested_model,
            },
        }
    )

    try:
        while True:
            try:
                event = await websocket.receive_json()
            except WebSocketDisconnect:
                return
            try:
                await _dispatch_realtime_event(
                    event,
                    websocket=websocket,
                    session=session,
                    audio_buffer=audio_buffer,
                    session_id=session_id,
                    requested_model=requested_model,
                    user_id=user_id,
                    workspace_id=workspace_id,
                )
            except BaseHTTPException as exc:
                await websocket.send_json(
                    _realtime_error(str(exc.error_code), str(exc.detail))
                )
            except Exception:
                logger.exception("OpenAI-compatible Realtime transcription failed")
                await websocket.send_json(
                    _realtime_error("upstream_error", "Transcription request failed")
                )
    finally:
        if websocket.client_state.value == 1:
            await websocket.close()


async def _dispatch_realtime_event(
    event: object,
    *,
    websocket: WebSocket,
    session: dict[str, object],
    audio_buffer: bytearray,
    session_id: str,
    requested_model: str | None,
    user_id: str,
    workspace_id: str | None,
) -> None:
    if not isinstance(event, dict) or not isinstance(event.get("type"), str):
        raise openai_error(
            400, "invalid_request_error", "Realtime event type is required"
        )
    event_type = event["type"]
    if event_type == "session.update":
        await _update_realtime_session(
            event, websocket=websocket, session=session,
            session_id=session_id, requested_model=requested_model
        )
    elif event_type == "input_audio_buffer.append":
        _append_realtime_audio(event, audio_buffer)
    elif event_type == "input_audio_buffer.clear":
        audio_buffer.clear()
        await websocket.send_json(
            {"event_id": f"event_{uuid4().hex}", "type": "input_audio_buffer.cleared"}
        )
    elif event_type == "input_audio_buffer.commit":
        await _commit_realtime_audio(
            websocket, session, audio_buffer, user_id=user_id,
            workspace_id=workspace_id
        )
    else:
        raise openai_error(
            400, "invalid_request_error", f"Unsupported Realtime event: {event_type}"
        )


async def _update_realtime_session(
    event: dict[str, object],
    *,
    websocket: WebSocket,
    session: dict[str, object],
    session_id: str,
    requested_model: str | None,
) -> None:
    candidate = event.get("session")
    if (
        not isinstance(candidate, dict)
        or candidate.get("type", "transcription") != "transcription"
    ):
        raise openai_error(
            400, "invalid_request_error",
            "This Realtime endpoint supports transcription sessions"
        )
    audio = candidate.get("audio")
    input_config = audio.get("input") if isinstance(audio, dict) else None
    transcription = (
        input_config.get("transcription") if isinstance(input_config, dict) else None
    )
    transcription = transcription if isinstance(transcription, dict) else {}
    model = transcription.get("model") or candidate.get("model") or requested_model
    if not isinstance(model, str) or not _has_transcription_model(
        await catalog_api.list_models(), model
    ):
        raise openai_error(
            400, "invalid_request_error", "Select an available transcription model"
        )
    session.clear()
    session.update(candidate)
    session["model"] = model
    await websocket.send_json({
        "event_id": f"event_{uuid4().hex}", "type": "session.updated",
        "session": {
            "id": session_id, "object": "realtime.session",
            "type": "transcription", "model": model
        }
    })


def _append_realtime_audio(event: dict[str, object], audio_buffer: bytearray) -> None:
    encoded = event.get("audio")
    if not isinstance(encoded, str):
        raise openai_error(400, "invalid_request_error", "audio must be base64")
    try:
        chunk = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise openai_error(
            400, "invalid_request_error", "audio must be valid base64"
        ) from exc
    if len(audio_buffer) + len(chunk) > _MAX_FILE_BYTES:
        audio_buffer.clear()
        raise openai_error(
            413,
            "request_too_large",
            "Realtime audio buffer exceeds the WebSocket file limit",
        )
    audio_buffer.extend(chunk)


async def _commit_realtime_audio(
    websocket: WebSocket,
    session: dict[str, object],
    audio_buffer: bytearray,
    *,
    user_id: str,
    workspace_id: str | None,
) -> None:
    model = session.get("model")
    if not audio_buffer:
        raise openai_error(400, "invalid_request_error", "Audio buffer is empty")
    if not isinstance(model, str):
        raise openai_error(
            400,
            "invalid_request_error",
            "Select a transcription model with session.update",
        )
    audio = session.get("audio")
    input_config = audio.get("input") if isinstance(audio, dict) else None
    input_config = input_config if isinstance(input_config, dict) else {}
    file_content, filename = _audio_file(
        bytes(audio_buffer), input_config.get("format")
    )
    audio_buffer.clear()
    item_id = f"item_{uuid4().hex}"
    await websocket.send_json({
        "event_id": f"event_{uuid4().hex}", "type": "input_audio_buffer.committed",
        "previous_item_id": None, "item_id": item_id
    })
    transcription = input_config.get("transcription")
    transcription = transcription if isinstance(transcription, dict) else {}
    language = transcription.get("language")
    languages = transcription.get("languages")
    if not isinstance(language, str) and isinstance(languages, list):
        language = next((value for value in languages if isinstance(value, str)), None)
    result = await audio_api.create_transcription(
        file_content, filename=filename, user_id=user_id, model=model,
        language=language if isinstance(language, str) else None,
        workspace_id=workspace_id
    )
    transcript = str(result.get("text", ""))
    await websocket.send_json({
        "event_id": f"event_{uuid4().hex}",
        "type": "conversation.item.input_audio_transcription.delta",
        "item_id": item_id, "content_index": 0, "delta": transcript
    })
    await websocket.send_json({
        "event_id": f"event_{uuid4().hex}",
        "type": "conversation.item.input_audio_transcription.completed",
        "item_id": item_id, "content_index": 0, "transcript": transcript
    })
