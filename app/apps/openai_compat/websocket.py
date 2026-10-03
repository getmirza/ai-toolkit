"""WebSocket transport for OpenAI-compatible media requests."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import wave
from collections.abc import AsyncIterator, Mapping
from io import BytesIO
from typing import Any
from uuid import uuid4

import websockets
from fastapi import WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from usso.exceptions import USSOException
from websockets.asyncio.client import ClientConnection

from apps.transcribe.ws_auth import authenticate_websocket
from utils.auth import require_user_id
from utils.billing import finance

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
        raise openai_error(400, "invalid_request_error", f"{field}.data must be base64")
    if encoded.startswith("data:"):
        _, separator, encoded = encoded.partition(",")
        if not separator:
            raise openai_error(400, "invalid_request_error", f"{field}.data is invalid")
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
        if body.get("stream"):
            events = await images_api.open_generation_stream(
                body, user_id=user_id, workspace_id=workspace_id
            )
            return await _relay_image_events(websocket, events)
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
        if body.get("stream"):
            events = await images_api.open_edit_stream(
                body,
                user_id=user_id,
                image_bytes=image_content,
                mask_bytes=mask_content,
                workspace_id=workspace_id,
            )
            return await _relay_image_events(websocket, events)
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


async def _relay_image_events(
    websocket: WebSocket, events: AsyncIterator[dict | None]
) -> tuple[str, object]:
    """Forward each upstream image event (partial and completed) as it arrives."""
    async for event in events:
        if event is not None:
            await websocket.send_json(event)
    return "response.done", {"status": "completed"}


async def _send_audio_events(
    websocket: WebSocket, response: Response, *, response_id: str, item_id: str
) -> None:
    await websocket.send_json({
        "type": "response.created",
        "response": {"id": response_id, "status": "in_progress"},
    })
    content = response.body
    for offset in range(0, len(content), 48 * 1024):
        await websocket.send_json({
            "type": "response.output_audio.delta",
            "response_id": response_id,
            "item_id": item_id,
            "output_index": 0,
            "content_index": 0,
            "delta": base64.b64encode(content[offset : offset + 48 * 1024]).decode(
                "ascii"
            ),
        })
    await websocket.send_json({
        "type": "response.output_audio.done",
        "response_id": response_id,
        "item_id": item_id,
        "output_index": 0,
        "content_index": 0,
    })


def _error_event(exc: BaseHTTPException) -> dict[str, object]:
    return {
        "type": "error",
        "error": {
            "message": str(exc.detail),
            "type": str(exc.error_code),
            "code": str(exc.error_code),
        },
    }


async def _close_websocket(websocket: WebSocket) -> None:
    if websocket.client_state.value == 1:
        try:
            await websocket.close()
        except WebSocketDisconnect:
            return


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
                await websocket.send_json({
                    "type": "error",
                    "error": {
                        "message": "Media provider request failed",
                        "type": "upstream_error",
                        "code": "upstream_error",
                    },
                })
    finally:
        await _close_websocket(websocket)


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

    user_id = require_user_id(user)
    workspace_raw: Any = getattr(user, "workspace_id", None)
    workspace_id = workspace_raw if isinstance(workspace_raw, str) else None
    requested_model = websocket.query_params.get("model")
    if requested_model is not None and requested_model.startswith((
        "openai/",
        "gemini/",
        "elevenlabs/",
    )):
        handled = await _route_openai_realtime_model(
            websocket,
            requested_model=requested_model,
            user_id=user_id,
            workspace_id=workspace_id,
        )
        if handled:
            return
    if await _route_soniox_realtime_model(
        websocket,
        requested_model=requested_model,
        user_id=user_id,
        workspace_id=workspace_id,
    ):
        return
    await websocket.accept()
    audio_buffer = bytearray()
    session: dict[str, object] = {}
    session_id = f"sess_{uuid4().hex}"
    await websocket.send_json({
        "event_id": f"event_{uuid4().hex}",
        "type": "session.created",
        "session": {
            "id": session_id,
            "object": "realtime.session",
            "type": "transcription",
            "model": requested_model,
        },
    })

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
        await _close_websocket(websocket)


async def _route_soniox_realtime_model(
    websocket: WebSocket,
    *,
    requested_model: str | None,
    user_id: str,
    workspace_id: str | None,
) -> bool:
    if requested_model == "soniox/tts-rt-v2":
        await _proxy_soniox_realtime_speech(
            websocket, user_id=user_id, workspace_id=workspace_id
        )
        return True
    if requested_model == "soniox/stt-rt-v5":
        await _proxy_soniox_realtime_transcription(
            websocket, user_id=user_id, workspace_id=workspace_id
        )
        return True
    return False


async def _proxy_openai_realtime_transcription(
    websocket: WebSocket,
    *,
    requested_model: str,
    user_id: str,
    workspace_id: str | None,
) -> None:
    """Proxy native OpenAI transcription events without exposing its API key."""
    from server.config import Settings

    if not await _openai_realtime_model_available(requested_model):
        await websocket.close(code=4404, reason="Realtime model unavailable")
        return
    if not Settings.openai_direct_api_key:
        await websocket.close(code=1011, reason="Realtime provider unavailable")
        return
    await websocket.accept()
    try:
        await _run_openai_realtime_proxy(
            websocket,
            requested_model,
            Settings.openai_direct_api_key,
            user_id,
            workspace_id,
        )
    except (websockets.WebSocketException, OSError, TimeoutError) as exc:
        logger.warning("OpenAI Realtime upstream unavailable: %s", type(exc).__name__)
        if websocket.client_state.value == 1:
            await websocket.send_json(
                _realtime_error("upstream_error", "Realtime provider unavailable")
            )
    finally:
        await _close_websocket(websocket)


async def _openai_realtime_model_available(requested_model: str) -> bool:
    rows = (await catalog_api.list_models()).get("data")
    return isinstance(rows, list) and any(
        isinstance(row, dict)
        and row.get("id") == requested_model
        and "openai.realtime.transcription" in row.get("realtime_protocols", [])
        for row in rows
    )


async def _openai_realtime_protocol(requested_model: str) -> str | None:
    rows = (await catalog_api.list_models()).get("data")
    if not isinstance(rows, list):
        return None
    model = next(
        (
            row
            for row in rows
            if isinstance(row, dict) and row.get("id") == requested_model
        ),
        None,
    )
    protocols = model.get("realtime_protocols") if isinstance(model, dict) else None
    return protocols[0] if isinstance(protocols, list) and protocols else None


async def _route_openai_realtime_model(
    websocket: WebSocket,
    *,
    requested_model: str,
    user_id: str,
    workspace_id: str | None,
) -> bool:
    protocol = await _openai_realtime_protocol(requested_model)
    if protocol == "elevenlabs.realtime.transcription":
        from . import elevenlabs_live

        await elevenlabs_live.proxy_realtime(
            websocket,
            requested_model=requested_model,
            user_id=user_id,
            workspace_id=workspace_id,
        )
        return True
    if protocol in {"google.live.transcription", "google.live.session"}:
        from . import gemini_live

        await gemini_live.proxy_realtime(
            websocket,
            requested_model=requested_model,
            user_id=user_id,
            workspace_id=workspace_id,
        )
        return True
    if protocol == "openai.realtime.transcription":
        await _proxy_openai_realtime_transcription(
            websocket,
            requested_model=requested_model,
            user_id=user_id,
            workspace_id=workspace_id,
        )
        return True
    if protocol == "openai.realtime.session":
        await _proxy_openai_realtime_session(websocket, requested_model)
        return True
    if protocol == "openai.live.session":
        await _proxy_openai_live_session(
            websocket, requested_model, user_id=user_id, workspace_id=workspace_id
        )
        return True
    return False


async def _proxy_openai_live_session(
    websocket: WebSocket,
    requested_model: str,
    *,
    user_id: str,
    workspace_id: str | None,
) -> None:
    from server.config import Settings

    if not Settings.openai_direct_api_key:
        await websocket.close(code=1011, reason="Realtime provider unavailable")
        return
    await websocket.accept()
    session_id = f"sess_{uuid4().hex}"
    await websocket.send_json({
        "event_id": f"event_{uuid4().hex}",
        "type": "session.created",
        "session": {
            "id": session_id,
            "object": "realtime.session",
            "type": "realtime",
            "model": requested_model,
        },
    })
    try:
        await _run_openai_live_session(
            websocket,
            Settings.openai_direct_api_key,
            requested_model,
            session_id,
            user_id,
            workspace_id,
        )
    except BaseHTTPException as exc:
        if websocket.client_state.value == 1:
            await websocket.send_json(
                _realtime_error(str(exc.error_code), str(exc.detail))
            )
    except (websockets.WebSocketException, OSError, TimeoutError) as exc:
        logger.warning("OpenAI Live session unavailable: %s", type(exc).__name__)
        if websocket.client_state.value == 1:
            await websocket.send_json(
                _realtime_error("upstream_error", "Live provider unavailable")
            )
    finally:
        await _close_websocket(websocket)


async def _run_openai_live_session(
    websocket: WebSocket,
    api_key: str,
    requested_model: str,
    session_id: str,
    user_id: str,
    workspace_id: str | None,
) -> None:
    async with websockets.connect(
        "wss://api.openai.com/v1/live/sessions",
        additional_headers={"Authorization": f"Bearer {api_key}"},
        open_timeout=15,
        close_timeout=10,
        max_size=10 * 1024 * 1024,
    ) as upstream:
        first_event = await websocket.receive_json()
        start_event = _prepare_openai_live_start(first_event)
        if start_event is None:
            await websocket.send_json(
                _realtime_error("invalid_request_error", "Send session.update first")
            )
            return
        estimate = finance.estimate_transcribe_cost(
            minutes=1 / 60, provider="openai", model="gpt-live-1"
        )
        await finance.check_quota_or_error(user_id, estimate, workspace_id=workspace_id)
        await upstream.send(json.dumps(start_event, separators=(",", ":")))
        raw_started = await upstream.recv()
        if isinstance(raw_started, bytes):
            raw_started = raw_started.decode("utf-8")
        started = json.loads(raw_started)
        if not isinstance(started, dict) or started.get("type") != "session.started":
            await websocket.send_json(
                _realtime_error("upstream_error", "Live session could not be started")
            )
            return
        await websocket.send_json({
            "event_id": f"event_{uuid4().hex}",
            "type": "session.updated",
            "session": {
                "id": session_id,
                "object": "realtime.session",
                "type": "realtime",
                "model": requested_model,
                "audio": started.get("session", {}).get("audio"),
            },
        })
        await _relay_openai_live_session(
            websocket,
            upstream,
            user_id=user_id,
            workspace_id=workspace_id,
            session_id=session_id,
        )


def _prepare_openai_live_start(event: object) -> dict[str, object] | None:
    if not isinstance(event, dict) or event.get("type") != "session.update":
        return None
    session = event.get("session")
    session = session if isinstance(session, dict) else {}
    audio = session.get("audio")
    audio = audio if isinstance(audio, dict) else {}
    input_audio = audio.get("input")
    input_audio = input_audio if isinstance(input_audio, dict) else {}
    output_audio = audio.get("output")
    output_audio = output_audio if isinstance(output_audio, dict) else {}
    audio_format = input_audio.get("format")
    audio_format = audio_format if isinstance(audio_format, dict) else {}
    live_config: dict[str, object] = {
        "model": "gpt-live-1",
        "instructions": session.get("instructions") or "Be concise and helpful.",
        "audio": {
            "format": {
                "type": audio_format.get("type", "audio/pcm"),
                "rate": audio_format.get("rate", 24000),
            },
            "output": {"voice": output_audio.get("voice", "marin")},
        },
        "store": False,
    }
    history = session.get("input")
    if isinstance(history, list):
        live_config["input"] = history
    delegation = session.get("delegation")
    if isinstance(delegation, dict):
        live_config["delegation"] = delegation
    return {"type": "session.start", "session": live_config}


async def _relay_openai_live_session(
    websocket: WebSocket,
    upstream: ClientConnection,
    *,
    user_id: str,
    workspace_id: str | None,
    session_id: str,
) -> None:
    stop = asyncio.Event()
    usage_state: dict[str, object] = {
        "seconds": 0.0,
        "session_id": session_id,
        "response_id": f"resp_{uuid4().hex}",
        "item_id": f"item_{uuid4().hex}",
    }
    tasks = {
        asyncio.create_task(_relay_openai_live_client(websocket, upstream, stop)),
        asyncio.create_task(
            _relay_openai_live_server(
                websocket, upstream, stop, usage_state, user_id, workspace_id
            )
        ),
    }
    done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    stop.set()
    for task in pending:
        task.cancel()
    await asyncio.gather(*pending, return_exceptions=True)
    _log_realtime_task_errors(done)


async def _relay_openai_live_client(
    websocket: WebSocket, upstream: ClientConnection, stop: asyncio.Event
) -> None:
    while not stop.is_set():
        raw = await websocket.receive_text()
        try:
            event = json.loads(raw)
        except json.JSONDecodeError:
            await websocket.send_json(
                _realtime_error("invalid_json", "Event must be JSON")
            )
            continue
        should_close = await _process_openai_live_client_event(
            event, raw, websocket=websocket, upstream=upstream, stop=stop
        )
        if should_close:
            return


async def _process_openai_live_client_event(
    event: object,
    raw: str,
    *,
    websocket: WebSocket,
    upstream: ClientConnection,
    stop: asyncio.Event,
) -> bool:
    event_type = event.get("type") if isinstance(event, dict) else None
    if event_type == "input_audio_buffer.append":
        audio = event.get("audio")
        if not isinstance(audio, str):
            await websocket.send_json(
                _realtime_error("invalid_request_error", "audio must be base64")
            )
            return False
        try:
            audio_bytes = base64.b64decode(audio, validate=True)
        except (ValueError, binascii.Error):
            await websocket.send_json(
                _realtime_error("invalid_request_error", "audio must be valid base64")
            )
            return False
        if len(audio_bytes) > _MAX_FILE_BYTES:
            await websocket.send_json(
                _realtime_error(
                    "request_too_large", "audio chunk exceeds the WebSocket limit"
                )
            )
            return False
        await upstream.send(
            json.dumps({"type": "session.input_audio.append", "audio": audio})
        )
    elif event_type == "input_audio_buffer.commit":
        await websocket.send_json({
            "event_id": f"event_{uuid4().hex}",
            "type": "input_audio_buffer.committed",
            "previous_item_id": None,
            "item_id": f"item_{uuid4().hex}",
        })
    elif event_type == "session.instructions.append":
        await upstream.send(raw)
    elif event_type == "session.close":
        await upstream.send(json.dumps({"type": "session.close"}))
        await stop.wait()
        return True
    elif event_type != "response.create":
        await websocket.send_json(
            _realtime_error(
                "invalid_request_error", f"Unsupported Live event: {event_type}"
            )
        )
    return False


async def _relay_openai_live_server(
    websocket: WebSocket,
    upstream: ClientConnection,
    stop: asyncio.Event,
    usage_state: dict[str, object],
    user_id: str,
    workspace_id: str | None,
) -> None:
    async for raw in upstream:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        try:
            event = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        await _meter_openai_live_session_usage(
            event, usage_state, user_id, workspace_id
        )
        translated = _translate_openai_live_session_event(event, usage_state)
        if translated is not None:
            await websocket.send_json(translated)
        if event.get("type") == "session.closed":
            stop.set()
            return


async def _meter_openai_live_session_usage(
    event: dict[str, object],
    state: dict[str, object],
    user_id: str,
    workspace_id: str | None,
) -> None:
    if event.get("type") not in {"session.usage.updated", "session.closed"}:
        return
    usage = event.get("usage")
    seconds = usage.get("seconds") if isinstance(usage, dict) else None
    previous = state.get("seconds", 0.0)
    if not isinstance(seconds, int | float) or not isinstance(previous, int | float):
        return
    delta = float(seconds) - float(previous)
    if delta <= 0:
        return
    amount = finance.estimate_transcribe_cost(
        minutes=delta / 60, provider="openai", model="gpt-live-1"
    )
    try:
        await finance.meter_cost(
            user_id,
            amount,
            meta_data={
                "service": "openai_compat_live_session",
                "provider": "openai",
                "model": "gpt-live-1",
                "audio_duration_seconds": delta,
                "upstream_usage": usage,
            },
            workspace_id=workspace_id,
            idempotency_key=(f"ai-toolkit:openai-live:{state['session_id']}:{seconds}"),
        )
        state["seconds"] = float(seconds)
    except Exception:
        logger.exception("Failed to meter OpenAI Live usage")


def _translate_openai_live_session_event(
    event: dict[str, object], state: dict[str, object]
) -> dict[str, object] | None:
    event_type = event.get("type")
    response_id = str(state["response_id"])
    item_id = str(state["item_id"])
    if event_type == "session.output_audio.delta":
        return {
            **event,
            "type": "response.output_audio.delta",
            "response_id": response_id,
            "item_id": item_id,
            "output_index": 0,
            "content_index": 0,
        }
    if event_type == "session.input_transcript.delta":
        return {
            **event,
            "type": "conversation.item.input_audio_transcription.delta",
            "item_id": item_id,
            "content_index": 0,
        }
    if event_type == "session.output_transcript.delta":
        return {
            **event,
            "type": "response.output_audio_transcript.delta",
            "response_id": response_id,
            "item_id": item_id,
            "output_index": 0,
            "content_index": 0,
        }
    if event_type == "session.closed":
        return {
            "event_id": f"event_{uuid4().hex}",
            "type": "response.done",
            "response": {
                "id": response_id,
                "status": "completed",
                "usage": event.get("usage"),
            },
        }
    if event_type == "error":
        error = event.get("error")
        error = error if isinstance(error, dict) else {}
        return _realtime_error(
            str(error.get("code", "upstream_error")),
            str(error.get("message", "Live session error")),
        )
    return event


async def _proxy_openai_realtime_session(
    websocket: WebSocket, requested_model: str
) -> None:
    from server.config import Settings

    if not Settings.openai_direct_api_key:
        await websocket.close(code=1011, reason="Realtime provider unavailable")
        return
    await websocket.accept()
    model_id = requested_model.split("/", 1)[1]
    try:
        await _run_openai_realtime_session_proxy(
            websocket, model_id, Settings.openai_direct_api_key
        )
    except (websockets.WebSocketException, OSError, TimeoutError) as exc:
        logger.warning("OpenAI Realtime session unavailable: %s", type(exc).__name__)
        if websocket.client_state.value == 1:
            await websocket.send_json(
                _realtime_error("upstream_error", "Realtime provider unavailable")
            )
    finally:
        await _close_websocket(websocket)


async def _run_openai_realtime_session_proxy(
    websocket: WebSocket, model_id: str, api_key: str
) -> None:
    async with websockets.connect(
        f"wss://api.openai.com/v1/realtime?model={model_id}",
        additional_headers={"Authorization": f"Bearer {api_key}"},
        open_timeout=15,
        close_timeout=5,
        max_size=10 * 1024 * 1024,
    ) as upstream:
        tasks = {
            asyncio.create_task(
                _relay_openai_realtime_session_events(websocket, upstream, model_id)
            ),
            asyncio.create_task(
                _relay_openai_server_events_passthrough(websocket, upstream)
            ),
        }
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        _log_realtime_task_errors(done)


async def _relay_openai_server_events_passthrough(
    websocket: WebSocket, upstream: ClientConnection
) -> None:
    async for message in upstream:
        if isinstance(message, bytes):
            await websocket.send_bytes(message)
        else:
            await websocket.send_text(message)


async def _relay_openai_realtime_session_events(
    websocket: WebSocket, upstream: ClientConnection, model_id: str
) -> None:
    while True:
        raw = await websocket.receive_text()
        try:
            event = json.loads(raw)
        except json.JSONDecodeError:
            await websocket.send_json(
                _realtime_error("invalid_json", "Event must be JSON")
            )
            continue
        await upstream.send(
            json.dumps(
                _prepare_openai_realtime_session_event(event, model_id),
                separators=(",", ":"),
            )
        )


def _prepare_openai_realtime_session_event(event: object, model_id: str) -> object:
    if isinstance(event, dict) and event.get("type") == "session.update":
        session = event.get("session")
        if not isinstance(session, dict):
            session = {}
            event["session"] = session
        session["type"] = "realtime"
        session["model"] = model_id
    return event


async def _proxy_soniox_realtime_speech(
    websocket: WebSocket, *, user_id: str, workspace_id: str | None
) -> None:
    from server.config import Settings

    rows = (await catalog_api.list_models()).get("data")
    available = isinstance(rows, list) and any(
        isinstance(row, dict)
        and row.get("id") == "soniox/tts-rt-v2"
        and "openai.realtime.speech" in row.get("realtime_protocols", [])
        for row in rows
    )
    if not available or not Settings.soniox_api_key:
        await websocket.close(code=4404, reason="Realtime model unavailable")
        return
    await websocket.accept()
    state: dict[str, object] = {
        "language": "en",
        "voice": "Adrian",
        "audio_format": "pcm_s16le",
        "sample_rate": 24000,
        "text": "",
    }
    session_id = f"sess_{uuid4().hex}"
    try:
        async with websockets.connect(
            "wss://tts-rt.soniox.com/tts-websocket",
            open_timeout=15,
            close_timeout=5,
            max_size=10 * 1024 * 1024,
        ) as upstream:
            await websocket.send_json({
                "event_id": f"event_{uuid4().hex}",
                "type": "session.created",
                "session": {
                    "id": session_id,
                    "object": "realtime.session",
                    "type": "realtime",
                    "model": "soniox/tts-rt-v2",
                    "output_modalities": ["audio"],
                },
            })
            while True:
                event = await websocket.receive_json()
                try:
                    await _dispatch_soniox_realtime_speech_event(
                        event,
                        websocket=websocket,
                        upstream=upstream,
                        state=state,
                        session_id=session_id,
                        user_id=user_id,
                        workspace_id=workspace_id,
                    )
                except BaseHTTPException as exc:
                    await websocket.send_json(
                        _realtime_error(str(exc.error_code), str(exc.detail))
                    )
    except WebSocketDisconnect:
        return
    except (websockets.WebSocketException, OSError, TimeoutError) as exc:
        logger.warning("Soniox Realtime TTS unavailable: %s", type(exc).__name__)
        if websocket.client_state.value == 1:
            await websocket.send_json(
                _realtime_error("upstream_error", "Realtime provider unavailable")
            )
    finally:
        await _close_websocket(websocket)


async def _proxy_soniox_realtime_transcription(
    websocket: WebSocket, *, user_id: str, workspace_id: str | None
) -> None:
    from server.config import Settings

    rows = (await catalog_api.list_models()).get("data")
    available = isinstance(rows, list) and any(
        isinstance(row, dict)
        and row.get("id") == "soniox/stt-rt-v5"
        and "openai.realtime.transcription" in row.get("realtime_protocols", [])
        for row in rows
    )
    if not available or not Settings.soniox_api_key:
        await websocket.close(code=4404, reason="Realtime model unavailable")
        return
    await websocket.accept()
    session_id = f"sess_{uuid4().hex}"
    await websocket.send_json({
        "event_id": f"event_{uuid4().hex}",
        "type": "session.created",
        "session": {
            "id": session_id,
            "object": "realtime.session",
            "type": "transcription",
            "model": "soniox/stt-rt-v5",
        },
    })
    try:
        await _run_soniox_realtime_transcription(
            websocket,
            Settings.soniox_api_key,
            Settings.soniox_ws_url,
            user_id,
            workspace_id,
            session_id,
        )
    except BaseHTTPException as exc:
        if websocket.client_state.value == 1:
            await websocket.send_json(
                _realtime_error(str(exc.error_code), str(exc.detail))
            )
    except (websockets.WebSocketException, OSError, TimeoutError) as exc:
        logger.warning("Soniox Realtime STT unavailable: %s", type(exc).__name__)
        if websocket.client_state.value == 1:
            await websocket.send_json(
                _realtime_error("upstream_error", "Realtime provider unavailable")
            )
    finally:
        await _close_websocket(websocket)


async def _run_soniox_realtime_transcription(
    websocket: WebSocket,
    api_key: str,
    url: str,
    user_id: str,
    workspace_id: str | None,
    session_id: str,
) -> None:
    from server.config import Settings

    async with websockets.connect(
        url,
        open_timeout=15,
        close_timeout=5,
        max_size=10 * 1024 * 1024,
    ) as upstream:
        first_event = await websocket.receive_json()
        config = _soniox_realtime_config(first_event, api_key, user_id)
        if config is None:
            await websocket.send_json(
                _realtime_error("invalid_request_error", "Send session.update first")
            )
            return
        estimate = finance.estimate_transcribe_cost(
            minutes=1 / 60, provider="soniox", model="stt-rt-v5"
        )
        await finance.check_quota_or_error(user_id, estimate, workspace_id=workspace_id)
        await upstream.send(json.dumps(config, separators=(",", ":")))
        await websocket.send_json({
            "event_id": f"event_{uuid4().hex}",
            "type": "session.updated",
            "session": {
                "id": session_id,
                "object": "realtime.session",
                "type": "transcription",
                "model": "soniox/stt-rt-v5",
            },
        })
        await _relay_soniox_realtime_events(
            websocket,
            upstream,
            user_id=user_id,
            workspace_id=workspace_id,
            session_id=session_id,
            max_bytes=Settings.soniox_rt_max_buffer_bytes,
        )


def _soniox_realtime_config(
    event: object, api_key: str, user_id: str
) -> dict[str, object] | None:
    if not isinstance(event, dict) or event.get("type") != "session.update":
        return None
    session = event.get("session")
    session = session if isinstance(session, dict) else {}
    audio = session.get("audio")
    audio = audio if isinstance(audio, dict) else {}
    input_audio = audio.get("input")
    input_audio = input_audio if isinstance(input_audio, dict) else {}
    format_config = input_audio.get("format")
    format_config = format_config if isinstance(format_config, dict) else {}
    input_type = format_config.get("type", "audio/pcm")
    soniox_format = {
        "audio/pcm": "pcm_s16le",
        "audio/wav": "wav",
        "audio/mp3": "mp3",
        "audio/ogg": "ogg",
        "audio/flac": "flac",
        "audio/webm": "webm",
        "audio/aac": "aac",
    }.get(str(input_type), "auto")
    config: dict[str, object] = {
        "api_key": api_key,
        "model": "stt-rt-v5",
        "audio_format": soniox_format,
        "num_channels": 1,
        "client_reference_id": f"openai-compat:{user_id}",
        "enable_endpoint_detection": True,
        "enable_language_identification": True,
        "enable_speaker_diarization": False,
    }
    sample_rate = format_config.get("rate")
    if isinstance(sample_rate, int) and sample_rate > 0:
        config["sample_rate"] = sample_rate
    transcription = input_audio.get("transcription")
    if isinstance(transcription, dict):
        language = transcription.get("language")
        languages = transcription.get("languages")
        if isinstance(language, str):
            config["language_hints"] = [language]
        elif isinstance(languages, list):
            config["language_hints"] = [
                value for value in languages if isinstance(value, str)
            ]
    return config


async def _relay_soniox_realtime_events(
    websocket: WebSocket,
    upstream: ClientConnection,
    *,
    user_id: str,
    workspace_id: str | None,
    session_id: str,
    max_bytes: int,
) -> None:
    stop = asyncio.Event()
    state: dict[str, object] = {
        "bytes": 0,
        "max_bytes": max_bytes,
        "transcript": [],
        "session_id": session_id,
        "finished": False,
    }
    tasks = {
        asyncio.create_task(
            _relay_openai_soniox_client_audio(websocket, upstream, stop, state)
        ),
        asyncio.create_task(
            _relay_soniox_transcript_events(
                websocket, upstream, stop, state, user_id, workspace_id
            )
        ),
    }
    done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    stop.set()
    for task in pending:
        task.cancel()
    await asyncio.gather(*pending, return_exceptions=True)
    _log_realtime_task_errors(done)


async def _relay_openai_soniox_client_audio(
    websocket: WebSocket,
    upstream: ClientConnection,
    stop: asyncio.Event,
    state: dict[str, object],
) -> None:
    while not stop.is_set():
        raw = await websocket.receive_text()
        try:
            event = json.loads(raw)
        except json.JSONDecodeError:
            await websocket.send_json(
                _realtime_error("invalid_json", "Event must be JSON")
            )
            continue
        await _process_openai_soniox_audio_event(
            event, websocket=websocket, upstream=upstream, stop=stop, state=state
        )


async def _process_openai_soniox_audio_event(
    event: object,
    *,
    websocket: WebSocket,
    upstream: ClientConnection,
    stop: asyncio.Event,
    state: dict[str, object],
) -> None:
    event_type = event.get("type") if isinstance(event, dict) else None
    if event_type == "input_audio_buffer.append":
        encoded = event.get("audio")
        if not isinstance(encoded, str):
            await websocket.send_json(
                _realtime_error("invalid_request_error", "audio must be base64")
            )
            return
        try:
            audio = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error):
            await websocket.send_json(
                _realtime_error("invalid_request_error", "audio must be valid base64")
            )
            return
        if int(state["bytes"]) + len(audio) > int(state["max_bytes"]):
            await websocket.send_json(
                _realtime_error(
                    "request_too_large", "Realtime audio exceeds the configured limit"
                )
            )
            return
        state["bytes"] = int(state["bytes"]) + len(audio)
        await upstream.send(audio)
    elif event_type == "input_audio_buffer.commit":
        if int(state["bytes"]) == 0:
            await websocket.send_json(
                _realtime_error("invalid_request_error", "Audio buffer is empty")
            )
            return
        await websocket.send_json({
            "event_id": f"event_{uuid4().hex}",
            "type": "input_audio_buffer.committed",
            "previous_item_id": None,
            "item_id": "item_soniox_1",
        })
        await upstream.send("")
    elif event_type == "input_audio_buffer.clear":
        await websocket.send_json(
            _realtime_error(
                "invalid_request_error",
                "Soniox streaming sessions cannot clear sent audio",
            )
        )
    else:
        await websocket.send_json(
            _realtime_error(
                "invalid_request_error", f"Unsupported Realtime event: {event_type}"
            )
        )


async def _relay_soniox_transcript_events(
    websocket: WebSocket,
    upstream: ClientConnection,
    stop: asyncio.Event,
    state: dict[str, object],
    user_id: str,
    workspace_id: str | None,
) -> None:
    from apps.transcribe.realtime import normalize_soniox_message

    async for raw in upstream:
        if stop.is_set():
            return
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        for event in normalize_soniox_message(payload):
            if event["type"] in {"partial", "final"}:
                await _send_soniox_transcript_delta(websocket, event, state)
            if event["type"] == "finished":
                await _finish_soniox_openai_transcription(
                    websocket,
                    event,
                    state,
                    user_id=user_id,
                    workspace_id=workspace_id,
                )
                stop.set()
                return
            if event["type"] == "error":
                await websocket.send_json(
                    _realtime_error(
                        "upstream_error",
                        str(event.get("detail", "Transcription failed")),
                    )
                )
                stop.set()
                return


async def _send_soniox_transcript_delta(
    websocket: WebSocket,
    event: dict[str, object],
    state: dict[str, object],
) -> None:
    text = str(event.get("text") or "")
    if event.get("type") == "final":
        transcript = state.get("transcript")
        if isinstance(transcript, list):
            transcript.append(text)
    await websocket.send_json({
        "event_id": f"event_{uuid4().hex}",
        "type": "conversation.item.input_audio_transcription.delta",
        "item_id": "item_soniox_1",
        "content_index": 0,
        "delta": text,
    })


async def _finish_soniox_openai_transcription(
    websocket: WebSocket,
    event: dict[str, object],
    state: dict[str, object],
    *,
    user_id: str,
    workspace_id: str | None,
) -> None:
    final_ms = event.get("final_audio_proc_ms")
    total_ms = event.get("total_audio_proc_ms")
    raw_duration = final_ms or total_ms or 1000
    duration = max(float(raw_duration), 1000.0) / 1000.0
    transcript = "".join(
        str(part) for part in state.get("transcript", []) if isinstance(part, str)
    )
    amount = finance.estimate_transcribe_cost(
        minutes=duration / 60, provider="soniox", model="stt-rt-v5"
    )
    try:
        await finance.meter_cost(
            user_id,
            amount,
            meta_data={
                "service": "openai_compat_realtime_transcriptions",
                "provider": "soniox",
                "model": "stt-rt-v5",
                "audio_duration_seconds": duration,
                "upstream_usage": {
                    "final_audio_proc_ms": final_ms,
                    "total_audio_proc_ms": total_ms,
                },
            },
            workspace_id=workspace_id,
            idempotency_key=f"ai-toolkit:soniox-realtime:{state['session_id']}",
        )
    except Exception:
        logger.exception("Failed to meter Soniox Realtime transcription")
    await websocket.send_json({
        "event_id": f"event_{uuid4().hex}",
        "type": "conversation.item.input_audio_transcription.completed",
        "item_id": "item_soniox_1",
        "content_index": 0,
        "transcript": transcript,
    })


async def _dispatch_soniox_realtime_speech_event(
    event: object,
    *,
    websocket: WebSocket,
    upstream: ClientConnection,
    state: dict[str, object],
    session_id: str,
    user_id: str,
    workspace_id: str | None,
) -> None:
    if not isinstance(event, dict):
        raise openai_error(400, "invalid_request_error", "Event must be an object")
    event_type = event.get("type")
    if event_type == "session.update":
        _update_soniox_speech_session(event, state)
        await websocket.send_json({
            "event_id": f"event_{uuid4().hex}",
            "type": "session.updated",
            "session": {
                "id": session_id,
                "type": "realtime",
                "model": "soniox/tts-rt-v2",
            },
        })
    elif event_type == "conversation.item.create":
        state["text"] = _realtime_input_text(event)
    elif event_type == "response.create":
        await _generate_soniox_realtime_speech(
            websocket,
            upstream,
            state,
            user_id=user_id,
            workspace_id=workspace_id,
        )
    elif event_type == "response.cancel":
        await websocket.send_json({
            "event_id": f"event_{uuid4().hex}",
            "type": "response.cancelled",
        })
    else:
        await websocket.send_json(
            _realtime_error(
                "invalid_request_error", f"Unsupported Realtime event: {event_type}"
            )
        )


def _update_soniox_speech_session(
    event: dict[str, object], state: dict[str, object]
) -> None:
    session = event.get("session")
    if not isinstance(session, dict):
        return
    audio = session.get("audio")
    output = audio.get("output") if isinstance(audio, dict) else None
    if isinstance(output, dict):
        voice = output.get("voice")
        audio_format = output.get("format")
        if isinstance(voice, str):
            state["voice"] = voice
        if isinstance(audio_format, dict):
            format_type = audio_format.get("type")
            if format_type == "audio/pcm":
                state["audio_format"] = "pcm_s16le"
            elif isinstance(format_type, str) and format_type in {
                "audio/wav",
                "audio/mp3",
                "audio/opus",
                "audio/aac",
            }:
                state["audio_format"] = format_type.removeprefix("audio/")
    language = session.get("language")
    if isinstance(language, str):
        state["language"] = language


def _realtime_input_text(event: dict[str, object]) -> str:
    item = event.get("item")
    content = item.get("content") if isinstance(item, dict) else None
    if not isinstance(content, list):
        raise openai_error(400, "invalid_request_error", "Text content is required")
    parts = [
        block.get("text")
        for block in content
        if isinstance(block, dict)
        and block.get("type") in {"input_text", "text"}
        and isinstance(block.get("text"), str)
    ]
    text = "".join(parts)
    if not text.strip():
        raise openai_error(400, "invalid_request_error", "Text content is required")
    return text


async def _generate_soniox_realtime_speech(
    websocket: WebSocket,
    upstream: ClientConnection,
    state: dict[str, object],
    *,
    user_id: str,
    workspace_id: str | None,
) -> None:
    from server.config import Settings

    text = state.get("text")
    if not isinstance(text, str) or not text.strip():
        raise openai_error(400, "invalid_request_error", "Create a text item first")
    amount = finance.estimate_speech_cost(
        chars=len(text), provider="soniox", model="tts-rt-v2"
    )
    await finance.check_quota_or_error(user_id, amount, workspace_id=workspace_id)
    response_id = f"resp_{uuid4().hex}"
    item_id = f"item_{uuid4().hex}"
    stream_id = f"stream_{uuid4().hex}"
    await websocket.send_json({
        "event_id": f"event_{uuid4().hex}",
        "type": "response.created",
        "response": {"id": response_id, "status": "in_progress"},
    })
    await upstream.send(
        json.dumps({
            "api_key": Settings.soniox_api_key,
            "model": "tts-rt-v2",
            "language": state["language"],
            "voice": state["voice"],
            "audio_format": state["audio_format"],
            "sample_rate": state["sample_rate"],
            "stream_id": stream_id,
            "client_reference_id": user_id,
        })
    )
    await upstream.send(
        json.dumps({"text": text, "text_end": False, "stream_id": stream_id})
    )
    await upstream.send(
        json.dumps({"text": "", "text_end": True, "stream_id": stream_id})
    )
    audio_emitted = False
    while True:
        message = await upstream.recv()
        if isinstance(message, bytes):
            message = message.decode("utf-8")
        result = json.loads(message)
        if not isinstance(result, dict):
            continue
        if result.get("error_code"):
            await websocket.send_json(
                _realtime_error(
                    "upstream_error", str(result.get("error_message", "TTS failed"))
                )
            )
            return
        audio = result.get("audio")
        if isinstance(audio, str) and audio:
            audio_emitted = True
            await websocket.send_json({
                "event_id": f"event_{uuid4().hex}",
                "type": "response.output_audio.delta",
                "response_id": response_id,
                "item_id": item_id,
                "output_index": 0,
                "content_index": 0,
                "delta": audio,
            })
        if result.get("terminated"):
            break
    if audio_emitted:
        try:
            await finance.meter_cost(
                user_id,
                amount,
                meta_data={
                    "service": "openai_compat_realtime_speech",
                    "provider": "soniox",
                    "model": "tts-rt-v2",
                    "chars": len(text),
                },
                workspace_id=workspace_id,
            )
        except Exception:
            logger.exception("Failed to meter Soniox Realtime TTS usage")
    await websocket.send_json({
        "event_id": f"event_{uuid4().hex}",
        "type": "response.output_audio.done",
        "response_id": response_id,
        "item_id": item_id,
        "output_index": 0,
        "content_index": 0,
    })
    await websocket.send_json({
        "event_id": f"event_{uuid4().hex}",
        "type": "response.done",
        "response": {"id": response_id, "status": "completed"},
    })
    state["text"] = ""


async def _run_openai_realtime_proxy(
    websocket: WebSocket,
    requested_model: str,
    api_key: str,
    user_id: str,
    workspace_id: str | None,
) -> None:
    async with websockets.connect(
        "wss://api.openai.com/v1/realtime?intent=transcription",
        additional_headers={"Authorization": f"Bearer {api_key}"},
        open_timeout=15,
        close_timeout=5,
        max_size=10 * 1024 * 1024,
    ) as upstream:
        usage_state: dict[str, object] = {
            "audio_bytes": 0,
            "sample_rate": 24000,
            "pending_seconds": [],
            "item_seconds": {},
        }
        tasks = {
            asyncio.create_task(
                _relay_openai_client_events(
                    websocket,
                    upstream,
                    requested_model,
                    usage_state,
                    user_id,
                    workspace_id,
                )
            ),
            asyncio.create_task(
                _relay_openai_server_events(
                    websocket,
                    upstream,
                    requested_model,
                    usage_state,
                    user_id,
                    workspace_id,
                )
            ),
        }
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        _log_realtime_task_errors(done)


async def _relay_openai_client_events(
    websocket: WebSocket,
    upstream: ClientConnection,
    requested_model: str,
    usage_state: dict[str, object],
    user_id: str,
    workspace_id: str | None,
) -> None:
    while True:
        raw = await websocket.receive_text()
        try:
            event = json.loads(raw)
        except json.JSONDecodeError:
            await websocket.send_json(
                _realtime_error("invalid_json", "Event must be JSON")
            )
            continue
        try:
            await _track_openai_client_audio(
                event,
                requested_model=requested_model,
                usage_state=usage_state,
                user_id=user_id,
                workspace_id=workspace_id,
            )
        except BaseHTTPException as exc:
            await websocket.send_json(
                _realtime_error(str(exc.error_code), str(exc.detail))
            )
            continue
        event = _prepare_openai_realtime_event(event, requested_model)
        await upstream.send(json.dumps(event, separators=(",", ":")))


async def _relay_openai_server_events(
    websocket: WebSocket,
    upstream: ClientConnection,
    requested_model: str,
    usage_state: dict[str, object],
    user_id: str,
    workspace_id: str | None,
) -> None:
    async for message in upstream:
        if isinstance(message, bytes):
            await websocket.send_bytes(message)
        else:
            await _track_openai_server_usage(
                message,
                requested_model=requested_model,
                usage_state=usage_state,
                user_id=user_id,
                workspace_id=workspace_id,
            )
            await websocket.send_text(message)


async def _track_openai_client_audio(
    event: object,
    *,
    requested_model: str,
    usage_state: dict[str, object],
    user_id: str,
    workspace_id: str | None,
) -> None:
    if not isinstance(event, dict):
        return
    event_type = event.get("type")
    if event_type == "session.update":
        _update_openai_audio_rate(event, usage_state)
    elif event_type == "input_audio_buffer.append":
        encoded = event.get("audio")
        if isinstance(encoded, str):
            try:
                chunk = base64.b64decode(encoded, validate=True)
            except (ValueError, binascii.Error):
                return
            usage_state["audio_bytes"] = int(usage_state["audio_bytes"]) + len(chunk)
    elif event_type == "input_audio_buffer.clear":
        usage_state["audio_bytes"] = 0
    elif event_type == "input_audio_buffer.commit":
        rate = max(int(usage_state["sample_rate"]), 1)
        duration = int(usage_state["audio_bytes"]) / (rate * 2)
        if duration <= 0:
            return
        model = requested_model.split("/", 1)[1]
        estimate = finance.estimate_transcribe_cost(
            minutes=max(duration / 60, 1 / 60), provider="openai", model=model
        )
        await finance.check_quota_or_error(user_id, estimate, workspace_id=workspace_id)
        pending = usage_state["pending_seconds"]
        if isinstance(pending, list):
            pending.append(duration)
        usage_state["audio_bytes"] = 0


def _update_openai_audio_rate(
    event: dict[str, object], usage_state: dict[str, object]
) -> None:
    session = event.get("session")
    audio = session.get("audio") if isinstance(session, dict) else None
    input_audio = audio.get("input") if isinstance(audio, dict) else None
    format_config = input_audio.get("format") if isinstance(input_audio, dict) else None
    if not isinstance(format_config, dict):
        return
    sample_rate = format_config.get("rate")
    if isinstance(sample_rate, int) and sample_rate > 0:
        usage_state["sample_rate"] = sample_rate


async def _track_openai_server_usage(
    message: str,
    *,
    requested_model: str,
    usage_state: dict[str, object],
    user_id: str,
    workspace_id: str | None,
) -> None:
    try:
        event = json.loads(message)
    except json.JSONDecodeError:
        return
    if not isinstance(event, dict):
        return
    event_type = event.get("type")
    if event_type == "input_audio_buffer.committed":
        pending = usage_state["pending_seconds"]
        item_seconds = usage_state["item_seconds"]
        if isinstance(pending, list) and pending and isinstance(item_seconds, dict):
            item_id = event.get("item_id")
            if isinstance(item_id, str):
                item_seconds[item_id] = pending.pop(0)
    elif event_type == "conversation.item.input_audio_transcription.completed":
        item_seconds = usage_state["item_seconds"]
        item_id = event.get("item_id")
        if isinstance(item_seconds, dict) and isinstance(item_id, str):
            duration = item_seconds.pop(item_id, None)
            if isinstance(duration, float):
                model = requested_model.split("/", 1)[1]
                amount = finance.estimate_transcribe_cost(
                    minutes=max(duration / 60, 1 / 60),
                    provider="openai",
                    model=model,
                )
                try:
                    await finance.meter_cost(
                        user_id,
                        amount,
                        meta_data={
                            "service": "openai_compat_realtime_transcriptions",
                            "provider": "openai",
                            "model": model,
                            "audio_duration_seconds": duration,
                            "upstream_usage": event.get("usage"),
                        },
                        workspace_id=workspace_id,
                    )
                except Exception:
                    logger.exception("Failed to meter OpenAI Realtime transcription")


def _log_realtime_task_errors(tasks: set[asyncio.Task[None]]) -> None:
    for task in tasks:
        exception = task.exception()
        if exception is not None and not isinstance(
            exception, (WebSocketDisconnect, websockets.ConnectionClosed)
        ):
            logger.info("OpenAI Realtime proxy ended: %s", type(exception).__name__)


def _prepare_openai_realtime_event(event: object, requested_model: str) -> object:
    if not isinstance(event, dict) or event.get("type") != "session.update":
        return event
    session = event.get("session")
    if not isinstance(session, dict):
        session = {}
        event["session"] = session
    session["type"] = "transcription"
    audio = session.get("audio")
    if not isinstance(audio, dict):
        audio = {}
        session["audio"] = audio
    input_audio = audio.get("input")
    if not isinstance(input_audio, dict):
        input_audio = {}
        audio["input"] = input_audio
    transcription = input_audio.get("transcription")
    if not isinstance(transcription, dict):
        transcription = {}
        input_audio["transcription"] = transcription
    transcription["model"] = requested_model.split("/", 1)[1]
    return event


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
            event,
            websocket=websocket,
            session=session,
            session_id=session_id,
            requested_model=requested_model,
        )
    elif event_type == "input_audio_buffer.append":
        _append_realtime_audio(event, audio_buffer)
    elif event_type == "input_audio_buffer.clear":
        audio_buffer.clear()
        await websocket.send_json({
            "event_id": f"event_{uuid4().hex}",
            "type": "input_audio_buffer.cleared",
        })
    elif event_type == "input_audio_buffer.commit":
        await _commit_realtime_audio(
            websocket, session, audio_buffer, user_id=user_id, workspace_id=workspace_id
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
            400,
            "invalid_request_error",
            "This Realtime endpoint supports transcription sessions",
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
        "event_id": f"event_{uuid4().hex}",
        "type": "session.updated",
        "session": {
            "id": session_id,
            "object": "realtime.session",
            "type": "transcription",
            "model": model,
        },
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
        "event_id": f"event_{uuid4().hex}",
        "type": "input_audio_buffer.committed",
        "previous_item_id": None,
        "item_id": item_id,
    })
    transcription = input_config.get("transcription")
    transcription = transcription if isinstance(transcription, dict) else {}
    language = transcription.get("language")
    languages = transcription.get("languages")
    if not isinstance(language, str) and isinstance(languages, list):
        language = next((value for value in languages if isinstance(value, str)), None)
    result = await audio_api.create_transcription(
        file_content,
        filename=filename,
        user_id=user_id,
        model=model,
        language=language if isinstance(language, str) else None,
        workspace_id=workspace_id,
    )
    transcript = str(result.get("text", ""))
    await websocket.send_json({
        "event_id": f"event_{uuid4().hex}",
        "type": "conversation.item.input_audio_transcription.delta",
        "item_id": item_id,
        "content_index": 0,
        "delta": transcript,
    })
    await websocket.send_json({
        "event_id": f"event_{uuid4().hex}",
        "type": "conversation.item.input_audio_transcription.completed",
        "item_id": item_id,
        "content_index": 0,
        "transcript": transcript,
    })
