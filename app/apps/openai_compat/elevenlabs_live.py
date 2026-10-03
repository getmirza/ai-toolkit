"""OpenAI Realtime adapter for ElevenLabs Scribe transcription."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
from typing import TypedDict
from urllib.parse import urlencode
from uuid import uuid4

import websockets
from fastapi import WebSocket, WebSocketDisconnect
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from websockets.asyncio.client import ClientConnection

from server.config import Settings
from utils.billing import finance

from .services import openai_error

logger = logging.getLogger(__name__)


class _RealtimeState(TypedDict):
    bytes: int
    seconds: float
    rate: int
    item_id: str | None


def _event(kind: str, **fields: object) -> dict[str, object]:
    return {"event_id": f"event_{uuid4().hex}", "type": kind, **fields}


async def proxy_realtime(
    websocket: WebSocket,
    *,
    requested_model: str,
    user_id: str,
    workspace_id: str | None,
) -> None:
    """Translate OpenAI Realtime events to the ElevenLabs Scribe protocol."""
    key = Settings.elevenlabs_api_key
    if not key:
        await websocket.close(code=1011, reason="Provider unavailable")
        return
    await websocket.accept()
    await _run_session(websocket, key, requested_model, user_id, workspace_id)


async def _run_session(
    websocket: WebSocket,
    key: str,
    requested_model: str,
    user_id: str,
    workspace_id: str | None,
) -> None:
    session_id = f"sess_{uuid4().hex}"
    await websocket.send_json(
        _event(
            "session.created",
            session={
                "id": session_id,
                "object": "realtime.session",
                "type": "transcription",
                "model": requested_model,
            },
        )
    )
    try:
        initial = await websocket.receive_json()
        rate, language = _config(initial)
        params = {
            "model_id": "scribe_v2_realtime",
            "audio_format": f"pcm_{rate}",
            "sample_rate": str(rate),
            "commit_strategy": "manual",
        }
        if language:
            params["language_code"] = language
        async with websockets.connect(
            f"wss://api.elevenlabs.io/v1/speech-to-text/realtime?{urlencode(params)}",
            additional_headers={"xi-api-key": key},
            open_timeout=15,
            close_timeout=4,
        ) as upstream:
            ready = json.loads(await asyncio.wait_for(upstream.recv(), timeout=15))
            if (
                not isinstance(ready, dict)
                or ready.get("message_type") != "session_started"
            ):
                await websocket.send_json(
                    _event(
                        "error",
                        error={
                            "type": "upstream_error",
                            "message": "Realtime setup failed",
                        },
                    )
                )
                return
            await websocket.send_json(
                _event(
                    "session.updated",
                    session={
                        "id": session_id,
                        "object": "realtime.session",
                        "type": "transcription",
                        "model": requested_model,
                        "audio": {
                            "input": {"format": {"type": "audio/pcm", "rate": rate}}
                        },
                    },
                )
            )
            state: _RealtimeState = {
                "bytes": 0,
                "seconds": 0.0,
                "rate": rate,
                "item_id": None,
            }
            await _relay(websocket, upstream, state, user_id, workspace_id, session_id)
    except WebSocketDisconnect:
        return
    except BaseHTTPException as exc:
        if websocket.client_state.value == 1:
            await websocket.send_json(
                _event(
                    "error",
                    error={
                        "type": str(exc.error_code),
                        "message": str(exc.detail),
                    },
                )
            )
    except (websockets.WebSocketException, OSError, TimeoutError):
        if websocket.client_state.value == 1:
            await websocket.send_json(
                _event(
                    "error",
                    error={
                        "type": "upstream_error",
                        "message": "Realtime provider unavailable",
                    },
                )
            )
    finally:
        if websocket.client_state.value == 1:
            try:
                await websocket.close()
            except WebSocketDisconnect:
                return


def _config(event: object) -> tuple[int, str | None]:
    if not isinstance(event, dict) or event.get("type") != "session.update":
        raise openai_error(400, "invalid_request_error", "Send session.update first")
    session = event.get("session")
    audio = session.get("audio") if isinstance(session, dict) else None
    input_audio = audio.get("input") if isinstance(audio, dict) else None
    fmt = input_audio.get("format") if isinstance(input_audio, dict) else None
    fmt = fmt if isinstance(fmt, dict) else {}
    rate = fmt.get("rate", 16000)
    if fmt.get("type", "audio/pcm") != "audio/pcm" or rate not in {
        8000,
        16000,
        22050,
        24000,
        44100,
        48000,
    }:
        raise openai_error(400, "invalid_request_error", "Unsupported PCM sample rate")
    transcription = (
        input_audio.get("transcription") if isinstance(input_audio, dict) else None
    )
    language = (
        transcription.get("language") if isinstance(transcription, dict) else None
    )
    if not isinstance(rate, int):
        raise openai_error(400, "invalid_request_error", "Unsupported PCM sample rate")
    return rate, language if isinstance(language, str) else None


async def _relay(
    websocket: WebSocket,
    upstream: ClientConnection,
    state: _RealtimeState,
    user_id: str,
    workspace_id: str | None,
    session_id: str,
) -> None:
    tasks = {
        asyncio.create_task(_send(websocket, upstream, state, user_id, workspace_id)),
        asyncio.create_task(
            _receive(websocket, upstream, state, user_id, workspace_id, session_id)
        ),
    }
    done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    for task in pending:
        task.cancel()
    await asyncio.gather(*pending, return_exceptions=True)
    for task in done:
        if not task.cancelled():
            error = task.exception()
            if error and not isinstance(
                error, (WebSocketDisconnect, websockets.ConnectionClosed)
            ):
                logger.warning(
                    "ElevenLabs Realtime relay failed error=%s", type(error).__name__
                )


async def _send(
    websocket: WebSocket,
    upstream: ClientConnection,
    state: _RealtimeState,
    user_id: str,
    workspace_id: str | None,
) -> None:
    while True:
        event = await websocket.receive_json()
        if not isinstance(event, dict):
            continue
        match event.get("type"):
            case "input_audio_buffer.append":
                await _append(websocket, upstream, event, state)
            case "input_audio_buffer.commit":
                await _commit(websocket, upstream, state, user_id, workspace_id)
            case "response.cancel":
                continue
            case _:
                await websocket.send_json(
                    _event(
                        "error",
                        error={
                            "type": "invalid_request_error",
                            "message": f"Unsupported event: {event.get('type')}",
                        },
                    )
                )


async def _append(
    websocket: WebSocket,
    upstream: ClientConnection,
    event: dict[str, object],
    state: _RealtimeState,
) -> None:
    audio = event.get("audio")
    if not isinstance(audio, str):
        await websocket.send_json(
            _event(
                "error",
                error={
                    "type": "invalid_request_error",
                    "message": "audio must be base64",
                },
            )
        )
        return
    try:
        content = base64.b64decode(audio, validate=True)
    except (ValueError, binascii.Error):
        await websocket.send_json(
            _event(
                "error",
                error={
                    "type": "invalid_request_error",
                    "message": "audio must be base64",
                },
            )
        )
        return
    state["bytes"] = int(state["bytes"]) + len(content)
    if state["item_id"] is None:
        state["item_id"] = f"item_{uuid4().hex}"
    await upstream.send(
        json.dumps({"message_type": "input_audio_chunk", "audio_base_64": audio})
    )


async def _commit(
    websocket: WebSocket,
    upstream: ClientConnection,
    state: _RealtimeState,
    user_id: str,
    workspace_id: str | None,
) -> None:
    size = int(state["bytes"])
    if size <= 0:
        await websocket.send_json(
            _event(
                "error",
                error={
                    "type": "invalid_request_error",
                    "message": "Audio buffer is empty",
                },
            )
        )
        return
    seconds = size / (int(state["rate"]) * 2)
    estimate = finance.estimate_transcribe_cost(
        minutes=max(seconds / 60, 1 / 60),
        provider="elevenlabs",
        model="scribe_v2_realtime",
    )
    try:
        await finance.check_quota_or_error(user_id, estimate, workspace_id=workspace_id)
    except BaseHTTPException as exc:
        await websocket.send_json(
            _event(
                "error", error={"type": str(exc.error_code), "message": str(exc.detail)}
            )
        )
        return
    state["seconds"] = float(state["seconds"]) + seconds
    state["bytes"] = 0
    await upstream.send(
        json.dumps({
            "message_type": "input_audio_chunk",
            "audio_base_64": "",
            "commit": True,
        })
    )


async def _receive(
    websocket: WebSocket,
    upstream: ClientConnection,
    state: _RealtimeState,
    user_id: str,
    workspace_id: str | None,
    session_id: str,
) -> None:
    async for raw in upstream:
        message: object = json.loads(raw)
        if not isinstance(message, dict):
            continue
        kind, text = message.get("message_type"), message.get("text")
        if kind == "partial_transcript" and isinstance(text, str):
            item_id = state.get("item_id") or session_id
            await websocket.send_json(
                _event(
                    "conversation.item.input_audio_transcription.delta",
                    item_id=item_id,
                    content_index=0,
                    delta=text,
                )
            )
        elif kind in {"committed_transcript", "edited_transcript"} and isinstance(
            text, str
        ):
            item_id = state.get("item_id") or session_id
            await websocket.send_json(
                _event(
                    "conversation.item.input_audio_transcription.completed",
                    item_id=item_id,
                    content_index=0,
                    transcript=text,
                )
            )
            seconds = float(state["seconds"])
            if seconds:
                amount = finance.estimate_transcribe_cost(
                    minutes=max(seconds / 60, 1 / 60),
                    provider="elevenlabs",
                    model="scribe_v2_realtime",
                )
                try:
                    await finance.meter_cost(
                        user_id,
                        amount,
                        meta_data={
                            "service": "openai_compat_realtime_transcriptions",
                            "provider": "elevenlabs",
                            "model": "scribe_v2_realtime",
                            "audio_duration_seconds": seconds,
                            "transcript_characters": len(text),
                        },
                        workspace_id=workspace_id,
                        idempotency_key=f"ai-toolkit:elevenlabs-live:{session_id}:{uuid4().hex}",
                    )
                except Exception:
                    logger.exception("Failed to meter ElevenLabs Realtime usage")
                state["seconds"] = 0.0
                state["item_id"] = None
        elif kind in {"error", "rate_limited"}:
            await websocket.send_json(
                _event(
                    "error",
                    error={
                        "type": "upstream_error",
                        "message": "Realtime transcription failed",
                    },
                )
            )
