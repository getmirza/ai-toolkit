"""Discover Gemini Live models and expose them through OpenAI Realtime."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import time
from typing import TypedDict
from urllib.parse import quote
from uuid import uuid4

import websockets
from fastapi import WebSocket, WebSocketDisconnect
from websockets.asyncio.client import ClientConnection

from server.config import Settings
from utils.billing import finance

logger = logging.getLogger(__name__)

_CACHE_SECONDS = 900.0


class _GeminiLiveState(TypedDict):
    audio_bytes: int
    sample_rate: int
    text: str
    transcript: str
    response_id: str | None
    item_id: str | None
    turn: int
    pending_transcribe_seconds: float
    transcription_only: bool
    session_id: str
    upstream_usage: dict[str, object] | None


_live_cache: tuple[float, str, list[dict[str, object]]] | None = None
_LIVE_MODELS = (
    ("gemini-3.8-live", ("transcription", "speech"), ("AUDIO",)),
    (
        "gemini-3.8-live-extended-thinking",
        ("transcription", "speech"),
        ("AUDIO",),
    ),
    (
        "gemini-3.1-flash-live-preview",
        ("transcription", "speech"),
        ("AUDIO",),
    ),
    (
        "gemini-2.5-flash-native-audio-preview-12-2025",
        ("transcription", "speech"),
        ("AUDIO",),
    ),
    ("gemini-3.5-transcribe-live", ("transcription",), ("TEXT",)),
)
_OPENAI_VOICE_ALIASES = {
    "alloy": "Zephyr",
    "ash": "Charon",
    "ballad": "Aoede",
    "coral": "Kore",
    "echo": "Puck",
    "fable": "Fenrir",
    "onyx": "Orus",
    "nova": "Autonoe",
    "shimmer": "Leda",
    "sage": "Achernar",
    "verse": "Sulafat",
}
_SUPPORTED_VOICES = [
    "Zephyr",
    "Puck",
    "Charon",
    "Kore",
    "Fenrir",
    "Leda",
    "Orus",
    "Aoede",
    "Callirrhoe",
    "Autonoe",
    "Enceladus",
    "Iapetus",
    "Umbriel",
    "Algieba",
    "Despina",
    "Erinome",
    "Algenib",
    "Rasalgethi",
    "Laomedeia",
    "Achernar",
    "Alnilam",
    "Schedar",
    "Gacrux",
    "Pulcherrima",
    "Achird",
    "Zubenelgenubi",
    "Vindemiatrix",
    "Sadachbia",
    "Sadaltager",
    "Sulafat",
]


def _catalog_model(model_id: str, capabilities: tuple[str, ...]) -> dict[str, object]:
    transcription_only = capabilities == ("transcription",)
    return {
        "id": f"gemini/{model_id}",
        "object": "model",
        "created": 0,
        "owned_by": "gemini",
        "name": model_id,
        "capabilities": list(capabilities),
        "request_fields": (
            ["session.update", "input_audio_buffer.append", "input_audio_buffer.commit"]
            if transcription_only
            else [
                "session.update",
                "conversation.item.create",
                "response.create",
                "input_audio_buffer.append",
                "input_audio_buffer.commit",
            ]
        ),
        "input_modalities": ["audio"] if transcription_only else ["text", "audio"],
        "output_modalities": ["text"] if transcription_only else ["text", "audio"],
        "supported_voices": [] if transcription_only else _SUPPORTED_VOICES,
        "supported_input_audio_formats": ["pcm_s16le@16000Hz"],
        "supported_output_audio_formats": ["pcm_s16le@24000Hz"],
        "endpoints": ["/openai/v1/realtime"],
        "transports": ["realtime"],
        "websocket_protocols": [],
        "websocket_modes": [],
        "websocket_path": None,
        "realtime_protocols": [
            "google.live.transcription" if transcription_only else "google.live.session"
        ],
    }


async def _probe_model(
    api_key: str,
    model_id: str,
    capabilities: tuple[str, ...],
    modalities: tuple[str, ...],
) -> dict[str, object] | None:
    url = (
        "wss://generativelanguage.googleapis.com/ws/"
        "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
        f"?key={quote(api_key, safe='')}"
    )
    generation_config: dict[str, object] = {"responseModalities": list(modalities)}
    config: dict[str, object] = {
        "model": f"models/{model_id}",
        "generationConfig": generation_config,
    }
    if model_id == "gemini-3.8-live-extended-thinking":
        generation_config["thinkingConfig"] = {"thinkingLevel": "LOW"}
    try:
        async with websockets.connect(
            url, open_timeout=8, close_timeout=2, max_size=1024 * 1024
        ) as upstream:
            await upstream.send(json.dumps({"setup": config}, separators=(",", ":")))
            response = json.loads(await asyncio.wait_for(upstream.recv(), timeout=8))
            if isinstance(response, dict) and "setupComplete" in response:
                return _catalog_model(model_id, capabilities)
    except (OSError, TimeoutError, ValueError, websockets.WebSocketException):
        return None
    return None


async def discover_models(api_key: str | None) -> list[dict[str, object]]:
    """Return models that complete an authenticated Gemini Live setup probe."""
    global _live_cache
    if not api_key:
        return []
    import hashlib

    key_digest = hashlib.sha256(api_key.encode()).hexdigest()
    if (
        _live_cache is not None
        and _live_cache[0] > time.monotonic()
        and _live_cache[1] == key_digest
    ):
        return _live_cache[2]
    results = await asyncio.gather(
        *(
            _probe_model(api_key, model_id, capabilities, modalities)
            for model_id, capabilities, modalities in _LIVE_MODELS
        )
    )
    models = [model for model in results if model is not None]
    _live_cache = (time.monotonic() + _CACHE_SECONDS, key_digest, models)
    return models


def _setup_config(
    event: object, model_id: str, transcription_only: bool
) -> tuple[dict[str, object] | None, int, str | None]:
    if not isinstance(event, dict) or event.get("type") != "session.update":
        return None, 16000, None
    session, audio_input, format_config = _session_audio_config(event)
    sample_rate, input_error = _input_sample_rate(format_config)
    if input_error:
        return None, 16000, input_error
    if not _valid_output_format(session):
        return None, 16000, "Gemini Live requires 24 kHz PCM output"
    output_modalities = _output_modalities(session, transcription_only)
    generation: dict[str, object] = {"responseModalities": output_modalities}
    requested_voice = _requested_voice(session)
    voice = _provider_voice(requested_voice)
    if requested_voice and voice is None:
        return None, sample_rate, "Unsupported voice; use a voice from supported_voices"
    voice = voice or "Zephyr"
    if voice and "AUDIO" in output_modalities:
        generation["speechConfig"] = {
            "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}
        }
    config: dict[str, object] = {
        "model": f"models/{model_id}",
        "generationConfig": generation,
        "inputAudioTranscription": {},
    }
    if "AUDIO" in output_modalities:
        config["outputAudioTranscription"] = {}
    instructions = session.get("instructions")
    if isinstance(instructions, str) and instructions:
        config["systemInstruction"] = {"parts": [{"text": instructions}]}
    transcription = audio_input.get("transcription")
    language = (
        transcription.get("language") if isinstance(transcription, dict) else None
    )
    if isinstance(language, str):
        config["inputAudioTranscription"] = {"languageCodes": [language]}
    if model_id == "gemini-3.8-live-extended-thinking":
        generation["thinkingConfig"] = {"thinkingLevel": "LOW"}
    return config, sample_rate, None


def _input_sample_rate(
    format_config: dict[str, object],
) -> tuple[int, str | None]:
    if format_config.get("type", "audio/pcm") != "audio/pcm":
        return 16000, "Gemini Live accepts audio/pcm input"
    sample_rate = format_config.get("rate", 16000)
    if sample_rate != 16000:
        return 16000, "Gemini Live requires 16 kHz PCM input"
    return 16000, None


def _valid_output_format(session: dict[str, object]) -> bool:
    audio = session.get("audio")
    audio = audio if isinstance(audio, dict) else {}
    output = audio.get("output")
    output = output if isinstance(output, dict) else {}
    output_format = output.get("format")
    output_format = output_format if isinstance(output_format, dict) else {}
    return (
        output_format.get("type", "audio/pcm") == "audio/pcm"
        and output_format.get("rate", 24000) == 24000
    )


def _output_modalities(
    session: dict[str, object], transcription_only: bool
) -> list[str]:
    if transcription_only or session.get("type") == "transcription":
        return ["TEXT"]
    return ["AUDIO"]


def _requested_voice(session: dict[str, object]) -> str | None:
    audio = session.get("audio")
    audio = audio if isinstance(audio, dict) else {}
    output = audio.get("output")
    if not isinstance(output, dict):
        return None
    voice = output.get("voice")
    return voice if isinstance(voice, str) else None


def _provider_voice(voice: str | None) -> str | None:
    if voice is None:
        return None
    if voice in _SUPPORTED_VOICES:
        return voice
    return _OPENAI_VOICE_ALIASES.get(voice.lower())


def _session_audio_config(
    event: dict[str, object],
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    session = event.get("session")
    session = session if isinstance(session, dict) else {}
    audio = session.get("audio")
    audio = audio if isinstance(audio, dict) else {}
    audio_input = audio.get("input")
    audio_input = audio_input if isinstance(audio_input, dict) else {}
    format_config = audio_input.get("format")
    format_config = format_config if isinstance(format_config, dict) else {}
    return session, audio_input, format_config


def _openai_error(error_type: str, message: str) -> dict[str, object]:
    return {
        "event_id": f"event_{uuid4().hex}",
        "type": "error",
        "error": {"type": error_type, "code": error_type, "message": message},
    }


async def proxy_realtime(
    websocket: WebSocket,
    *,
    requested_model: str,
    user_id: str,
    workspace_id: str | None,
) -> None:
    """Translate an authenticated OpenAI Realtime session into Gemini Live."""
    api_key = Settings.gemini_api_key
    if not api_key:
        await websocket.close(code=1011, reason="Realtime provider unavailable")
        return
    model_id, transcription_only = await _resolve_realtime_model(
        websocket, requested_model, api_key
    )
    if model_id is None:
        return
    await _run_realtime_session(
        websocket,
        requested_model=requested_model,
        model_id=model_id,
        transcription_only=transcription_only,
        user_id=user_id,
        workspace_id=workspace_id,
        api_key=api_key,
    )


async def _resolve_realtime_model(
    websocket: WebSocket, requested_model: str, api_key: str
) -> tuple[str | None, bool]:
    rows = await discover_models(api_key)
    model = next((row for row in rows if row.get("id") == requested_model), None)
    protocols = model.get("realtime_protocols", []) if isinstance(model, dict) else []
    if not isinstance(protocols, list) or not protocols:
        await websocket.close(code=4404, reason="Realtime model unavailable")
        return None, False
    model_id = requested_model.split("/", 1)[1]
    transcription_only = "google.live.transcription" in protocols
    return model_id, transcription_only


async def _run_realtime_session(
    websocket: WebSocket,
    *,
    requested_model: str,
    model_id: str,
    transcription_only: bool,
    user_id: str,
    workspace_id: str | None,
    api_key: str,
) -> None:
    url = (
        "wss://generativelanguage.googleapis.com/ws/"
        "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
        f"?key={quote(api_key, safe='')}"
    )
    session_id = f"sess_{uuid4().hex}"
    try:
        async with websockets.connect(
            url, open_timeout=15, close_timeout=4, max_size=10 * 1024 * 1024
        ) as upstream:
            await _establish_and_relay(
                websocket,
                upstream,
                requested_model,
                model_id,
                session_id,
                transcription_only,
                user_id,
                workspace_id,
                api_key,
            )
    except (websockets.WebSocketException, OSError, TimeoutError) as exc:
        logger.warning("Gemini Live upstream unavailable error=%s", type(exc).__name__)
        if websocket.client_state.value == 1:
            await websocket.send_json(
                _openai_error("upstream_error", "Gemini Live provider unavailable")
            )
    except WebSocketDisconnect:
        return
    finally:
        if websocket.client_state.value == 1:
            try:
                await websocket.close()
            except WebSocketDisconnect:
                return


async def _establish_and_relay(
    websocket: WebSocket,
    upstream: ClientConnection,
    requested_model: str,
    model_id: str,
    session_id: str,
    transcription_only: bool,
    user_id: str,
    workspace_id: str | None,
    api_key: str,
) -> None:
    await websocket.accept()
    await websocket.send_json(
        _session_event(
            "session.created", session_id, requested_model, transcription_only
        )
    )
    initial = await websocket.receive_json()
    config, sample_rate, config_error = _setup_config(
        initial, model_id, transcription_only
    )
    if config is None:
        message = (
            "Send session.update first"
            if isinstance(initial, dict) and initial.get("type") != "session.update"
            else config_error
        )
        await websocket.send_json(
            _openai_error("invalid_request_error", message or "Invalid session")
        )
        return
    await upstream.send(json.dumps({"setup": config}, separators=(",", ":")))
    setup = json.loads(await asyncio.wait_for(upstream.recv(), timeout=15))
    if not isinstance(setup, dict) or "setupComplete" not in setup:
        detail = (
            setup.get("error", {}).get("message") if isinstance(setup, dict) else None
        )
        await websocket.send_json(
            _openai_error("upstream_error", str(detail or "Gemini Live setup failed"))
        )
        return
    await websocket.send_json(
        _session_event(
            "session.updated",
            session_id,
            requested_model,
            transcription_only,
            sample_rate,
        )
    )
    state: _GeminiLiveState = {
        "audio_bytes": 0,
        "sample_rate": sample_rate,
        "text": "",
        "transcript": "",
        "response_id": None,
        "item_id": None,
        "turn": 0,
        "pending_transcribe_seconds": 0.0,
        "transcription_only": transcription_only,
        "session_id": session_id,
        "upstream_usage": None,
    }
    await _relay_until_disconnect(
        websocket, upstream, requested_model, state, user_id, workspace_id
    )


def _session_event(
    event_type: str,
    session_id: str,
    requested_model: str,
    transcription_only: bool,
    sample_rate: int | None = None,
) -> dict[str, object]:
    session: dict[str, object] = {
        "id": session_id,
        "object": "realtime.session",
        "type": "transcription" if transcription_only else "realtime",
        "model": requested_model,
    }
    if sample_rate is not None:
        session["audio"] = {
            "input": {"format": {"type": "audio/pcm", "rate": sample_rate}}
        }
    return {"event_id": f"event_{uuid4().hex}", "type": event_type, "session": session}


async def _relay_until_disconnect(
    websocket: WebSocket,
    upstream: ClientConnection,
    requested_model: str,
    state: _GeminiLiveState,
    user_id: str,
    workspace_id: str | None,
) -> None:
    tasks = {
        asyncio.create_task(
            _relay_client_events(
                websocket, upstream, requested_model, state, user_id, workspace_id
            )
        ),
        asyncio.create_task(
            _relay_provider_events(
                websocket, upstream, requested_model, state, user_id, workspace_id
            )
        ),
    }
    done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    for task in pending:
        task.cancel()
    await asyncio.gather(*pending, return_exceptions=True)
    for task in done:
        exception = task.exception()
        if exception is not None and not isinstance(
            exception, (WebSocketDisconnect, websockets.ConnectionClosed)
        ):
            logger.warning(
                "Gemini Live session ended error=%s", type(exception).__name__
            )


async def _relay_client_events(
    websocket: WebSocket,
    upstream: ClientConnection,
    requested_model: str,
    state: _GeminiLiveState,
    user_id: str,
    workspace_id: str | None,
) -> None:

    while True:
        event = await websocket.receive_json()
        if not isinstance(event, dict):
            await websocket.send_json(
                _openai_error("invalid_request_error", "Event must be an object")
            )
            continue
        await _dispatch_client_event(
            event,
            websocket=websocket,
            upstream=upstream,
            requested_model=requested_model,
            state=state,
            user_id=user_id,
            workspace_id=workspace_id,
        )


async def _dispatch_client_event(
    event: dict[str, object],
    *,
    websocket: WebSocket,
    upstream: ClientConnection,
    requested_model: str,
    state: _GeminiLiveState,
    user_id: str,
    workspace_id: str | None,
) -> None:
    event_type = event.get("type")
    if event_type == "input_audio_buffer.append":
        await _append_audio(event, websocket, upstream, state)
    elif event_type == "input_audio_buffer.commit":
        await _commit_audio(
            websocket, upstream, requested_model, state, user_id, workspace_id
        )
    elif event_type == "conversation.item.create":
        state["text"] = _item_text(event)
    elif event_type == "response.create":
        await _create_response(
            websocket, upstream, requested_model, state, user_id, workspace_id
        )
    elif event_type in {
        "input_audio_buffer.clear",
        "session.update",
        "response.cancel",
    }:
        await websocket.send_json(_unsupported_event(event_type))
    else:
        await websocket.send_json(
            _openai_error(
                "invalid_request_error", f"Unsupported Realtime event: {event_type}"
            )
        )


async def _append_audio(
    event: dict[str, object],
    websocket: WebSocket,
    upstream: ClientConnection,
    state: _GeminiLiveState,
) -> None:
    audio = event.get("audio")
    if not isinstance(audio, str):
        await websocket.send_json(
            _openai_error("invalid_request_error", "audio must be base64")
        )
        return
    try:
        decoded = base64.b64decode(audio, validate=True)
    except (ValueError, binascii.Error):
        await websocket.send_json(
            _openai_error("invalid_request_error", "audio must be valid base64")
        )
        return
    state["audio_bytes"] = int(state["audio_bytes"]) + len(decoded)
    message = {
        "realtimeInput": {
            "audio": {
                "data": audio,
                "mimeType": f"audio/pcm;rate={state['sample_rate']}",
            }
        }
    }
    await upstream.send(json.dumps(message, separators=(",", ":")))


async def _commit_audio(
    websocket: WebSocket,
    upstream: ClientConnection,
    requested_model: str,
    state: _GeminiLiveState,
    user_id: str,
    workspace_id: str | None,
) -> None:
    audio_bytes = int(state["audio_bytes"])
    if audio_bytes <= 0:
        await websocket.send_json(
            _openai_error("invalid_request_error", "Audio buffer is empty")
        )
        return
    rate = max(int(state["sample_rate"]), 1)
    duration = audio_bytes / (rate * 2)
    estimate = finance.estimate_transcribe_cost(
        minutes=max(duration / 60, 1 / 60),
        provider="gemini",
        model=requested_model.split("/", 1)[1],
    )
    await finance.check_quota_or_error(user_id, estimate, workspace_id=workspace_id)
    state["pending_transcribe_seconds"] = (
        float(state["pending_transcribe_seconds"]) + duration
    )
    state["audio_bytes"] = 0
    await upstream.send(json.dumps({"realtimeInput": {"audioStreamEnd": True}}))


def _item_text(event: dict[str, object]) -> str:
    item = event.get("item")
    content = item.get("content") if isinstance(item, dict) else None
    if not isinstance(content, list):
        return ""
    return "".join(
        part.get("text", "")
        for part in content
        if isinstance(part, dict) and isinstance(part.get("text"), str)
    )


async def _create_response(
    websocket: WebSocket,
    upstream: ClientConnection,
    requested_model: str,
    state: _GeminiLiveState,
    user_id: str,
    workspace_id: str | None,
) -> None:
    text = state.get("text")
    state["response_id"] = f"resp_{uuid4().hex}"
    state["item_id"] = f"item_{uuid4().hex}"
    await websocket.send_json({
        "event_id": f"event_{uuid4().hex}",
        "type": "response.created",
        "response": {"id": state["response_id"], "status": "in_progress"},
    })
    if not isinstance(text, str) or not text:
        return
    estimate = finance.estimate_speech_cost(
        chars=len(text), provider="gemini", model=requested_model.split("/", 1)[1]
    )
    await finance.check_quota_or_error(user_id, estimate, workspace_id=workspace_id)
    message = {
        "clientContent": {
            "turns": [{"role": "user", "parts": [{"text": text}]}],
            "turnComplete": True,
        }
    }
    await upstream.send(json.dumps(message, separators=(",", ":")))


def _unsupported_event(event_type: object) -> dict[str, object]:
    messages = {
        "input_audio_buffer.clear": "Gemini Live cannot clear audio already sent",
        "session.update": "Gemini Live session settings cannot be changed after setup",
        "response.cancel": "Gemini Live interruption is controlled by incoming audio",
    }
    return _openai_error("invalid_request_error", messages[str(event_type)])


async def _relay_provider_events(
    websocket: WebSocket,
    upstream: ClientConnection,
    requested_model: str,
    state: _GeminiLiveState,
    user_id: str,
    workspace_id: str | None,
) -> None:
    async for raw in upstream:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        try:
            message = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(message, dict):
            continue
        server = message.get("serverContent")
        server = server if isinstance(server, dict) else {}
        usage = message.get("usageMetadata")
        if isinstance(usage, dict):
            state["upstream_usage"] = usage
        item_id = state.get("item_id") or "item_gemini_1"
        response_id = state.get("response_id") or f"resp_{uuid4().hex}"
        await _relay_transcription_events(
            websocket,
            server,
            item_id,
            requested_model,
            state,
            user_id,
            workspace_id,
        )
        if state.get("transcription_only") is True:
            await _relay_transcription_model_turn(websocket, server, item_id, state)
        else:
            await _relay_output_events(websocket, server, response_id, item_id)
        await _complete_provider_turn(
            websocket,
            server,
            response_id,
            item_id,
            requested_model,
            state,
            user_id,
            workspace_id,
        )


async def _relay_transcription_events(
    websocket: WebSocket,
    server: dict[str, object],
    item_id: str,
    requested_model: str,
    state: _GeminiLiveState,
    user_id: str,
    workspace_id: str | None,
) -> None:
    interim = server.get("interimInputTranscription")
    if isinstance(interim, dict) and isinstance(interim.get("text"), str):
        await websocket.send_json({
            "event_id": f"event_{uuid4().hex}",
            "type": "conversation.item.input_audio_transcription.delta",
            "item_id": item_id,
            "content_index": 0,
            "delta": interim["text"],
        })
    final = server.get("inputTranscription")
    if isinstance(final, dict) and isinstance(final.get("text"), str):
        text = final["text"]
        await websocket.send_json({
            "event_id": f"event_{uuid4().hex}",
            "type": "conversation.item.input_audio_transcription.completed",
            "item_id": item_id,
            "content_index": 0,
            "transcript": text,
        })
        state["transcript"] = str(state.get("transcript", "")) + text
        if state.get("transcription_only") is True:
            await _meter_turn(requested_model, state, user_id, workspace_id)


async def _relay_output_events(
    websocket: WebSocket,
    server: dict[str, object],
    response_id: str,
    item_id: str,
) -> None:
    output = server.get("outputTranscription")
    if isinstance(output, dict) and isinstance(output.get("text"), str):
        await websocket.send_json({
            "event_id": f"event_{uuid4().hex}",
            "type": "response.output_audio_transcript.delta",
            "response_id": response_id,
            "item_id": item_id,
            "output_index": 0,
            "content_index": 0,
            "delta": output["text"],
        })
    model_turn = server.get("modelTurn")
    parts = model_turn.get("parts", []) if isinstance(model_turn, dict) else []
    if isinstance(parts, list):
        for part in parts:
            if isinstance(part, dict):
                await _relay_output_part(websocket, part, response_id, item_id)


async def _relay_transcription_model_turn(
    websocket: WebSocket,
    server: dict[str, object],
    item_id: str,
    state: _GeminiLiveState,
) -> None:
    model_turn = server.get("modelTurn")
    parts = model_turn.get("parts", []) if isinstance(model_turn, dict) else []
    transcript = (
        "".join(
            part["text"]
            for part in parts
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
        if isinstance(parts, list)
        else ""
    )
    if transcript and not state.get("transcript"):
        await websocket.send_json({
            "event_id": f"event_{uuid4().hex}",
            "type": "conversation.item.input_audio_transcription.completed",
            "item_id": item_id,
            "content_index": 0,
            "transcript": transcript,
        })
        state["transcript"] = transcript


async def _relay_output_part(
    websocket: WebSocket, part: dict[str, object], response_id: str, item_id: str
) -> None:
    text = part.get("text")
    if isinstance(text, str) and text:
        await websocket.send_json({
            "event_id": f"event_{uuid4().hex}",
            "type": "response.text.delta",
            "response_id": response_id,
            "item_id": item_id,
            "output_index": 0,
            "content_index": 0,
            "delta": text,
        })
    inline = part.get("inlineData")
    audio = inline.get("data") if isinstance(inline, dict) else None
    if isinstance(audio, str) and audio:
        await websocket.send_json({
            "event_id": f"event_{uuid4().hex}",
            "type": "response.output_audio.delta",
            "response_id": response_id,
            "item_id": item_id,
            "output_index": 0,
            "content_index": 0,
            "delta": audio,
        })


async def _complete_provider_turn(
    websocket: WebSocket,
    server: dict[str, object],
    response_id: str,
    item_id: str,
    requested_model: str,
    state: _GeminiLiveState,
    user_id: str,
    workspace_id: str | None,
) -> None:
    if server.get("interrupted") is True:
        await websocket.send_json({
            "event_id": f"event_{uuid4().hex}",
            "type": "response.cancelled",
        })
    if server.get("turnComplete") is not True:
        return
    await _meter_turn(requested_model, state, user_id, workspace_id)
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
    state["response_id"] = None
    state["item_id"] = None


async def _meter_turn(
    requested_model: str,
    state: _GeminiLiveState,
    user_id: str,
    workspace_id: str | None,
) -> None:
    model_id = requested_model.split("/", 1)[1]
    duration = float(state.get("pending_transcribe_seconds", 0.0))
    text = str(state.get("text", ""))
    transcript = str(state.get("transcript", ""))
    amount = 0.0
    if duration > 0:
        amount += finance.estimate_transcribe_cost(
            minutes=max(duration / 60, 1 / 60), provider="gemini", model=model_id
        )
    if text or transcript:
        amount += finance.estimate_speech_cost(
            chars=len(text or transcript), provider="gemini", model=model_id
        )
    if amount > 0:
        try:
            await finance.meter_cost(
                user_id,
                amount,
                meta_data={
                    "service": "openai_compat_gemini_realtime",
                    "provider": "gemini",
                    "model": model_id,
                    "audio_duration_seconds": duration,
                    "text_characters": len(text or transcript),
                    "upstream_usage": state.get("upstream_usage"),
                },
                workspace_id=workspace_id,
                idempotency_key=(
                    f"ai-toolkit:gemini-live:{state['session_id']}:{state['turn']}"
                ),
            )
            state["turn"] = int(state["turn"]) + 1
        except Exception:
            logger.exception("Failed to meter Gemini Live usage")
    state["pending_transcribe_seconds"] = 0.0
    state["text"] = ""
    state["transcript"] = ""
