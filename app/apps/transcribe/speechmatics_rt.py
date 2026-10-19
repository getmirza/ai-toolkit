"""Speechmatics Realtime WebSocket Bridge Adapter."""

import json
import logging
from typing import Any, AsyncGenerator

import websockets
from websockets.asyncio.client import ClientConnection
from server.config import Settings

logger = logging.getLogger(__name__)

SPEECHMATICS_RT_URL = "wss://eu.rt.speechmatics.com/v2/"


def normalize_speechmatics_message(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert Speechmatics message formats to standardized client messages.
    
    Speechmatics emits:
      - AddPartialTranscript: metadata.transcript -> partial text
      - AddTranscript: metadata.transcript -> final text
      - EndOfTranscript: finished stream
    """
    msg_type = payload.get("message")
    out: list[dict[str, Any]] = []

    if msg_type == "AddPartialTranscript":
        metadata = payload.get("metadata", {})
        transcript = metadata.get("transcript", "")
        if transcript:
            out.append({"type": "partial", "text": transcript})
    elif msg_type == "AddTranscript":
        metadata = payload.get("metadata", {})
        transcript = metadata.get("transcript", "")
        if transcript:
            out.append({"type": "final", "text": transcript})
    elif msg_type == "EndOfTranscript":
        out.append({"type": "finished"})
    elif msg_type == "Error":
        logger.error("Speechmatics error event: %s", payload)
        out.append({"type": "error", "detail": payload.get("reason", "Speechmatics recognition error")})

    return out


_RAW_ENCODINGS = {"pcm_f32le", "pcm_s16le", "mulaw"}
_FILE_FORMATS = {"wav", "mp3", "aac", "ogg", "mpeg", "amr", "m4a", "mp4", "flac"}


def build_speechmatics_start_config(
    language: str = "fa", *, audio_format: str = "auto",
    sample_rate: int | None = None, num_channels: int = 1,
) -> dict[str, Any]:
    """Create StartRecognition payload matching the actual client audio bytes."""
    normalized = (audio_format or "auto").lower()
    if normalized in _RAW_ENCODINGS:
        if type(sample_rate) is not int or sample_rate <= 0:
            raise ValueError("raw audio requires a valid sample_rate")
        if type(num_channels) is not int or num_channels != 1:
            raise ValueError("Speechmatics raw audio currently requires mono input")
        audio = {"type": "raw", "encoding": normalized, "sample_rate": sample_rate}
    elif normalized in _FILE_FORMATS:
        audio = {"type": "file"}
    elif normalized == "auto" or normalized == "webm":
        raise ValueError("Speechmatics cannot safely detect auto or webm audio container")
    else:
        raise ValueError(f"unsupported raw audio format: {normalized}")
    return {
        "message": "StartRecognition",
        "audio_format": audio,
        "transcription_config": {
            "language": language,
            "operating_point": "enhanced",
            "enable_partials": True,
        },
    }
