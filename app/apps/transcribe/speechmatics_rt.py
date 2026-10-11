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


def build_speechmatics_start_config(language: str = "fa") -> dict[str, Any]:
    """Create StartRecognition payload for Speechmatics."""
    return {
        "message": "StartRecognition",
        "audio_format": {"type": "file"},
        "transcription_config": {
            "language": language,
            "operating_point": "enhanced",
            "enable_partials": True,
        },
    }
