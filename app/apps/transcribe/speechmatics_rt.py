"""Speechmatics Realtime WebSocket Bridge Adapter."""

import logging
from typing import Any

logger = logging.getLogger(__name__)

SPEECHMATICS_RT_URL = "wss://eu.rt.speechmatics.com/v2/"


class SpeechmaticsAudioFormatError(ValueError):
    """Raise when the declared client audio cannot be sent to Speechmatics."""


class SpeechmaticsSampleRateError(SpeechmaticsAudioFormatError):
    """Raise when raw audio lacks a valid sample rate."""

    def __init__(self) -> None:
        """Initialize the fixed sample-rate error."""
        super().__init__("raw audio requires a valid sample_rate")


class SpeechmaticsChannelError(SpeechmaticsAudioFormatError):
    """Raise when raw audio has an unsupported channel count."""

    def __init__(self) -> None:
        """Initialize the fixed channel-count error."""
        super().__init__("Speechmatics raw audio requires mono input")


class UnsupportedSpeechmaticsAudioFormatError(SpeechmaticsAudioFormatError):
    """Raise when the client declares an unsupported audio format."""

    def __init__(self, audio_format: str) -> None:
        """Initialize with the unsupported client format."""
        super().__init__(f"unsupported Speechmatics audio format: {audio_format}")


def normalize_speechmatics_message(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Convert Speechmatics message formats to standardized client messages.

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
        out.append({
            "type": "error",
            "detail": payload.get("reason", "Speechmatics recognition error"),
        })

    return out


def build_speechmatics_start_config(
    language: str = "fa",
    *,
    audio_format: str = "auto",
    sample_rate: int | None = None,
    num_channels: int = 1,
) -> dict[str, Any]:
    """Create a Speechmatics config that matches the incoming audio bytes."""
    normalized = audio_format.lower()
    if normalized in {"pcm_s16le", "pcm_f32le", "mulaw"}:
        if type(sample_rate) is not int or sample_rate <= 0:
            raise SpeechmaticsSampleRateError
        if type(num_channels) is not int or num_channels != 1:
            raise SpeechmaticsChannelError
        audio = {
            "type": "raw",
            "encoding": normalized,
            "sample_rate": sample_rate,
        }
    elif normalized in {
        "auto",
        "webm",
        "wav",
        "mp3",
        "ogg",
        "flac",
        "aac",
        "m4a",
        "mp4",
        "mpeg",
        "amr",
    }:
        audio = {"type": "file"}
    else:
        raise UnsupportedSpeechmaticsAudioFormatError(normalized)
    return {
        "message": "StartRecognition",
        "audio_format": audio,
        "transcription_config": {
            "language": language,
            "operating_point": "enhanced",
            "enable_partials": True,
        },
    }
