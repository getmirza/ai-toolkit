"""Speechmatics Realtime WebSocket Bridge Adapter."""

import logging
from typing import Any

logger = logging.getLogger(__name__)

SPEECHMATICS_RT_URL = "wss://eu.rt.speechmatics.com/v2/"

# Raw encodings Speechmatics RT accepts with ``{"type": "raw"}``.
SPEECHMATICS_RAW_ENCODINGS = frozenset({"pcm_s16le", "pcm_f32le", "mulaw"})
# Containers Speechmatics RT documents for ``{"type": "file"}``. WebM is not one
# of them, and ``auto`` is what browsers send for MediaRecorder WebM/Opus, so
# neither may be routed here (Soniox auto-detects them instead).
SPEECHMATICS_FILE_FORMATS = frozenset({
    "wav",
    "mp3",
    "ogg",
    "flac",
    "aac",
    "m4a",
    "mp4",
    "mpeg",
    "amr",
})
# Speechmatics rejects more than 1000 additional_vocab entries.
MAX_ADDITIONAL_VOCAB = 1000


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
        # The realtime bridge decides whether this fails the session (one
        # ERROR line there); here it is only provider context.
        logger.warning(
            "Speechmatics error event type=%s reason=%s",
            payload.get("type"),
            payload.get("reason"),
        )
        out.append({
            "type": "error",
            "detail": payload.get("reason", "Speechmatics recognition error"),
        })

    return out


def _audio_format_config(
    audio_format: str,
    sample_rate: int | None,
    num_channels: int,
) -> dict[str, Any]:
    normalized = audio_format.lower()
    if normalized in SPEECHMATICS_RAW_ENCODINGS:
        if type(sample_rate) is not int or sample_rate <= 0:
            raise SpeechmaticsSampleRateError
        if type(num_channels) is not int or num_channels != 1:
            raise SpeechmaticsChannelError
        return {
            "type": "raw",
            "encoding": normalized,
            "sample_rate": sample_rate,
        }
    if normalized in SPEECHMATICS_FILE_FORMATS:
        return {"type": "file"}
    raise UnsupportedSpeechmaticsAudioFormatError(normalized)


def speechmatics_supports(
    audio_format: str,
    *,
    sample_rate: int | None = None,
    num_channels: int = 1,
) -> bool:
    """Return whether this client audio can be streamed to Speechmatics as is."""
    try:
        _audio_format_config(audio_format, sample_rate, num_channels)
    except SpeechmaticsAudioFormatError:
        return False
    return True


def build_speechmatics_start_config(
    language: str = "fa",
    *,
    audio_format: str = "auto",
    sample_rate: int | None = None,
    num_channels: int = 1,
    additional_vocab: list[str] | None = None,
) -> dict[str, Any]:
    """Create a Speechmatics config that matches the incoming audio bytes."""
    transcription_config: dict[str, Any] = {
        "language": language,
        "operating_point": "enhanced",
        "enable_partials": True,
    }
    vocab = [
        {"content": term.strip()}
        for term in additional_vocab or []
        if isinstance(term, str) and term.strip()
    ][:MAX_ADDITIONAL_VOCAB]
    if vocab:
        transcription_config["additional_vocab"] = vocab
    return {
        "message": "StartRecognition",
        "audio_format": _audio_format_config(audio_format, sample_rate, num_channels),
        "transcription_config": transcription_config,
    }
