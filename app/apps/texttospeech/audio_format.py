"""Audio format helpers for text-to-speech (OpenRouter `/audio/speech`)."""

from __future__ import annotations

import subprocess  # ruff: ignore[suspicious-subprocess-import] — ffmpeg argv is fixed; no shell

GEMINI_TTS_UPSTREAM_FORMAT = "pcm"

_GEMINI_TTS_FORMATS = frozenset({"mp3", "wav", "ogg", "opus"})

_GEMINI_FORMAT_CODECS = {
    "mp3": "libmp3lame",
    "wav": "pcm_s16le",
    "ogg": "libvorbis",
    "opus": "libopus",
}


class TtsEncodeError(RuntimeError):
    """Raised when ffmpeg fails to encode Gemini PCM into a container."""


def is_gemini_tts_model(model: str) -> bool:
    """Return True for Gemini TTS model ids, case-insensitive."""
    lowered = model.lower()
    return "gemini" in lowered and "tts" in lowered


def upstream_response_format(model: str, requested: str) -> str:
    """
    Return the ``response_format`` to send to the upstream provider.

    Gemini TTS on OpenRouter only accepts ``pcm``; the requested container is
    produced locally after generation. Other models pass through unchanged.
    """
    if is_gemini_tts_model(model):
        return GEMINI_TTS_UPSTREAM_FORMAT
    return requested


def _ffmpeg_pcm_to_container(
    pcm_bytes: bytes,
    *,
    output_format: str,
    sample_rate: int,
    channels: int,
) -> bytes:
    """Transcode raw s16le PCM into the requested container via ffmpeg."""
    cmd = [
        "ffmpeg",
        "-f",
        "s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "-i",
        "-",
        "-c:a",
        _GEMINI_FORMAT_CODECS[output_format],
        "-f",
        output_format,
        "-y",
        "-",
    ]
    proc = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] — fixed ffmpeg argv, no user shell
        cmd,
        input=pcm_bytes,
        capture_output=True,
        check=False,
        timeout=60,
    )
    if proc.returncode != 0:
        stderr = proc.stderr.decode(errors="replace")[:500]
        msg = f"ffmpeg conversion to {output_format} failed: {stderr}"
        raise TtsEncodeError(msg)
    return proc.stdout


def encode_tts_audio(
    audio_bytes: bytes,
    *,
    model: str,
    requested_format: str,
    sample_rate: int = 24000,
    channels: int = 1,
) -> tuple[bytes, str]:
    """
    Encode upstream audio bytes into the client-facing format.

    Gemini TTS always returns raw s16le PCM upstream, so when the client asks
    for a container we transcode with ffmpeg and report the client-facing
    format. Non-Gemini models already honour ``response_format`` upstream and
    pass through unchanged.

    Returns:
        ``(audio_bytes, format)`` where ``format`` is what the client receives.
    """
    fmt = (requested_format or "mp3").lower()
    if not is_gemini_tts_model(model):
        return audio_bytes, fmt
    if fmt == GEMINI_TTS_UPSTREAM_FORMAT:
        return audio_bytes, fmt
    if fmt in _GEMINI_TTS_FORMATS:
        converted = _ffmpeg_pcm_to_container(
            audio_bytes,
            output_format=fmt,
            sample_rate=sample_rate,
            channels=channels,
        )
        return converted, fmt
    return audio_bytes, fmt
