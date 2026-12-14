"""Audio format helpers for text-to-speech (OpenRouter `/audio/speech`)."""

from __future__ import annotations

import array
import logging
import math
import subprocess  # ruff: ignore[suspicious-subprocess-import] — ffmpeg argv is fixed; no shell

logger = logging.getLogger(__name__)

GEMINI_TTS_UPSTREAM_FORMAT = "pcm"

_GEMINI_TTS_FORMATS = frozenset({"mp3", "wav", "ogg", "opus"})

_GEMINI_FORMAT_CODECS = {
    "mp3": "libmp3lame",
    "wav": "pcm_s16le",
    "ogg": "libvorbis",
    "opus": "libopus",
}


# Trailing-click guard. Gemini 3.8 samples ended with a loud ~170 ms burst
# (about -6 dBFS, two pieces) after a quiet decay. Real speech fades out, so a
# loud frame that follows a quiet gap, sits inside the last 220 ms and runs to
# the very end of the clip (no fade-out) is noise.
_FRAME_MS = 10
_LOOKBACK_MS = 600
_BURST_WINDOW_MS = 220
_GAP_MS = 100
_BURST_DB = -20.0
_GAP_MEDIAN_DB = -35.0
_MIN_KEEP_S = 0.5


def _frame_db(samples: array.array, start: int, size: int) -> float:
    chunk = samples[start : start + size]
    if not chunk:
        return -99.0
    mean_sq = sum(v * v for v in chunk) / len(chunk)
    if mean_sq <= 0:
        return -99.0
    return 20 * math.log10(math.sqrt(mean_sq) / 32768)


def trim_trailing_burst(pcm: bytes, sample_rate: int = 24000) -> tuple[bytes, float]:
    """
    Cut a loud noise burst from the very end of s16le mono PCM.

    A burst is a frame at or above -20 dBFS that starts within the last 220 ms
    and follows a quiet gap (median of the 100 ms before it at or below
    -35 dBFS), and the clip's last frame is still that loud (no fade-out). The
    audio is cut where the burst starts. Clean audio, speech that
    ends loud without a gap and clips shorter than half a second are returned
    unchanged.

    Returns ``(pcm, trimmed_seconds)``.
    """
    usable = len(pcm) - len(pcm) % 2
    frame = sample_rate * _FRAME_MS // 1000
    if frame <= 0:
        return pcm, 0.0
    look = _LOOKBACK_MS // _FRAME_MS
    if usable < frame * (look + 1):
        return pcm, 0.0
    samples = array.array("h")
    samples.frombytes(pcm[:usable])
    total_frames = len(samples) // frame
    first = total_frames - look
    levels = [_frame_db(samples, (first + i) * frame, frame) for i in range(look)]
    if levels[-1] < _BURST_DB:
        return pcm, 0.0
    window_start = look - _BURST_WINDOW_MS // _FRAME_MS
    gap_len = _GAP_MS // _FRAME_MS
    for i in range(window_start, look):
        if levels[i] < _BURST_DB:
            continue
        before = sorted(levels[max(0, i - gap_len) : i])
        if before[len(before) // 2] > _GAP_MEDIAN_DB:
            continue
        cut = (first + i) * frame
        if cut / sample_rate < _MIN_KEEP_S:
            return pcm, 0.0
        trimmed = (len(samples) - cut) / sample_rate
        logger.warning("tts trailing noise burst trimmed: %.3fs", trimmed)
        return samples[:cut].tobytes(), trimmed
    return pcm, 0.0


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
    if channels == 1:
        try:
            audio_bytes, _ = trim_trailing_burst(audio_bytes, sample_rate)
        except Exception:  # never break speech because the noise guard failed
            logger.exception("tts trailing burst guard failed; audio passed through")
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
