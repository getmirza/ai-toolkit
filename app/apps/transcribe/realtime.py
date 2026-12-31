"""
Real-time STT WebSocket proxy with USSO auth, persist, and metering.

Soniox is the primary provider and Speechmatics the backup. The client socket
is read by one task for the whole session, so when a provider errors or closes
mid-session the bridge can reconnect to the other provider, replay the audio
that is not final yet, and carry on without a client-visible error. Whatever
happens, the received recording and transcript are persisted.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
import uuid
import wave
from collections import deque
from collections.abc import Coroutine
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from io import BytesIO
from typing import Any, Protocol

import websockets
from fastapi import WebSocket, WebSocketDisconnect
from fastapi_mongo_base.tasks import TaskStatusEnum
from ufaas import exceptions
from usso import UserData
from usso.exceptions import USSOException
from websockets.asyncio.client import ClientConnection
from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import ConnectionClosed, InvalidStatus, WebSocketException

from server.config import Settings
from utils.billing import finance
from utils.billing.attempts import clean_attempt_id, clean_attempt_mode
from utils.integrations import media
from utils.lifecycle import wait_for_shutdown
from utils.prom import REGISTRY, Counter
from utils.tracing import get_trace_id, stamp_meta

from . import dictation_sub, live_speakers, live_timeline
from .circuit_breaker import PROVIDERS, BacklogMonitor, stt_circuit_breaker
from .models import TranscribeTask
from .speechmatics_rt import (
    SPEECHMATICS_RT_URL,
    build_speechmatics_start_config,
    normalize_speechmatics_message,
    speechmatics_supports,
)
from .ws_auth import authenticate_websocket

logger = logging.getLogger(__name__)

SONIOX_WS_CLOSE_UNAUTHORIZED = 4401
SONIOX_WS_CLOSE_FORBIDDEN = 4403
SONIOX_WS_CLOSE_PAYMENT_REQUIRED = 4402
# A user without coins is refused when the config arrives (a dictation may be
# paid from a subscription instead); a client that sends none is refused
# after this long.
NO_COINS_CONFIG_TIMEOUT_SECONDS = 10.0
SUBSCRIPTION_EXHAUSTED = "subscription_exhausted"
# The saas session of a dictation is over on the server (its lease ran out).
SESSION_OVER = "session_over"
_PAYMENT_ENDS = (SUBSCRIPTION_EXHAUSTED, SESSION_OVER)

# Provider must deliver its end-of-transcript this long after end of stream,
# plus the audio it still had to process then (capped at the extra below).
FINISH_TIMEOUT_SECONDS = 15.0
MAX_FINISH_BACKLOG_SECONDS = 60.0
# Closing handshake wait when leaving a provider socket (websockets default 10 s
# would delay failover from a stalled provider).
UPSTREAM_CLOSE_TIMEOUT_SECONDS = 2.0
# Speechmatics must confirm RecognitionStarted within this time.
START_TIMEOUT_SECONDS = 10.0
# After a send hits a closed upstream, wait this long for the close reason.
UPSTREAM_CLOSE_GRACE_SECONDS = 5.0
# Soniox ends a stream with 408 after 20 s without any message; a client that
# keeps its socket open but stops sending (seen in production, 28-62 s) would
# lose its last words. Send a keepalive after this long without client input
# (Soniox advises a quarter of its idle timeout). Speechmatics ignores it.
SONIOX_KEEPALIVE_SECONDS = 5.0
# Failover replays at most this much not-yet-final audio.
MAX_REPLAY_SECONDS = 60.0
# An unsaved raw session keeps this much more than it may replay.
REPLAY_MARGIN_SECONDS = 30.0
# Soniox asks for near real-time pacing: replay at most this many times faster.
REPLAY_SPEEDUP = 4.0
REPLAY_CHUNK_MS = 100
CONTAINER_REPLAY_CHUNK_BYTES = 16 * 1024
DEFAULT_PCM_SAMPLE_RATE = 16000
GENERIC_FAILURE_DETAIL = "Realtime session failed"
# Pacing hook for replay (patched in tests).
_replay_sleep = asyncio.sleep

_CONFIG_KEYS = frozenset({
    "audio_format",
    "model",
    "language_hints",
    "enable_endpoint_detection",
    "enable_speaker_diarization",
    "enable_language_identification",
    "sample_rate",
    "num_channels",
    "context",
    "translation",
    "max_endpoint_delay_ms",
    "endpoint_sensitivity",
    "endpoint_latency_adjustment_level",
})

_AUDIO_EXTENSIONS = {
    "auto": ".webm",
    "webm": ".webm",
    "mp3": ".mp3",
    "wav": ".wav",
    "ogg": ".ogg",
    "flac": ".flac",
    "aac": ".aac",
}

# Provider errors that reject this session's request, not the provider's
# health: they fail over but are not counted by the breaker. Soniox 401/402/
# 429/5xx and Speechmatics not_authorised/quota/job errors still count.
_SONIOX_REQUEST_ERROR_CODES = frozenset({400, 408})
# The user opened a dictation and left, or let go, before any sound arrived
# (2026-12-31: closed after 2 s, 0 bytes). Nobody is at fault, so this reason
# is not an error in the log and no other provider is tried.
NO_AUDIO = "no_audio"
READER_ERROR = "client_reader_error"
_SONIOX_NO_AUDIO_MESSAGE = "no audio received"
_SPEECHMATICS_REQUEST_ERROR_TYPES = frozenset({
    "invalid_message",
    "invalid_model",
    "invalid_config",
    "invalid_audio_type",
    "invalid_output_format",
    "protocol_error",
    "idle_timeout",
})

_RAW_BYTES_PER_SAMPLE = {"pcm_s16le": 2, "pcm_f32le": 4, "mulaw": 1, "alaw": 1}
_FFMPEG_RAW_FORMATS = {
    "pcm_s16le": "s16le",
    "pcm_f32le": "f32le",
    "mulaw": "mulaw",
    "alaw": "alaw",
}

SESSIONS_TOTAL = REGISTRY.register(
    Counter(
        "mirza_toolkit_stt_realtime_sessions_total",
        "Realtime STT sessions by the provider that served them and outcome.",
        {"provider": PROVIDERS, "outcome": ("completed", "failed", NO_AUDIO)},
    )
)
FAILOVER_TOTAL = REGISTRY.register(
    Counter(
        "mirza_toolkit_stt_session_failover_total",
        "Realtime sessions moved to the other provider mid-session.",
        {"from_provider": PROVIDERS, "to_provider": PROVIDERS},
    )
)


class AudioBufferError(BufferError):
    """Raised when the live audio buffer exceeds its configured limit."""


class RealtimeProviderError(Exception):
    """The upstream STT provider failed the session (never a client fault)."""

    def __init__(
        self,
        provider: str,
        reason: str,
        detail: str | None = None,
        *,
        request_fault: bool = False,
    ) -> None:
        """
        Record which provider failed, a short reason code and its detail.

        ``request_fault`` marks a rejection of this session's own request
        (bad config, unsupported audio, protocol misuse). The session still
        fails over, but it says nothing about the provider's health, so it
        must not count against the shared breaker: one user's bad request
        would otherwise move every user to the backup.
        """
        super().__init__(f"{provider}: {reason}")
        self.provider = provider
        self.reason = reason
        self.detail = detail
        self.request_fault = request_fault


def parse_save_audio(client_config: dict[str, Any]) -> bool:
    """
    Read the client's ``save_audio`` flag; only an explicit ``false`` opts out.

    Missing or non-boolean values keep the historical behaviour (save), so
    older clients such as the dashboard dictation page are unaffected.
    """
    return client_config.get("save_audio") is not False


def build_soniox_config(
    client_config: dict[str, Any],
    *,
    api_key: str,
    client_reference_id: str,
) -> dict[str, Any]:
    """Build upstream Soniox config; inject api_key server-side only."""
    cfg = {key: client_config[key] for key in _CONFIG_KEYS if key in client_config}
    cfg["api_key"] = api_key
    cfg.setdefault("model", Settings.soniox_rt_model)
    cfg.setdefault("audio_format", "auto")
    cfg.setdefault(
        "language_hints",
        list(Settings.soniox_rt_language_hints),
    )
    cfg.setdefault("enable_endpoint_detection", True)
    cfg.setdefault("enable_language_identification", True)
    cfg.setdefault("enable_speaker_diarization", False)
    cfg["client_reference_id"] = client_reference_id
    return cfg


def _clean_soniox_text(text: str) -> str:
    """Strip Soniox control tokens like <end>, <eol>, [end], or a trailing end."""
    if not text:
        return ""
    import re

    cleaned = re.sub(r"<[^>]+>|\[[^\]]+\]", "", text)
    cleaned = re.sub(r"(?i)\b(?:end)\b[.\s]*$", "", cleaned)
    return cleaned


# Text that ends in a Persian/Arabic letter (spaces and ZWNJ allowed after it).
_PERSIAN_END = re.compile(r"[؀-ۿ][\s‌]*$")


def _persian_question_marks(tokens: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Turn the Latin ? into ؟ after Persian speech (card 82).

    Soniox writes ? for Persian questions too. A ? becomes ؟ when its token is
    marked Persian, or when the text before it ends in a Persian letter.
    """
    out: list[dict[str, Any]] = []
    before = ""
    for token in tokens:
        text = str(token["text"])
        if "?" in text and (
            token.get("language") == "fa"
            or (
                token.get("language") is None
                and _PERSIAN_END.search(before + text.split("?", 1)[0])
            )
        ):
            token = {**token, "text": text.replace("?", "؟")}
        before = (before + text)[-20:]
        out.append(token)
    return out


def normalize_soniox_message(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Map one Soniox JSON message to zero or more client-facing messages."""
    if payload.get("error_code") is not None:
        logger.warning(
            "Soniox returned error_code=%s: %s (payload=%s)",
            payload.get("error_code"),
            payload.get("error_message"),
            payload,
        )
        detail = (
            f"{payload.get('error_code')}: "
            f"{payload.get('error_message') or 'unknown error'}"
        )
        return [{"type": "error", "detail": detail}]

    messages: list[dict[str, Any]] = []
    tokens = payload.get("tokens") or []
    tokens = _persian_question_marks([t for t in tokens if t.get("text")])
    finals = [t for t in tokens if t.get("is_final")]
    partials = [t for t in tokens if not t.get("is_final")]

    if finals:
        final_text = _clean_soniox_text("".join(str(t["text"]) for t in finals))
        if final_text:
            messages.append({
                "type": "final",
                "text": final_text,
                "tokens": finals,
            })
    if partials:
        partial_text = _clean_soniox_text("".join(str(t["text"]) for t in partials))
        if partial_text:
            messages.append({
                "type": "partial",
                "text": partial_text,
                "tokens": partials,
            })
    if payload.get("finished"):
        messages.append({
            "type": "finished",
            "final_audio_proc_ms": payload.get("final_audio_proc_ms"),
            "total_audio_proc_ms": payload.get("total_audio_proc_ms"),
        })
    return messages


def audio_filename_for_format(audio_format: str) -> str:
    """Pick a download filename extension for the buffered recording."""
    fmt = (audio_format or "auto").lower()
    if fmt.startswith("pcm") or fmt in {"mulaw", "alaw"}:
        return "realtime.pcm"
    return f"realtime{_AUDIO_EXTENSIONS.get(fmt, '.bin')}"


def duration_seconds_from_proc_ms(
    final_audio_proc_ms: int | float | None,
    total_audio_proc_ms: int | float | None,
) -> float:
    """Convert Soniox audio progress to seconds (min ~1s for metering)."""
    ms = final_audio_proc_ms or total_audio_proc_ms or 1000
    return max(float(ms), 1000.0) / 1000.0


def _session_duration_seconds(
    audio_duration_ms: float | None,
    final_audio_proc_ms: int | float | None,
    total_audio_proc_ms: int | float | None,
) -> float:
    """Prefer the measured session audio; fall back to Soniox progress."""
    if audio_duration_ms:
        return max(float(audio_duration_ms), 1000.0) / 1000.0
    return duration_seconds_from_proc_ms(final_audio_proc_ms, total_audio_proc_ms)


def raw_audio_bytes_per_second(
    audio_format: str,
    sample_rate: object,
    num_channels: object,
) -> float | None:
    """Byte rate of raw PCM/G.711 audio; None for containers or bad metadata."""
    bytes_per_sample = _RAW_BYTES_PER_SAMPLE.get((audio_format or "").lower())
    if bytes_per_sample is None:
        return None
    if type(sample_rate) is not int or sample_rate <= 0:
        return None
    if type(num_channels) is not int or num_channels <= 0:
        return None
    return float(bytes_per_sample * sample_rate * num_channels)


class AudioBuffer:
    """In-memory audio buffer with a hard size ceiling."""

    def __init__(
        self, max_bytes: int, *, enabled: bool = True, ring: bool = False
    ) -> None:
        """
        Initialize an empty buffer capped at ``max_bytes``.

        A disabled buffer drops every frame, so audio that is not saved is
        neither held in memory nor counted against the size ceiling. A ring
        never refuses a frame: it drops its oldest frames instead, and
        ``base`` says how many bytes of the stream are gone.
        """
        self._chunks: deque[bytes] = deque()
        self._size = 0
        self.max_bytes = max_bytes
        self.enabled = enabled
        self.ring = ring
        self.base = 0

    @property
    def size(self) -> int:
        """Current buffered byte count."""
        return self._size

    def append(self, data: bytes) -> None:
        """Append a frame or raise ``AudioBufferError`` if over limit."""
        if not self.enabled:
            return
        if not self.ring and self._size + len(data) > self.max_bytes:
            raise AudioBufferError
        self._chunks.append(data)
        self._size += len(data)
        while self.ring and self._size - len(self._chunks[0]) >= self.max_bytes:
            dropped = self._chunks.popleft()
            self._size -= len(dropped)
            self.base += len(dropped)

    def getvalue(self) -> bytes:
        """Return concatenated buffered audio bytes."""
        return b"".join(self._chunks)


def _stderr_tail(stderr: bytes | None, limit: int = 500) -> str:
    text = (stderr or b"").decode("utf-8", errors="replace").strip()
    return text[-limit:]


async def _encode_pcm_to_ogg_opus(
    pcm_data: bytes,
    sample_rate: int = DEFAULT_PCM_SAMPLE_RATE,
    *,
    input_format: str = "s16le",
    num_channels: int = 1,
) -> bytes | None:
    """
    Compress raw audio into OGG Opus with ffmpeg.

    Returns None, after logging ffmpeg's exit code and stderr, when ffmpeg
    cannot run, fails, or writes nothing, so the caller never stores an empty
    or unencoded file under an ``.ogg`` name.
    """
    if not pcm_data:
        return None
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-f", input_format, "-ar", str(sample_rate), "-ac", str(num_channels),
        "-i", "pipe:0",
        "-c:a", "libopus", "-b:a", "16k",
        "-f", "ogg", "pipe:1",
    ]  # fmt: skip
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        encoded, stderr = await proc.communicate(pcm_data)
    except OSError:
        logger.exception(
            "ffmpeg could not run for realtime audio input=%s bytes=%d",
            input_format,
            len(pcm_data),
        )
        return None
    if proc.returncode != 0 or not encoded:
        logger.error(
            "ffmpeg failed to encode realtime audio rc=%s input=%s rate=%s "
            "channels=%s bytes=%d out_bytes=%d stderr=%s",
            proc.returncode,
            input_format,
            sample_rate,
            num_channels,
            len(pcm_data),
            len(encoded or b""),
            _stderr_tail(stderr),
        )
        return None
    return encoded


def _pcm_s16le_to_wav(pcm: bytes, sample_rate: int, num_channels: int) -> bytes:
    buf = BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(num_channels)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    return buf.getvalue()


@dataclass(frozen=True)
class _Recording:
    data: bytes
    filename: str
    container: str


async def _package_recording(
    audio: bytes,
    audio_format: str,
    sample_rate: object,
    num_channels: object,
) -> _Recording:
    """Make the stored file playable: encode raw audio, keep containers as sent."""
    fmt = (audio_format or "auto").lower()
    ffmpeg_format = _FFMPEG_RAW_FORMATS.get(fmt)
    if ffmpeg_format is None:
        # WebM/OGG/MP3/... are already playable; transcoding them as PCM
        # produced noise before, so they are stored exactly as received.
        return _Recording(audio, audio_filename_for_format(fmt), fmt)
    rate = (
        sample_rate
        if type(sample_rate) is int and sample_rate > 0
        else DEFAULT_PCM_SAMPLE_RATE
    )
    channels = num_channels if type(num_channels) is int and num_channels > 0 else 1
    encoded = await _encode_pcm_to_ogg_opus(
        audio, rate, input_format=ffmpeg_format, num_channels=channels
    )
    if encoded:
        return _Recording(encoded, "realtime.ogg", "ogg")
    if fmt == "pcm_s16le":
        logger.warning(
            "Storing realtime audio as WAV because OGG encoding failed bytes=%d",
            len(audio),
        )
        wav = _pcm_s16le_to_wav(audio, rate, channels)
        return _Recording(wav, "realtime.wav", "wav")
    logger.warning(
        "Storing realtime audio unencoded (%s) because OGG encoding failed bytes=%d",
        fmt,
        len(audio),
    )
    return _Recording(audio, audio_filename_for_format(fmt), "raw")


REALTIME_AUDIO_PENDING = "realtime://audio-pending"


async def _upload_recording(
    user: UserData,
    audio: bytes,
    audio_format: str,
    sample_rate: object,
    num_channels: object,
) -> tuple[str | None, str | None, dict[str, Any]]:
    """Package and upload a recording: (file_url, upload_error, recording_meta)."""
    recording = await _package_recording(audio, audio_format, sample_rate, num_channels)
    buf = BytesIO(recording.data)
    buf.name = recording.filename
    recording_meta: dict[str, Any] = {
        "audio_container": recording.container,
        "audio_bytes": len(audio),
    }
    try:
        file_url = await media.upload_file(
            buf,
            user_id=str(user.uid),
            workspace_id=user.workspace_id,
        )
    except Exception:
        # Keep going: the transcript must not be lost with the recording.
        logger.exception("Failed to upload realtime audio for user %s", user.uid)
        recording_meta["audio_upload_failed"] = True
        return None, "Failed to upload recorded audio", recording_meta
    return file_url, None, recording_meta


async def upload_realtime_audio(
    task: TranscribeTask | None,
    *,
    user: UserData,
    audio: bytes,
    audio_format: str,
    sample_rate: object,
    num_channels: object,
) -> str | None:
    """
    Upload the audio of a task made with ``upload_later`` and update the task.

    A failed upload sets the task to ``error`` with ``realtime://missing-audio``,
    as a synchronous upload failure does; the transcript stays.
    """
    file_url, upload_error, recording_meta = await _upload_recording(
        user, audio, audio_format, sample_rate, num_channels
    )
    if task is None:
        if file_url:
            logger.error(
                "Realtime audio uploaded but its task was not saved user=%s url=%s",
                user.uid,
                file_url,
            )
        return file_url
    meta = dict(task.meta_data or {})
    meta.pop("audio_pending", None)
    meta.update(recording_meta)
    meta["audio_saved"] = bool(file_url)
    task.meta_data = meta
    task.file_url = file_url or "realtime://missing-audio"
    if upload_error:
        task.task_status = TaskStatusEnum.error
    try:
        await task.save()
    except Exception:
        logger.exception(
            "Failed to save the realtime audio on task=%s url=%s", task.uid, file_url
        )
    return file_url


# A task still waiting for its audio this long after "finished" lost it (a
# restart cut the upload off).
PENDING_AUDIO_LOST_AFTER_SECONDS = 15 * 60


async def settle_pending_audio(now: datetime | None = None) -> int:
    """
    Mark tasks whose late audio upload never ended; return how many.

    The text reached the user, so the task stays as it is (an error would
    refund the charge); only the placeholder becomes ``missing-audio``.
    """
    before = (now or datetime.now(UTC)) - timedelta(
        seconds=PENDING_AUDIO_LOST_AFTER_SECONDS
    )
    result = await TranscribeTask.get_pymongo_collection().update_many(
        {"file_url": REALTIME_AUDIO_PENDING, "updated_at": {"$lt": before}},
        {
            "$set": {
                "file_url": "realtime://missing-audio",
                "meta_data.audio_saved": False,
                "meta_data.audio_lost": "upload_interrupted",
            },
            "$unset": {"meta_data.audio_pending": ""},
        },
    )
    return result.modified_count


async def persist_realtime_session(
    *,
    user: UserData,
    audio: bytes,
    audio_format: str,
    model: str | None,
    transcript: str,
    final_audio_proc_ms: int | float | None,
    total_audio_proc_ms: int | float | None,
    save_audio: bool = True,
    provider: str = "soniox",
    failure_reason: str | None = None,
    failure_detail: str | None = None,
    audio_duration_ms: float | None = None,
    sample_rate: object = None,
    num_channels: object = 1,
    session_meta: dict[str, Any] | None = None,
    upload_later: bool = False,
) -> tuple[TranscribeTask | None, str | None, str | None]:
    """
    Upload recording (unless ``save_audio`` is false) and create a ``TranscribeTask``.

    With ``upload_later`` the task is created at once with the
    ``realtime://audio-pending`` placeholder and nothing is uploaded; the
    caller then runs ``upload_realtime_audio`` (the client gets its text
    without waiting for the upload).

    With ``save_audio`` false nothing is uploaded; the task is a completed
    text-only task whose ``file_url`` is a ``realtime://`` placeholder. A
    ``failure_reason`` stores the task as ``error`` with what was received, so
    a failed session can still be audited and retried. If the upload fails,
    the task is still created (``realtime://missing-audio``, status ``error``)
    so the transcript survives, and the upload error is returned.

    Returns:
        (task, file_url, error_detail)
    """
    file_url: str | None = None
    upload_error: str | None = None
    recording_meta: dict[str, Any] = {}
    pending = upload_later and save_audio and bool(audio)
    if pending:
        recording_meta = {"audio_pending": True, "audio_bytes": len(audio)}
    elif save_audio and audio:
        file_url, upload_error, recording_meta = await _upload_recording(
            user, audio, audio_format, sample_rate, num_channels
        )

    duration_s = _session_duration_seconds(
        audio_duration_ms,
        final_audio_proc_ms,
        total_audio_proc_ms,
    )
    failed = failure_reason is not None
    stored = bool(file_url) or not save_audio or pending
    meta_data: dict[str, Any] = {
        "realtime": True,
        "audio_saved": bool(file_url),
        "audio_format": audio_format,
        "final_audio_proc_ms": final_audio_proc_ms,
        "total_audio_proc_ms": total_audio_proc_ms,
        **recording_meta,
        **(session_meta or {}),
    }
    item: dict[str, Any] = {
        "file_url": file_url
        or (
            REALTIME_AUDIO_PENDING
            if pending
            else "realtime://audio-not-saved"
            if not save_audio
            else "realtime://missing-audio"
        ),
        "tenant_id": user.tenant_id,
        "user_id": str(user.uid),
        "workspace_id": user.workspace_id,
        "provider": provider,
        "model": model,
        "result": transcript or None,
        "audio_duration_seconds": duration_s,
        "task_status": (
            TaskStatusEnum.completed if stored and not failed else TaskStatusEnum.error
        ),
        "meta_data": stamp_meta(meta_data),
        "provider_meta": {
            "provider": provider,
            "model": model,
            "usage": {"audio_duration_seconds": duration_s},
            "realtime": True,
        },
    }
    if failed:
        item.update({
            "failure_stage": "realtime",
            "failure_code": failure_reason,
            "failure_detail": failure_detail,
            "task_report": f"Realtime session failed: {failure_reason}",
        })
    try:
        task = await TranscribeTask.create_item(item)
    except Exception:
        logger.exception("Failed to persist realtime TranscribeTask")
        return None, file_url, upload_error or "Failed to save transcription task"

    if upload_error:
        return task, None, upload_error
    if stored or failed:
        return task, file_url, None
    return task, file_url, "Recorded audio was empty"


def _price_provider(provider: str) -> str:
    """Price a backup like Soniox unless pricing names the backup explicitly."""
    if provider == "soniox":
        return provider
    section = finance.pricing_config().get("transcribe") or {}
    providers = section.get("providers") if isinstance(section, dict) else None
    if isinstance(providers, dict) and isinstance(providers.get(provider), dict):
        return provider
    return "soniox"


async def meter_realtime_session(
    *,
    user_id: str,
    model: str | None,
    final_audio_proc_ms: int | float | None,
    total_audio_proc_ms: int | float | None,
    task_uid: str | None = None,
    workspace_id: str | None = None,
    provider: str = "soniox",
    audio_duration_ms: float | None = None,
    attempt_id: str | None = None,
    attempt_mode: str | None = None,
    subscription: dictation_sub.Subscription | None = None,
    declared: bool = False,
) -> None:
    """
    Meter transcription cost; log failures without failing the session.

    A session saas runs (``subscription``: a keyboard dictation) is not
    charged here: its finish is sent to saas, which draws the user's dictation
    seconds and charges the rest in coins (``dictation_sub``).
    """
    duration_s = _session_duration_seconds(
        audio_duration_ms,
        final_audio_proc_ms,
        total_audio_proc_ms,
    )
    priced_as = _price_provider(provider)
    meta_data: dict[str, Any] = {
        "service": "transcribe",
        "provider": provider,
        "model": model,
        "realtime": True,
        "task_uid": task_uid,
        "audio_duration_seconds": duration_s,
    }
    if attempt_id:
        meta_data["attempt_id"] = attempt_id
        if attempt_mode:
            meta_data["attempt_mode"] = attempt_mode
    if priced_as != provider:
        meta_data["priced_as"] = priced_as
    if declared and attempt_id:
        # A coin link of a dictation saas may keep as an operation: its
        # charge asks saas (one ledger per attempt, see finance).
        meta_data["purpose"] = dictation_sub.PURPOSE
    if subscription is not None:
        await dictation_sub.finish_session(
            subscription, duration_s, meta_data=meta_data, task_uid=task_uid
        )
        return
    amount = finance.estimate_transcribe_cost(
        minutes=duration_s / 60.0,
        provider=priced_as,
    )
    try:
        await finance.meter_cost(
            user_id,
            amount,
            meta_data=meta_data,
            workspace_id=workspace_id,
        )
    except Exception as exc:
        finance.log_metering_failure(task_uid or user_id, exc, kind="realtime")


async def _send_json(websocket: WebSocket, payload: dict[str, Any]) -> None:
    await websocket.send_text(json.dumps(payload))


async def handle_realtime_session(websocket: WebSocket) -> None:
    """Authenticate, bridge to the STT provider, persist recording, and meter usage."""
    try:
        user = authenticate_websocket(websocket)
    except USSOException:
        await websocket.close(code=SONIOX_WS_CLOSE_UNAUTHORIZED)
        return

    if not Settings.soniox_api_key:
        await websocket.accept()
        await _send_json(
            websocket,
            {"type": "error", "detail": "SONIOX_API_KEY is not configured"},
        )
        await websocket.close(code=SONIOX_WS_CLOSE_FORBIDDEN)
        return

    await websocket.accept()

    # The session is billed when it ends; refuse it when that bill could not
    # be recorded (overdue debt, no coins or credit left). A session with
    # coins goes on exactly as before. One without coins is refused only after
    # its config is read: a dictation session may be paid from the user's
    # subscription instead (``_run_bridge``).
    no_coins: exceptions.InsufficientFundsError | None = None
    try:
        await finance.check_quota(
            user.uid,
            finance.estimate_transcribe_cost(minutes=1.0),
            workspace_id=user.workspace_id,
        )
    except exceptions.InsufficientFundsError as exc:
        no_coins = exc

    try:
        await _run_bridge(websocket, user, no_coins=no_coins)
    except WebSocketDisconnect:
        logger.info("Realtime client disconnected user=%s", user.uid)
    except Exception:
        logger.exception("Realtime session failed user=%s", user.uid)
        try:
            await _send_json(
                websocket,
                {"type": "error", "detail": GENERIC_FAILURE_DETAIL},
            )
            await websocket.close()
        except Exception:
            logger.debug("Could not send error close to client", exc_info=True)


async def _refuse_no_coins(
    websocket: WebSocket, no_coins: exceptions.InsufficientFundsError
) -> None:
    await _send_json(
        websocket,
        {
            "type": "error",
            "error_code": "insufficient_quota",
            "detail": no_coins.detail,
        },
    )
    await websocket.close(code=SONIOX_WS_CLOSE_PAYMENT_REQUIRED)


async def _read_client_config(
    websocket: WebSocket,
    no_coins: exceptions.InsufficientFundsError | None = None,
) -> dict[str, Any] | None:
    """
    Return the session config, or None when the session is over.

    A user without coins (``no_coins``) who sends no usable config gets the
    coin refusal, as before, not a config error.
    """
    # Handle case where initial audio bytes arrived before or instead of text frame
    while True:
        msg = await websocket.receive()
        if msg["type"] == "websocket.disconnect":
            return None
        text = msg.get("text")
        if text is not None:
            raw_config = text
            break
        # ignore leading binary/ping frames if any
    try:
        client_config = json.loads(raw_config)
    except json.JSONDecodeError:
        if no_coins is not None:
            await _refuse_no_coins(websocket, no_coins)
            return None
        await _send_json(websocket, {"type": "error", "detail": "Invalid JSON config"})
        await websocket.close()
        return None
    if not isinstance(client_config, dict):
        if no_coins is not None:
            await _refuse_no_coins(websocket, no_coins)
            return None
        await _send_json(
            websocket,
            {"type": "error", "detail": "Config must be a JSON object"},
        )
        await websocket.close()
        return None
    return client_config


async def _apply_vocabulary(soniox_config: dict[str, Any], user: UserData) -> list[str]:
    """Add the user's dictation vocabulary to Soniox ``context.terms``."""
    from apps.dictation.services import get_vocabulary_terms, merge_context_terms

    if not user.tenant_id:
        return []
    try:
        terms = await get_vocabulary_terms(
            tenant_id=str(user.tenant_id), user_id=str(user.uid)
        )
    except Exception:
        logger.exception("Failed to load dictation vocabulary user=%s", user.uid)
        return []
    if terms:
        soniox_config["context"] = merge_context_terms(
            soniox_config.get("context"), terms
        )
    return [str(term) for term in terms]


# ----------------------------------------------------------------- session



@dataclass
class LiveShrinkWatch:
    """
    Counts moments when the live text a client shows gets shorter (17 Dec 2026).

    The owner sees a piece of live text vanish for about half a second and come back.
    This measures it without any text: live length = final chars + current partial chars,
    taken once per provider message. A drop of at least ``min_chars`` below the longest
    live text shown so far is a shrink; it ends when the live text is that long again.
    """

    min_chars: int = 3
    finals: int = 0
    partial: int = 0
    peak: int = 0
    shrink_started: float | None = None
    shrink_by: int = 0
    shrinks: int = 0
    max_by: int = 0
    max_ms: float = 0.0
    kinds: dict[str, int] = field(default_factory=dict)

    def apply(self, messages: list[dict[str, Any]], now: float) -> dict[str, Any] | None:
        """Update with one provider message's client messages; return an event or None."""
        had_final = had_partial = False
        for message in messages:
            if message.get("type") == "final":
                self.finals += len(str(message.get("text") or ""))
                self.partial = 0
                had_final = True
            elif message.get("type") == "partial":
                self.partial = len(str(message.get("text") or ""))
                had_partial = True
        if not (had_final or had_partial):
            return None
        live = self.finals + self.partial
        if self.shrink_started is not None:
            if live >= self.peak:
                ms = (now - self.shrink_started) * 1000
                self.max_ms = max(self.max_ms, ms)
                event = {"event": "recovered", "by": self.shrink_by, "ms": round(ms)}
                self.shrink_started = None
                self.peak = live
                return event
            self.shrink_by = max(self.shrink_by, self.peak - live)
            self.max_by = max(self.max_by, self.shrink_by)
            return None
        if live <= self.peak - self.min_chars:
            kind = "final_only" if had_final and not had_partial else (
                "final_and_partial" if had_final else "partial_only"
            )
            self.kinds[kind] = self.kinds.get(kind, 0) + 1
            self.shrinks += 1
            self.shrink_started = now
            self.shrink_by = self.peak - live
            self.max_by = max(self.max_by, self.shrink_by)
            return {"event": "shrink", "by": self.shrink_by, "kind": kind, "live": live}
        self.peak = max(self.peak, live)
        return None

    def summary(self) -> dict[str, Any]:
        return {
            "shrinks": self.shrinks,
            "max_by": self.max_by,
            "max_ms": round(self.max_ms),
            "kinds": dict(self.kinds),
            "open": self.shrink_started is not None,
        }

@dataclass
class _Session:
    """State of one realtime session, shared by the client and provider tasks."""

    websocket: WebSocket
    user: UserData
    session_id: str
    soniox_config: dict[str, Any]
    audio_format: str
    sample_rate: Any
    num_channels: Any
    model: str | None
    save_audio: bool
    language: str
    vocabulary: list[str]
    audio_buffer: AudioBuffer
    replay_buffer: AudioBuffer
    bytes_per_second: float | None
    frame_bytes: int = 1
    final_text_parts: list[str] = field(default_factory=list)
    # Final Soniox words with times from the session start (live_speakers).
    timed_words: list[Any] = field(default_factory=list)
    # The Qalam app names each live link of a recording, so the recording's
    # file task can use what the link covered (live_timeline, compose).
    link_id: str | None = None
    # Session time Soniox made final: (where its stream began, how far it got).
    soniox_span: tuple[float, float] | None = None
    progress: dict[str, Any] = field(
        default_factory=lambda: {"final": None, "total": None}
    )
    received_bytes: int = 0
    shrink_watch: LiveShrinkWatch = field(default_factory=LiveShrinkWatch)
    progress_sent_at: float = 0.0
    replay_overflow: bool = False
    accept_audio: bool = True
    end_requested: bool = False
    # When the client asked to end (monotonic), to time the finish.
    end_requested_at: float | None = None
    client_gone: bool = False
    end_reason: str = "client_end"
    provider: str | None = None
    providers_used: list[str] = field(default_factory=list)
    finalized_ms: float = 0.0
    provider_audio_ms: float = 0.0
    monitor: BacklogMonitor | None = None
    # One id for every request of one client attempt (live link, retries,
    # batch fallback), so the attempt is charged once (owner, 2026-11-12).
    attempt_id: str | None = None
    # "segments": each live link of the attempt carries new audio (the Qalam
    # app's live text while recording), so they add up (owner, 2026-11-13).
    attempt_mode: str | None = None
    # Set when saas runs the session (a keyboard dictation): saas charges it.
    subscription: dictation_sub.Subscription | None = None
    # A session nothing pays above its seconds left ends at this much audio.
    audio_cap_ms: float | None = None
    # The client said ``purpose: "dictation"`` (and is no meeting link).
    declared: bool = False
    first_audio_at: float | None = None
    # The app asked for its cleanup (``cleanup: true``): finished parts are
    # cleaned while the person speaks (apps/dictation/fast_cleanup.py).
    precleaner: Any = None

    def live_audio_ms(self) -> float:
        """Audio so far: measured for raw audio, else the time since it began."""
        received = self.received_ms()
        if received is not None:
            return received
        if self.first_audio_at is None:
            return 0.0
        return (time.monotonic() - self.first_audio_at) * 1000.0

    def record_audio(self, data: bytes) -> None:
        """Keep a received frame; raise ``AudioBufferError`` past the save limit."""
        self.audio_buffer.append(data)
        self.received_bytes += len(data)
        if not self.replay_buffer.enabled or self.replay_overflow:
            return
        try:
            self.replay_buffer.append(data)
        except AudioBufferError:
            # Failover replay is best effort; it must never end the session.
            self.replay_overflow = True
            self.replay_buffer = AudioBuffer(0, enabled=False)
            logger.info(
                "Realtime replay buffer full; failover disabled session=%s",
                self.session_id,
            )

    def audio_snapshot(self) -> bytes | None:
        """All audio received so far, or None when it was not kept."""
        if self.save_audio:
            return self.audio_buffer.getvalue()
        if self.replay_overflow:
            return None
        return self.replay_buffer.getvalue()

    def received_ms(self) -> float | None:
        """Duration of the received raw audio; None for container formats."""
        if not self.bytes_per_second:
            return None
        return self.received_bytes * 1000.0 / self.bytes_per_second


def _first_language(hints: object) -> str:
    if isinstance(hints, list):
        for hint in hints:
            if isinstance(hint, str) and hint.strip():
                return hint.strip()
    return "fa"


async def _open_session(
    websocket: WebSocket,
    user: UserData,
    client_config: dict[str, Any],
    subscription: dictation_sub.Subscription | None = None,
) -> _Session:
    # Read before build_soniox_config filters the client config; never forwarded.
    save_audio = parse_save_audio(client_config)
    soniox_config = build_soniox_config(
        client_config,
        api_key=Settings.soniox_api_key or "",
        client_reference_id=str(user.uid),
    )
    vocabulary = await _apply_vocabulary(soniox_config, user)
    audio_format = str(soniox_config.get("audio_format") or "auto")
    sample_rate = soniox_config.get("sample_rate")
    num_channels = soniox_config.get("num_channels", 1)
    model = soniox_config.get("model")
    bytes_per_second = raw_audio_bytes_per_second(
        audio_format, sample_rate, num_channels
    )
    frame_bytes = 1
    if bytes_per_second:
        frame_bytes = _RAW_BYTES_PER_SAMPLE[audio_format.lower()] * int(num_channels)
    max_bytes = Settings.soniox_rt_max_buffer_bytes
    replay_buffer = AudioBuffer(max_bytes, enabled=not save_audio)
    if bytes_per_second and not save_audio:
        # Raw audio is replayed from the last final word, at most
        # MAX_REPLAY_SECONDS back: keeping only that much (and a margin) lets
        # a long unsaved session fail over at any time.
        ring_bytes = int(
            bytes_per_second * (MAX_REPLAY_SECONDS + REPLAY_MARGIN_SECONDS)
        )
        replay_buffer = AudioBuffer(min(max_bytes, ring_bytes), ring=True)
    attempt_id = clean_attempt_id(client_config.get("attempt_id"))
    session = _Session(
        websocket=websocket,
        user=user,
        session_id=uuid.uuid4().hex[:16],
        soniox_config=soniox_config,
        audio_format=audio_format,
        sample_rate=sample_rate,
        num_channels=num_channels,
        model=str(model) if model is not None else None,
        save_audio=save_audio,
        language=_first_language(soniox_config.get("language_hints")),
        vocabulary=vocabulary,
        audio_buffer=AudioBuffer(max_bytes, enabled=save_audio),
        replay_buffer=replay_buffer,
        bytes_per_second=bytes_per_second,
        frame_bytes=frame_bytes,
        attempt_id=attempt_id,
        attempt_mode=clean_attempt_mode(client_config.get("attempt_mode")),
        subscription=subscription,
        link_id=(
            live_timeline.clean_link_id(client_config.get("link_id"))
            if attempt_id
            else None
        ),
    )
    if client_config.get("cleanup") is True:
        from apps.dictation.fast_cleanup import Precleaner

        session.precleaner = Precleaner(str(user.uid), vocabulary)
    logger.info(
        "Realtime session start session=%s user=%s audio_format=%s sample_rate=%s "
        "channels=%s save_audio=%s vocab_terms=%d attempt=%s attempt_mode=%s link=%s",
        session.session_id,
        user.uid,
        audio_format,
        sample_rate,
        num_channels,
        save_audio,
        len(vocabulary),
        session.attempt_id or "-",
        session.attempt_mode or "-",
        session.link_id or "-",
    )
    return session


async def _send_client(session: _Session, payload: dict[str, Any]) -> None:
    """Send to the client; a vanished client is recorded, never a failure."""
    if session.client_gone:
        return
    try:
        await _send_json(session.websocket, payload)
    except Exception as exc:
        session.client_gone = True
        logger.info(
            "Realtime client unreachable (%s); dropping %s session=%s",
            type(exc).__name__,
            payload.get("type"),
            session.session_id,
        )


async def _close_client(session: _Session, code: int | None = None) -> None:
    if session.client_gone:
        return
    try:
        if code is None:
            await session.websocket.close()
        else:
            await session.websocket.close(code=code)
    except Exception:
        logger.debug(
            "Realtime client already closed session=%s",
            session.session_id,
            exc_info=True,
        )


# ------------------------------------------------------------ client side

_ClientItem = tuple[str, bytes]


def _request_end(session: _Session, queue: asyncio.Queue[_ClientItem]) -> None:
    if session.end_requested:
        return
    session.end_requested = True
    session.end_requested_at = time.monotonic()
    session.accept_audio = False
    queue.put_nowait(("end", b""))


PROGRESS_INTERVAL_S = 0.5


async def _send_progress(session: _Session) -> None:
    """
    Tell the client how much of its audio arrived, at most every half second.

    A phone whose uplink stalls still sees its audio leave (the kernel buffers
    it), so only this answer shows it what the server really heard.
    """
    received = session.received_ms()
    if received is None:
        return
    now = time.monotonic()
    if now - session.progress_sent_at < PROGRESS_INTERVAL_S:
        return
    session.progress_sent_at = now
    await _send_client(session, {"type": "progress", "received_ms": round(received)})


async def _on_client_audio(
    session: _Session, queue: asyncio.Queue[_ClientItem], data: bytes
) -> None:
    if not data:
        # An empty binary frame has always meant end of stream on this socket.
        _request_end(session, queue)
        return
    if not session.accept_audio:
        return
    try:
        session.record_audio(data)
    except AudioBufferError:
        limit = session.audio_buffer.max_bytes
        session.end_reason = "audio_buffer_limit"
        await _send_client(
            session,
            {
                "type": "error",
                "code": "audio_buffer_limit",
                "retryable": False,
                "detail": f"Audio buffer exceeds limit of {limit} bytes",
            },
        )
        _request_end(session, queue)
        return
    queue.put_nowait(("audio", data))
    await _send_progress(session)
    if session.subscription is None:
        return
    if session.first_audio_at is None:
        session.first_audio_at = time.monotonic()
    if session.audio_cap_ms is None:
        return
    if session.live_audio_ms() >= session.audio_cap_ms:
        # The seconds left are used and the user has no coins: end the
        # session as if the client had ended it; ``_finish_session`` says why.
        logger.info(
            "dictation_sub.exhausted user=%s session=%s audio_ms=%d",
            session.user.uid,
            session.session_id,
            session.live_audio_ms(),
        )
        over = session.subscription.over
        session.end_reason = SESSION_OVER if over else SUBSCRIPTION_EXHAUSTED
        _request_end(session, queue)


async def _on_client_text(
    session: _Session, queue: asyncio.Queue[_ClientItem], text: str
) -> None:
    if text == "":
        _request_end(session, queue)
        return
    try:
        control = json.loads(text)
    except json.JSONDecodeError:
        await _send_client(
            session,
            {
                "type": "error",
                "code": "invalid_control",
                "detail": "Invalid control JSON",
            },
        )
        return
    if not isinstance(control, dict):
        return
    control_type = control.get("type")
    if control_type == "end":
        _request_end(session, queue)
    elif control_type in {"finalize", "keepalive"}:
        queue.put_nowait((str(control_type), b""))
    else:
        await _send_client(
            session,
            {
                "type": "error",
                "code": "invalid_control",
                "detail": f"Unknown control: {control_type}",
            },
        )


async def _read_client(session: _Session, queue: asyncio.Queue[_ClientItem]) -> None:
    """Read the client socket for the whole session, across provider switches."""
    while True:
        try:
            message = await session.websocket.receive()
        except (WebSocketDisconnect, RuntimeError):
            message = {"type": "websocket.disconnect"}
        if message["type"] == "websocket.disconnect":
            session.client_gone = True
            if not session.end_requested:
                session.end_reason = "client_disconnected"
            queue.put_nowait(("disconnect", b""))
            return
        data = message.get("bytes")
        if data is not None:
            await _on_client_audio(session, queue, data)
            continue
        text = message.get("text")
        if text is not None:
            await _on_client_text(session, queue, text)


async def _guarded_read_client(
    session: _Session, queue: asyncio.Queue[_ClientItem]
) -> None:
    try:
        await _read_client(session, queue)
    except Exception:
        # A reader bug must not leave the provider waiting for audio forever.
        logger.exception("Realtime client reader failed session=%s", session.session_id)
        session.client_gone = True
        session.end_reason = READER_ERROR
        queue.put_nowait(("disconnect", b""))


# ---------------------------------------------------------- provider side


class _ProviderStream(Protocol):
    name: str
    offset_ms: float  # where this stream's audio starts in the session

    def connect(self) -> ws_connect: ...

    async def start(self, ws: ClientConnection) -> None: ...

    async def send_audio(self, ws: ClientConnection, data: bytes) -> None: ...

    async def send_end(self, ws: ClientConnection) -> None: ...

    async def send_control(self, ws: ClientConnection, kind: str) -> None: ...

    def on_message(
        self, payload: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], bool]: ...


class _SonioxStream:
    name = "soniox"

    def __init__(
        self,
        session: _Session,
        *,
        offset_ms: float = 0.0,
        monitor: BacklogMonitor | None = None,
    ) -> None:
        self.session = session
        self.offset_ms = offset_ms
        self.monitor = monitor

    def connect(self) -> ws_connect:
        return websockets.connect(
            Settings.soniox_ws_url,
            additional_headers={"Authorization": f"Bearer {Settings.soniox_api_key}"},
            close_timeout=UPSTREAM_CLOSE_TIMEOUT_SECONDS,
        )

    async def start(self, ws: ClientConnection) -> None:
        self.session.progress = {"final": None, "total": None}
        await ws.send(json.dumps(self.session.soniox_config))

    async def send_audio(self, ws: ClientConnection, data: bytes) -> None:
        await ws.send(data)
        if self.monitor is not None:
            self.monitor.on_audio(len(data))

    async def send_end(self, ws: ClientConnection) -> None:
        await ws.send("")

    async def send_control(self, ws: ClientConnection, kind: str) -> None:
        await ws.send(json.dumps({"type": kind}))

    def on_message(self, payload: dict[str, Any]) -> tuple[list[dict[str, Any]], bool]:
        error_code = payload.get("error_code")
        if error_code is not None:
            # Soniox sends one error and then closes the socket.
            detail = str(payload.get("error_message") or "")
            # Only when nothing arrived: with sound in hand the answer is wrong
            # and the next provider must get that sound.
            no_audio = not self.session.received_bytes and detail.lower().startswith(
                _SONIOX_NO_AUDIO_MESSAGE
            )
            raise RealtimeProviderError(
                self.name,
                NO_AUDIO if no_audio else f"error_{error_code}",
                detail,
                request_fault=_as_int(error_code) in _SONIOX_REQUEST_ERROR_CODES,
            )
        session = self.session
        final_ms = payload.get("final_audio_proc_ms")
        total_ms = payload.get("total_audio_proc_ms")
        if isinstance(final_ms, int | float):
            session.progress["final"] = final_ms
            session.finalized_ms = max(session.finalized_ms, self.offset_ms + final_ms)
            session.soniox_span = (self.offset_ms, self.offset_ms + final_ms)
        if isinstance(total_ms, int | float):
            session.progress["total"] = total_ms
            session.provider_audio_ms = max(
                session.provider_audio_ms, self.offset_ms + total_ms
            )
        if self.monitor is not None:
            self.monitor.on_message(
                total_ms if isinstance(total_ms, int | float) else None
            )
        messages: list[dict[str, Any]] = []
        finished = False
        for message in normalize_soniox_message(payload):
            if message["type"] == "finished":
                finished = True
            else:
                messages.append(message)
        return messages, finished


def _as_int(value: object) -> int | None:
    try:
        return int(str(value))
    except ValueError:
        return None


def _speechmatics_error(payload: dict[str, Any]) -> RealtimeProviderError:
    error_type = str(payload.get("type") or "error")
    return RealtimeProviderError(
        "speechmatics",
        error_type,
        str(payload.get("reason") or ""),
        request_fault=error_type in _SPEECHMATICS_REQUEST_ERROR_TYPES,
    )


def _decode_provider_message(provider: str, raw: object) -> dict[str, Any] | None:
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
    try:
        payload = json.loads(str(text))
    except json.JSONDecodeError:
        logger.warning("Non-JSON %s message ignored", provider)
        return None
    return payload if isinstance(payload, dict) else None


class _SpeechmaticsStream:
    name = "speechmatics"

    def __init__(self, session: _Session, *, offset_ms: float = 0.0) -> None:
        self.session = session
        self.offset_ms = offset_ms
        self.seq_no = 0

    def connect(self) -> ws_connect:
        return websockets.connect(
            SPEECHMATICS_RT_URL,
            additional_headers={
                "Authorization": f"Bearer {Settings.speechmatics_api_key}"
            },
            close_timeout=UPSTREAM_CLOSE_TIMEOUT_SECONDS,
        )

    async def start(self, ws: ClientConnection) -> None:
        session = self.session
        config = build_speechmatics_start_config(
            language=session.language,
            audio_format=session.audio_format,
            sample_rate=session.sample_rate,
            num_channels=session.num_channels,
            additional_vocab=session.vocabulary,
        )
        await ws.send(json.dumps(config))
        try:
            async with asyncio.timeout(START_TIMEOUT_SECONDS):
                async for raw in ws:
                    payload = _decode_provider_message(self.name, raw)
                    if payload is None:
                        continue
                    if payload.get("message") == "Error":
                        raise _speechmatics_error(payload)
                    if payload.get("message") == "RecognitionStarted":
                        logger.info(
                            "Speechmatics recognition started session=%s id=%s",
                            session.session_id,
                            payload.get("id"),
                        )
                        return
        except TimeoutError as exc:
            raise RealtimeProviderError(
                self.name, "start_timeout", "no RecognitionStarted"
            ) from exc
        raise RealtimeProviderError(
            self.name, "upstream_closed", "closed before RecognitionStarted"
        )

    async def send_audio(self, ws: ClientConnection, data: bytes) -> None:
        await ws.send(data)
        self.seq_no += 1

    async def send_end(self, ws: ClientConnection) -> None:
        end = {"message": "EndOfStream", "last_seq_no": self.seq_no}
        await ws.send(json.dumps(end))

    async def send_control(self, ws: ClientConnection, kind: str) -> None:
        del ws  # Speechmatics has no finalize/keepalive equivalent.
        logger.debug(
            "Speechmatics ignores client control %s session=%s",
            kind,
            self.session.session_id,
        )

    def on_message(self, payload: dict[str, Any]) -> tuple[list[dict[str, Any]], bool]:
        kind = payload.get("message")
        if kind == "Error":
            raise _speechmatics_error(payload)
        if kind == "Warning":
            logger.warning(
                "Speechmatics warning type=%s reason=%s session=%s",
                payload.get("type"),
                payload.get("reason"),
                self.session.session_id,
            )
            return [], False
        if kind == "AddTranscript":
            end_time = (payload.get("metadata") or {}).get("end_time")
            if isinstance(end_time, int | float):
                end_ms = self.offset_ms + end_time * 1000.0
                self.session.finalized_ms = max(self.session.finalized_ms, end_ms)
                self.session.provider_audio_ms = max(
                    self.session.provider_audio_ms, end_ms
                )
        messages: list[dict[str, Any]] = []
        finished = False
        for message in normalize_speechmatics_message(payload):
            if message["type"] == "finished":
                finished = True
            else:
                messages.append(message)
        return messages, finished


def _close_detail(exc: ConnectionClosed) -> str:
    rcvd = exc.rcvd
    if rcvd is None:
        return "code=None"
    return f"code={rcvd.code} reason={(rcvd.reason or '')[:200]}"


def _preclean(session: _Session) -> None:
    """Start the cleanup of the finished parts of the text so far (never raises)."""
    if session.precleaner is None:
        return
    try:
        session.precleaner.feed(
            "".join(session.final_text_parts), stopped=session.end_requested
        )
    except Exception:
        logger.exception("Realtime preclean failed session=%s", session.session_id)
        session.precleaner = None


async def _read_provider(
    session: _Session, stream: _ProviderStream, ws: ClientConnection
) -> None:
    """Forward provider results until it finishes; raise when it fails."""
    try:
        async for raw in ws:
            payload = _decode_provider_message(stream.name, raw)
            if payload is None:
                continue
            messages, finished = stream.on_message(payload)
            try:
                shrink = session.shrink_watch.apply(messages, time.monotonic())
                if shrink is not None:
                    logger.info(
                        "realtime.live_shrink session=%s provider=%s %s",
                        session.session_id,
                        stream.name,
                        " ".join(f"{k}={v}" for k, v in shrink.items()),
                    )
            except Exception:
                logger.debug("live shrink watch failed", exc_info=True)
            for message in messages:
                if message["type"] == "final":
                    session.final_text_parts.append(str(message.get("text") or ""))
                    _preclean(session)
                    if stream.name == "soniox" and (
                        session.save_audio or session.link_id
                    ):
                        session.timed_words.extend(
                            live_speakers.timed_words(
                                message.get("tokens") or [], stream.offset_ms
                            )
                        )
                await _send_client(session, _session_times(message, stream.offset_ms))
            if finished:
                return
    except ConnectionClosed as exc:
        raise RealtimeProviderError(
            stream.name, "upstream_closed", _close_detail(exc)
        ) from exc
    raise RealtimeProviderError(
        stream.name,
        "upstream_closed",
        f"code={getattr(ws, 'close_code', None)} before end of transcript",
    )


def _session_times(message: dict[str, Any], offset_ms: float) -> dict[str, Any]:
    """
    Give the client token times from the session start, not this stream's.

    After a failover the new stream starts at ``offset_ms``; the client matches
    word times against its own audio, which counts from the session start.
    """
    tokens = message.get("tokens")
    if not offset_ms or not tokens:
        return message
    shifted = []
    for token in tokens:
        token = dict(token)
        for key in ("start_ms", "end_ms"):
            value = token.get(key)
            if isinstance(value, int | float):
                token[key] = round(offset_ms + value)
        shifted.append(token)
    return {**message, "tokens": shifted}


async def _replay_audio(
    session: _Session, stream: _ProviderStream, ws: ClientConnection, replay: bytes
) -> None:
    if session.bytes_per_second:
        chunk = int(session.bytes_per_second * REPLAY_CHUNK_MS / 1000)
        chunk = max(session.frame_bytes, chunk - chunk % session.frame_bytes)
        pause = REPLAY_CHUNK_MS / 1000 / REPLAY_SPEEDUP if REPLAY_SPEEDUP > 0 else 0.0
    else:
        chunk, pause = CONTAINER_REPLAY_CHUNK_BYTES, 0.0
    for start in range(0, len(replay), chunk):
        await stream.send_audio(ws, replay[start : start + chunk])
        if pause:
            await _replay_sleep(pause)


async def _feed_provider(
    session: _Session,
    stream: _ProviderStream,
    ws: ClientConnection,
    queue: asyncio.Queue[_ClientItem],
    replay: bytes,
) -> None:
    """Replay buffered audio (failover only), then forward live client input."""
    if replay:
        await _replay_audio(session, stream, ws, replay)
    while True:
        try:
            kind, data = await asyncio.wait_for(
                queue.get(), timeout=SONIOX_KEEPALIVE_SECONDS
            )
        except TimeoutError:
            # The client is connected but quiet: keep the provider stream
            # open so its end of stream still gets the final transcript.
            kind, data = "keepalive", b""
        if kind == "audio":
            await stream.send_audio(ws, data)
        elif kind in {"end", "disconnect"}:
            if not session.received_bytes and session.end_reason != READER_ERROR:
                # Ending an empty stream only makes the provider answer 400.
                raise RealtimeProviderError(
                    stream.name,
                    NO_AUDIO,
                    "the client sent no audio",
                    request_fault=True,
                )
            await stream.send_end(ws)
            return
        else:
            await stream.send_control(ws, kind)


def _finish_timeout(session: _Session) -> float:
    """
    Seconds to wait for the end of transcript after end of stream.

    A provider that is behind gets the time to work through the audio it has
    not processed yet (raw audio only; containers cannot be measured).
    """
    received_ms = session.received_ms()
    if received_ms is None:
        return FINISH_TIMEOUT_SECONDS
    backlog_s = max(0.0, received_ms - session.provider_audio_ms) / 1000.0
    return FINISH_TIMEOUT_SECONDS + min(backlog_s, MAX_FINISH_BACKLOG_SECONDS)


async def _await_end_of_transcript(
    session: _Session,
    stream: _ProviderStream,
    reader: asyncio.Task[None],
    feeder: asyncio.Task[None],
) -> None:
    """
    Wait for the reader after the feeder stopped first.

    Either end of stream was sent (the transcript end is due) or a send hit a
    closed socket (the reader holds the provider's Error or close reason).
    """
    feed_error = feeder.exception()
    if feed_error is not None and not isinstance(feed_error, ConnectionClosed):
        raise feed_error
    timeout = UPSTREAM_CLOSE_GRACE_SECONDS if feed_error else _finish_timeout(session)
    done, _ = await asyncio.wait({reader}, timeout=timeout)
    if done:
        return
    if isinstance(feed_error, ConnectionClosed):
        raise RealtimeProviderError(
            stream.name, "upstream_closed", _close_detail(feed_error)
        )
    raise RealtimeProviderError(
        stream.name,
        "finish_timeout",
        f"no end of transcript {timeout:.0f}s after end of stream",
    )


def _log_feeder_bug(session: _Session, feeder: asyncio.Task[None]) -> None:
    """Record a feeder crash that happened after the provider had finished."""
    if not feeder.done() or feeder.cancelled():
        return
    error = feeder.exception()
    if error is not None and not isinstance(error, ConnectionClosed):
        logger.error(
            "Realtime feeder failed after the provider finished session=%s",
            session.session_id,
            exc_info=error,
        )


async def _exchange(
    session: _Session,
    stream: _ProviderStream,
    ws: ClientConnection,
    queue: asyncio.Queue[_ClientItem],
    replay: bytes,
) -> None:
    reader = asyncio.create_task(_read_provider(session, stream, ws))
    feeder = asyncio.create_task(_feed_provider(session, stream, ws, queue, replay))
    try:
        await asyncio.wait({reader, feeder}, return_when=asyncio.FIRST_COMPLETED)
        if not reader.done():
            await _await_end_of_transcript(session, stream, reader, feeder)
        reader.result()
        _log_feeder_bug(session, feeder)
    finally:
        for task in (reader, feeder):
            if not task.done():
                task.cancel()
        await asyncio.gather(reader, feeder, return_exceptions=True)


async def _run_attempt(
    session: _Session,
    stream: _ProviderStream,
    queue: asyncio.Queue[_ClientItem],
    replay: bytes,
) -> None:
    """Stream one provider connection to its end; raise RealtimeProviderError."""
    try:
        async with stream.connect() as ws:
            await stream.start(ws)
            await _exchange(session, stream, ws, queue, replay)
    except ConnectionClosed as exc:
        raise RealtimeProviderError(
            stream.name, "upstream_closed", _close_detail(exc)
        ) from exc
    except InvalidStatus as exc:
        raise RealtimeProviderError(
            stream.name,
            "connect_rejected",
            f"http_status={exc.response.status_code}",
        ) from exc
    except (OSError, TimeoutError, WebSocketException) as exc:
        raise RealtimeProviderError(
            stream.name, "connect_failed", type(exc).__name__
        ) from exc


def _provider_plan(session: _Session) -> list[str]:
    """Order the providers to try: breaker choice first, then the other one."""
    available: list[str] = []
    if Settings.soniox_api_key:
        available.append("soniox")
    if Settings.speechmatics_api_key and speechmatics_supports(
        session.audio_format,
        sample_rate=session.sample_rate,
        num_channels=session.num_channels,
    ):
        available.append("speechmatics")
    if not available:
        return []
    preferred: str = stt_circuit_breaker.get_active_provider()
    if preferred not in available:
        logger.info(
            "Realtime session cannot use %s (audio_format=%s sample_rate=%s or no "
            "key); using %s session=%s",
            preferred,
            session.audio_format,
            session.sample_rate,
            available[0],
            session.session_id,
        )
        preferred = available[0]
    return [preferred, *(p for p in available if p != preferred)]


def _make_stream(
    session: _Session, provider: str, *, offset_ms: float, primary: bool
) -> _ProviderStream:
    if provider == "speechmatics":
        return _SpeechmaticsStream(session, offset_ms=offset_ms)
    monitor = None
    if primary:
        monitor = BacklogMonitor(
            provider="soniox",
            session_id=session.session_id,
            bytes_per_second=session.bytes_per_second,
            breaker=stt_circuit_breaker,
        )
        session.monitor = monitor
    return _SonioxStream(session, offset_ms=offset_ms, monitor=monitor)


def _rebuild_queue_for_failover(
    session: _Session, queue: asyncio.Queue[_ClientItem]
) -> None:
    """Drop queued audio (it is in the replay) and keep pending controls."""
    controls: list[_ClientItem] = []
    while not queue.empty():
        kind, data = queue.get_nowait()
        if kind not in {"audio", "end", "disconnect"}:
            controls.append((kind, data))
    for item in controls:
        queue.put_nowait(item)
    if session.end_requested or session.client_gone:
        queue.put_nowait(("end", b""))


def _failover_replay(
    session: _Session,
    queue: asyncio.Queue[_ClientItem],
    failure: RealtimeProviderError,
    target: str,
) -> tuple[bytes, float] | None:
    """Return (audio to replay, its session offset in ms), or None to give up."""
    skip: str | None = None
    snapshot = session.audio_snapshot()
    # Bytes of the stream before the snapshot (a ring dropped them).
    base = 0 if session.save_audio else session.replay_buffer.base
    offset = base
    if session.client_gone:
        skip = "client_gone"
    elif snapshot is None:
        skip = "replay_buffer_full"
    elif session.bytes_per_second:
        offset = int(session.finalized_ms * session.bytes_per_second / 1000)
        offset = min(base + len(snapshot), offset - offset % session.frame_bytes)
        replay_ms = (base + len(snapshot) - offset) * 1000 / session.bytes_per_second
        if replay_ms > MAX_REPLAY_SECONDS * 1000 or offset < base:
            skip = "replay_too_long"
    elif session.final_text_parts:
        # Container audio cannot be cut at the finalized point.
        skip = "finals_already_sent"
    if skip is not None or snapshot is None:
        logger.info(
            "Realtime failover skipped session=%s from=%s to=%s reason=%s",
            session.session_id,
            failure.provider,
            target,
            skip,
        )
        return None
    offset_ms = (
        offset * 1000 / session.bytes_per_second if session.bytes_per_second else 0.0
    )
    _rebuild_queue_for_failover(session, queue)
    if failure.provider in PROVIDERS and target in PROVIDERS:
        FAILOVER_TOTAL.inc(from_provider=failure.provider, to_provider=target)
    logger.warning(
        "stt.session_failover session=%s from=%s to=%s reason=%s detail=%s "
        "replay_bytes=%d offset_ms=%.0f",
        session.session_id,
        failure.provider,
        target,
        failure.reason,
        failure.detail,
        base + len(snapshot) - offset,
        offset_ms,
    )
    return snapshot[offset - base :], offset_ms


async def _stream_with_failover(session: _Session) -> RealtimeProviderError | None:
    """Run the session on the planned providers; return the last failure, if any."""
    plan = _provider_plan(session)
    if not plan:
        return RealtimeProviderError("soniox", "not_configured", "no provider key")
    queue: asyncio.Queue[_ClientItem] = asyncio.Queue()
    client_task = asyncio.create_task(_guarded_read_client(session, queue))
    last_failure: RealtimeProviderError | None = None
    try:
        for index, provider in enumerate(plan):
            replay, offset_ms = b"", 0.0
            if last_failure is not None:
                prepared = _failover_replay(session, queue, last_failure, provider)
                if prepared is None:
                    break
                replay, offset_ms = prepared
            stream = _make_stream(
                session, provider, offset_ms=offset_ms, primary=index == 0
            )
            session.provider = provider
            session.providers_used.append(provider)
            try:
                await _run_attempt(session, stream, queue, replay)
            except RealtimeProviderError as failure:
                last_failure = failure
                if failure.reason == NO_AUDIO:
                    break
                if not failure.request_fault:
                    stt_circuit_breaker.record_error(failure.provider, failure.reason)
                logger.warning(
                    "Realtime provider failed session=%s provider=%s reason=%s "
                    "detail=%s breaker_counted=%s",
                    session.session_id,
                    failure.provider,
                    failure.reason,
                    failure.detail,
                    not failure.request_fault,
                )
                continue
            stt_circuit_breaker.record_success(provider)
            return None
        return last_failure
    finally:
        client_task.cancel()
        await asyncio.gather(client_task, return_exceptions=True)


def _billable_audio_ms(session: _Session) -> float | None:
    """Session audio for billing; None keeps the Soniox progress rule."""
    if session.providers_used in ([], ["soniox"]):
        return None
    return session.received_ms() or session.provider_audio_ms or None


def _session_progress(
    session: _Session,
) -> tuple[int | float | None, int | float | None]:
    """
    Return final and total audio progress (ms) for the client and the task.

    A Soniox-only session keeps Soniox's own counters (its billing rule uses
    them). After a failover, or on Speechmatics, those counters describe a
    failed attempt or nothing, so report the session-wide positions instead.
    """
    if session.providers_used in ([], ["soniox"]):
        return session.progress.get("final"), session.progress.get("total")
    final = round(session.finalized_ms) if session.finalized_ms else None
    total = round(session.provider_audio_ms) if session.provider_audio_ms else None
    return final, total


def _log_session_end(
    session: _Session, outcome: str, failure_reason: str | None
) -> None:
    received_ms = session.received_ms()
    monitor = session.monitor.summary() if session.monitor is not None else {}
    logger.info(
        "Realtime session end session=%s user=%s provider=%s providers=%s "
        "outcome=%s reason=%s end_reason=%s audio_format=%s sample_rate=%s "
        "received_bytes=%d received_ms=%s transcript_chars=%d %s",
        session.session_id,
        session.user.uid,
        session.provider,
        ",".join(session.providers_used) or "-",
        outcome,
        failure_reason or "-",
        session.end_reason,
        session.audio_format,
        session.sample_rate,
        session.received_bytes,
        round(received_ms) if received_ms is not None else "n/a",
        sum(len(part) for part in session.final_text_parts),
        " ".join(f"{key}={value}" for key, value in monitor.items()),
    )


def _add_live_speakers(
    session: _Session, task: TranscribeTask | None, file_url: str | None, failed: bool
) -> None:
    """Speakers for a saved session that Soniox served from start to end."""
    if task is None or not file_url or failed:
        return
    if set(session.providers_used) == {"soniox"} and session.timed_words:
        live_speakers.start(task, session.timed_words, model=session.model)


# Work that runs after the client has its text (audio upload, speakers, charge).
_AFTER_FINISH: set[asyncio.Task[None]] = set()


def _spawn_after_finish(coro: Coroutine[Any, Any, None]) -> None:
    task = asyncio.create_task(coro)
    _AFTER_FINISH.add(task)
    task.add_done_callback(_AFTER_FINISH.discard)


async def drain_after_finish() -> None:
    """Wait for every after-finish job (tests and shutdown)."""
    while _AFTER_FINISH:
        await asyncio.gather(*list(_AFTER_FINISH), return_exceptions=True)


async def run_after_finish_worker() -> None:
    """App lifespan worker: on shutdown, let after-finish jobs complete."""
    while not await wait_for_shutdown(3600):
        pass
    if _AFTER_FINISH:
        logger.info("Waiting for %d realtime after-finish jobs", len(_AFTER_FINISH))
    await drain_after_finish()
    # saas sessions that are being closed (failed or refused dictations).
    await dictation_sub.drain()


def _ms_since(start: float | None) -> int | None:
    return None if start is None else round((time.monotonic() - start) * 1000)


async def _after_finish(
    session: _Session,
    task: TranscribeTask | None,
    *,
    audio: bytes,
    upload: bool,
    provider: str,
    duration_ms: float | None,
    progress_final: int | float | None,
    progress_total: int | float | None,
    timing: dict[str, int | None],
) -> None:
    """Upload the audio and charge the session, in parallel, after "finished"."""

    async def upload_audio() -> None:
        started = time.monotonic()
        file_url = None
        if upload:
            file_url = await upload_realtime_audio(
                task,
                user=session.user,
                audio=audio,
                audio_format=session.audio_format,
                sample_rate=session.sample_rate,
                num_channels=session.num_channels,
            )
        timing["upload_ms"] = _ms_since(started) if upload else None
        _add_live_speakers(session, task, file_url, False)

    async def charge() -> None:
        started = time.monotonic()
        await meter_realtime_session(
            user_id=str(session.user.uid),
            model=session.model,
            final_audio_proc_ms=progress_final,
            total_audio_proc_ms=progress_total,
            task_uid=str(task.uid) if task is not None else None,
            workspace_id=session.user.workspace_id,
            provider=provider,
            audio_duration_ms=duration_ms,
            attempt_id=session.attempt_id,
            attempt_mode=session.attempt_mode if session.attempt_id else None,
            subscription=session.subscription,
            declared=session.declared,
        )
        timing["meter_ms"] = _ms_since(started)

    try:
        results = await asyncio.gather(upload_audio(), charge(), return_exceptions=True)
    except asyncio.CancelledError:
        # Shutdown ran out of time: say what was left; the reconciler settles a
        # task still waiting for its audio.
        logger.error(  # ruff: ignore[error-instead-of-exception] - no traceback: a cancel is not a bug
            "Realtime after-finish cut off by shutdown session=%s task_uid=%s "
            "upload_done=%s charge_done=%s",
            session.session_id,
            task.uid if task is not None else None,
            "upload_ms" in timing or not upload,
            "meter_ms" in timing,
        )
        raise
    try:
        for result in results:
            if isinstance(result, BaseException):
                logger.error(
                    "Realtime after-finish step failed session=%s task_uid=%s",
                    session.session_id,
                    task.uid if task is not None else None,
                    exc_info=result,
                )
    finally:
        logger.info(
            "Realtime finish timing session=%s task_uid=%s %s",
            session.session_id,
            task.uid if task is not None else None,
            " ".join(f"{key}={value}" for key, value in timing.items()),
        )


async def _send_failure(
    session: _Session,
    provider: str,
    reason: str | None,
    internal_error: bool,
    task: TranscribeTask | None,
) -> None:
    error: dict[str, Any] = {
        "type": "error",
        "code": "internal_error" if internal_error else "provider_error",
        "provider": provider,
        "reason": reason,
        "retryable": True,
        "detail": GENERIC_FAILURE_DETAIL,
    }
    if task is not None:
        error["task_uid"] = str(task.uid)
    await _send_client(session, error)


async def _send_exhausted(session: _Session, task: TranscribeTask | None) -> None:
    error: dict[str, Any] = {
        "type": "error",
        "error_code": SUBSCRIPTION_EXHAUSTED,
        "retryable": False,
        "detail": "The subscription has no seconds left and there are no coins.",
    }
    if session.end_reason == SESSION_OVER:
        # A new dictation can start; this one was closed on the server.
        error.update({
            "error_code": SESSION_OVER,
            "retryable": True,
            "detail": "The session ended on the server; start a new one.",
        })
    if task is not None:
        error["task_uid"] = str(task.uid)
    await _send_client(session, error)


async def _send_finished(
    session: _Session,
    task: TranscribeTask | None,
    file_url: str | None,
    persist_error: str | None,
    progress_final: int | float | None,
    progress_total: int | float | None,
) -> None:
    if persist_error:
        await _send_client(session, {"type": "error", "detail": persist_error})
    finished_msg: dict[str, Any] = {
        "type": "finished",
        "final_audio_proc_ms": progress_final,
        "total_audio_proc_ms": progress_total,
    }
    if task is not None:
        finished_msg["task_uid"] = str(task.uid)
    if file_url:
        finished_msg["file_url"] = file_url
    await _send_client(session, finished_msg)


async def _finish_session(
    session: _Session,
    failure: RealtimeProviderError | None,
    internal_error: bool,
) -> None:
    """
    Tell the client how the session ended as soon as its task exists.

    A completed session gets "finished" right after its task is saved; the
    audio upload, speakers and the charge run after that (the user may go a
    little into debt for that moment; owner, 2026-11-15). A failed session is
    persisted with its audio first, so the error carries a complete record.
    """
    reason = (
        "internal_error" if internal_error else (failure.reason if failure else None)
    )
    detail = failure.detail if failure is not None and not internal_error else None
    failed = reason is not None
    provider = session.provider or "soniox"
    duration_ms = _billable_audio_ms(session)
    progress_final, progress_total = _session_progress(session)
    audio = session.audio_buffer.getvalue()
    upload_later = not failed and session.save_audio and bool(audio)
    timing: dict[str, int | None] = {
        "end_to_provider_done_ms": _ms_since(session.end_requested_at)
    }
    record_started = time.monotonic()
    with contextlib.suppress(Exception):
        logger.info(
            "realtime.live_shrink_summary session=%s user=%s %s",
            session.session_id,
            getattr(session.user, "uid", None),
            json.dumps(session.shrink_watch.summary(), sort_keys=True),
        )

    task, file_url, persist_error = await persist_realtime_session(
        user=session.user,
        audio=audio,
        audio_format=session.audio_format,
        model=session.model,
        transcript="".join(session.final_text_parts),
        final_audio_proc_ms=progress_final,
        total_audio_proc_ms=progress_total,
        save_audio=session.save_audio,
        provider=provider,
        failure_reason=reason,
        failure_detail=detail,
        audio_duration_ms=duration_ms,
        sample_rate=session.sample_rate,
        num_channels=session.num_channels,
        session_meta={
            "session_id": session.session_id,
            "providers": list(session.providers_used),
            "failover": len(session.providers_used) > 1,
            "end_reason": session.end_reason,
            **({"attempt_id": session.attempt_id} if session.attempt_id else {}),
            **({"link_id": session.link_id} if session.link_id else {}),
            **(
                {"attempt_mode": session.attempt_mode}
                if session.attempt_id and session.attempt_mode
                else {}
            ),
            **_saas_session_meta(session),
        },
        upload_later=upload_later,
    )
    if session.attempt_id and session.link_id:
        # Before "finished": the app may send the file task right after it.
        await live_timeline.save(
            user_id=str(session.user.uid),
            attempt_id=session.attempt_id,
            link_id=session.link_id,
            session_id=session.session_id,
            task_uid=str(task.uid) if task is not None else None,
            span=session.soniox_span,
            received_ms=session.received_ms(),
            clean=(
                not failed
                and session.end_reason == "client_end"
                and session.providers_used == ["soniox"]
            ),
            end_reason=session.end_reason,
            providers=list(session.providers_used),
            words=session.timed_words,
        )
    if session.precleaner is not None and task is not None:
        # The cleanup request names this task: only it takes the parts path.
        session.precleaner.finished(str(task.uid))
    timing["record_ms"] = _ms_since(record_started)
    outcome = "completed"
    if failed:
        outcome = NO_AUDIO if reason == NO_AUDIO else "failed"
    if provider in PROVIDERS:
        SESSIONS_TOTAL.inc(provider=provider, outcome=outcome)
    _log_session_end(session, outcome, reason)
    if failed and reason != NO_AUDIO:
        # One ERROR per failed session; an internal error already logged its
        # traceback at ERROR, so its summary line is a warning.
        logger.log(
            logging.WARNING if internal_error else logging.ERROR,
            "Realtime session failed session=%s provider=%s reason=%s detail=%s "
            "providers=%s task_uid=%s trace_id=%s",
            session.session_id,
            provider,
            reason,
            detail,
            ",".join(session.providers_used) or "-",
            task.uid if task is not None else None,
            get_trace_id(),
        )
    close_code: int | None = None
    try:
        if not session.client_gone:
            if failed:
                await _send_failure(session, provider, reason, internal_error, task)
            elif session.end_reason in _PAYMENT_ENDS:
                # The text so far was sent and is kept; the session ends here
                # for payment, so the client gets the reason, not "finished".
                await _send_exhausted(session, task)
                close_code = SONIOX_WS_CLOSE_PAYMENT_REQUIRED
            else:
                await _send_finished(
                    session,
                    task,
                    file_url,
                    persist_error,
                    progress_final,
                    progress_total,
                )
                timing["end_to_finished_ms"] = _ms_since(session.end_requested_at)
            await _close_client(session, close_code)
    finally:
        # Failed sessions were never billed; that stays so.
        if not failed:
            _spawn_after_finish(
                _after_finish(
                    session,
                    task,
                    audio=audio,
                    upload=upload_later,
                    provider=provider,
                    duration_ms=duration_ms,
                    progress_final=progress_final,
                    progress_total=progress_total,
                    timing=timing,
                )
            )


async def _run_bridge(
    websocket: WebSocket,
    user: UserData,
    *,
    no_coins: exceptions.InsufficientFundsError | None = None,
) -> None:
    if no_coins is None:
        client_config = await _read_client_config(websocket)
    else:
        try:
            async with asyncio.timeout(NO_COINS_CONFIG_TIMEOUT_SECONDS):
                client_config = await _read_client_config(websocket, no_coins)
        except TimeoutError:
            await _refuse_no_coins(websocket, no_coins)
            return
    if client_config is None:
        return
    # A keyboard dictation is run by saas, which knows the user's subscription
    # (``dictation_sub``). Any other session, and any failure to open the saas
    # session, is a coin session of this service, as before.
    decision = await dictation_sub.decide(
        str(user.uid),
        user.workspace_id,
        client_config,
        no_coins=no_coins is not None,
        coin_per_second=finance.estimate_transcribe_cost(
            minutes=1 / 60.0, provider=_price_provider("soniox")
        ),
    )
    subscription = decision.subscription
    try:
        message = decision.message()
        if message is not None:
            # Only for a client that declared a purpose; older apps and every
            # other client never get this message. A client that is already
            # gone is found by the session itself, as before.
            with contextlib.suppress(Exception):
                await _send_json(websocket, message)
        if no_coins is not None and (subscription is None or decision.refused):
            await _refuse_no_coins(websocket, no_coins)
            return
        session = await _open_session(websocket, user, client_config, subscription)
        session.declared = decision.declared
        _follow_saas_session(session)
        failure: RealtimeProviderError | None = None
        internal_error = False
        try:
            failure = await _stream_with_failover(session)
        except Exception:
            # Our own bug: keep the recording and never charge it to a provider.
            logger.exception(
                "Realtime session internal error session=%s", session.session_id
            )
            internal_error = True
        # The audio is over. A session that is billed sends its finish to
        # saas after its task is saved; a failed one is closed without units.
        dictation_sub.stop(subscription)
        if subscription is not None:
            subscription.handed_over = failure is None and not internal_error
        await _finish_session(session, failure, internal_error)
    finally:
        dictation_sub.abandon(subscription)


def _saas_session_meta(session: _Session) -> dict[str, Any]:
    saas = session.subscription
    if saas is None:
        return {}
    return {
        "saas_session_id": saas.session_id,
        "billing": "subscription" if saas.billing == "subscription" else "coin",
    }


def _follow_saas_session(session: _Session) -> None:
    """Report the audio to saas while the session runs, and obey its answers."""
    saas = session.subscription
    if saas is None:
        return

    def apply_cap() -> None:
        # With a cap the session ends there (``_on_client_audio``).
        session.audio_cap_ms = (
            None if saas.cap_seconds is None else saas.cap_seconds * 1000.0
        )

    async def changed(_: dictation_sub.Subscription) -> None:
        # saas moved the session to coins (its slot was taken by another
        # session of the user): the app is told, the cap is what saas says.
        apply_cap()
        if saas.billing != "subscription":
            await _send_client(
                session,
                {"type": "session", "billing": "coin", "reason": saas.reason},
            )

    apply_cap()
    saas.units = lambda: session.live_audio_ms() / 1000.0
    saas.on_change = changed
    dictation_sub.start_heartbeat(saas)
