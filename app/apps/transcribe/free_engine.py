"""
Free STT fallback: Shenava Koochik ASR sidecar on local CPU.

The sidecar (``stt-shenava`` in the root compose; Persian benchmark WER
0.28, RTF 0.047 with 4 threads on the i5-13500) exposes an OpenAI-compatible
``POST /audio/transcriptions`` and owns decoding and long-audio chunking.
Grace-tier output is not metered (zero cost).
"""

import asyncio
import logging

import httpx

from server.config import Settings
from utils import conditions
from utils.free_fallback.routing import begin_processing

from . import diarizer, services, speakers
from .models import TranscribeTask

logger = logging.getLogger(__name__)

PROVIDER = "shenava-koochik"


class SidecarAsrEngine:
    """HTTP client for the local OpenAI-compatible ASR sidecar."""

    def __init__(self, base_url: str, *, model: str) -> None:
        """Bind the engine to a sidecar base URL and model id."""
        self.base_url = base_url.rstrip("/")
        self.model = model

    async def transcribe(self, audio: bytes, *, filename: str = "audio") -> str:
        """Return the transcript text for ``audio``."""
        text, _ = await self.transcribe_with_duration(audio, filename=filename)
        return text

    async def transcribe_with_duration(
        self, audio: bytes, *, filename: str = "audio"
    ) -> tuple[str, float]:
        """Return the transcript text and the decoded audio length in seconds."""
        text, duration, _ = await self.transcribe_with_words(audio, filename=filename)
        return text, duration

    async def transcribe_with_words(
        self, audio: bytes, *, filename: str = "audio"
    ) -> tuple[str, float, list[dict]]:
        """
        Return the text, the audio length in seconds, and timed words.

        Words are [{"word", "start", "end"}]; an older sidecar without word
        times returns an empty list and everything else still works.
        """
        async with httpx.AsyncClient(
            timeout=Settings.free_fallback_job_timeout_seconds
        ) as client:
            resp = await client.post(
                f"{self.base_url}/audio/transcriptions",
                data={
                    "model": self.model,
                    "language": "fa",
                    "timestamp_granularities[]": "word",
                },
                files={"file": (filename, audio)},
            )
            resp.raise_for_status()
            body = resp.json()
        try:
            duration = float(body.get("duration") or 0.0)
        except (TypeError, ValueError):
            duration = 0.0
        words = body.get("words")
        return (
            str(body.get("text") or ""),
            max(0.0, duration),
            words if isinstance(words, list) else [],
        )


async def transcribe_and_diarize(
    engine: "SidecarAsrEngine", audio: bytes, *, audio_seconds: float
) -> tuple[str, float, list[dict], list[speakers.Turn] | None]:
    """
    Run Shenava and our diarizer on the same audio at the same time.

    Returns (text, duration, words, turns). ``turns`` is None when diarizing
    is not wanted (short audio) or failed; a diarizer problem never fails the
    transcription.
    """
    if not diarizer.wanted(audio_seconds):
        text, duration, words = await engine.transcribe_with_words(audio)
        return text, duration, words, None
    (text, duration, words), turns = await asyncio.gather(
        engine.transcribe_with_words(audio),
        diarizer.diarize(
            audio, limit_seconds=diarizer.wait_seconds(audio_seconds or 3600)
        ),
    )
    return text, duration, words, turns


def get_engine() -> SidecarAsrEngine:
    """Build the engine from settings (policy guarantees the URL is set)."""
    return SidecarAsrEngine(
        Settings.free_stt_base_url or "", model=Settings.free_stt_model
    )


async def _fail(task: TranscribeTask, exc: BaseException) -> None:
    task.fallback_state = "failed"
    await services.save_error(task, f"free_fallback_failed: {type(exc).__name__}")


async def run_free_task(uid: str) -> None:
    """Worker handler: transcribe a queued grace-tier task."""
    task = await TranscribeTask.get_by_uid(uid)
    if task is None or not await begin_processing(task):
        return
    engine = get_engine()
    try:
        async with asyncio.timeout(Settings.free_fallback_job_timeout_seconds):
            if services.is_social_video_url(task.file_url):
                await services._prepare_x_video(task)
            audio = await task.file_content()
            text, duration, words, turns = await transcribe_and_diarize(
                engine, audio.getvalue(), audio_seconds=task.audio_duration
            )
    except Exception as exc:
        logger.exception("free_fallback.stt_failed task=%s", uid)
        await _fail(task, exc)
        return

    task.provider = PROVIDER
    task.model = engine.model
    task.fallback_state = "completed"
    if duration > 0 and not task.audio_duration_seconds:
        task.audio_duration_seconds = duration
    await services.save_result(
        task,
        text,
        usage_amount=0.0,
        speaker_info=services.sidecar_speaker_info(
            words, turns, audio_seconds=task.audio_duration, engine=PROVIDER
        ),
    )
    await conditions.get_conditions().release_condition(task.uid)
