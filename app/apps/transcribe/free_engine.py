"""
Free STT fallback: Nemotron Farsi ASR sidecar on local CPU.

The sidecar (``mehdi-hf/nemotron-asr-streaming-farsi``; benchmark RTF
~0.26 on an i5-13500, WER 0.35) exposes an OpenAI-compatible
``POST /audio/transcriptions`` and owns long-audio chunking. Grace-tier
output is not metered (zero cost).
"""

import asyncio
import logging

import httpx

from server.config import Settings
from utils import conditions
from utils.free_fallback.routing import begin_processing

from . import services
from .models import TranscribeTask

logger = logging.getLogger(__name__)

PROVIDER = "nemotron-farsi"


class NemotronAsrEngine:
    """HTTP client for the local Nemotron Farsi ASR sidecar."""

    def __init__(self, base_url: str, *, model: str) -> None:
        """Bind the engine to a sidecar base URL and model id."""
        self.base_url = base_url.rstrip("/")
        self.model = model

    async def transcribe(self, audio: bytes, *, filename: str = "audio") -> str:
        """Return the transcript text for ``audio``."""
        async with httpx.AsyncClient(
            timeout=Settings.free_fallback_job_timeout_seconds
        ) as client:
            resp = await client.post(
                f"{self.base_url}/audio/transcriptions",
                data={"model": self.model, "language": "fa"},
                files={"file": (filename, audio)},
            )
            resp.raise_for_status()
            return str(resp.json().get("text") or "")


def get_engine() -> NemotronAsrEngine:
    """Build the engine from settings (policy guarantees the URL is set)."""
    return NemotronAsrEngine(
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
            text = await engine.transcribe(audio.getvalue())
    except Exception as exc:
        logger.exception("free_fallback.stt_failed task=%s", uid)
        await _fail(task, exc)
        return

    task.provider = PROVIDER
    task.model = engine.model
    task.fallback_state = "completed"
    await services.save_result(task, text, usage_amount=0.0)
    await conditions.get_conditions().release_condition(task.uid)
