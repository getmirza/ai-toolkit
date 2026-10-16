"""
Free TTS fallback: Gooya (Piper) sidecar on local CPU.

The sidecar exposes an OpenAI-compatible ``POST /audio/speech`` that
honours ``response_format`` (mp3/wav/opus), so Piper can be swapped for
pocket-tts-farsi without code changes.
Grace-tier output is not metered (zero cost).
"""

import asyncio
import logging

import httpx
from fastapi_mongo_base.tasks import TaskStatusEnum

from server.config import Settings
from utils.free_fallback.routing import begin_processing

from .models import TextToSpeechTask

logger = logging.getLogger(__name__)

PROVIDER = "gooya-piper"


class GooyaPiperEngine:
    """HTTP client for the local Piper TTS sidecar."""

    def __init__(self, base_url: str, *, model: str, voice: str) -> None:
        """Bind the engine to a sidecar base URL, model, and default voice."""
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.voice = voice

    async def synthesize(
        self, text: str, *, response_format: str = "mp3", speed: float = 1.0
    ) -> bytes:
        """Return audio for ``text`` encoded as ``response_format``."""
        payload = {
            "model": self.model,
            "input": text,
            "voice": self.voice,
            "response_format": response_format,
            "speed": speed,
        }
        async with httpx.AsyncClient(
            timeout=Settings.free_fallback_job_timeout_seconds
        ) as client:
            resp = await client.post(f"{self.base_url}/audio/speech", json=payload)
            resp.raise_for_status()
            return resp.content


def get_engine() -> GooyaPiperEngine:
    """Build the engine from settings (policy guarantees the URL is set)."""
    return GooyaPiperEngine(
        Settings.free_tts_base_url or "",
        model=Settings.free_tts_model,
        voice=Settings.free_tts_voice,
    )


async def run_free_task(uid: str) -> None:
    """Worker handler: synthesize a queued grace-tier TTS task."""
    task = await TextToSpeechTask.get_by_uid(uid)
    if task is None or not await begin_processing(task):
        return
    engine = get_engine()
    try:
        async with asyncio.timeout(Settings.free_fallback_job_timeout_seconds):
            audio = await engine.synthesize(
                task.text, response_format=task.response_format, speed=task.speed
            )
    except Exception as exc:
        logger.exception("free_fallback.tts_failed task=%s", uid)
        task.fallback_state = "failed"
        task.task_status = TaskStatusEnum.error
        await task.save_report(f"free_fallback_failed: {type(exc).__name__}")
        return

    task.result_data = audio
    task.provider = PROVIDER
    task.provider_meta = {"provider": PROVIDER, "model": engine.model, "free": True}
    task.usage_amount = 0.0
    task.fallback_state = "completed"
    task.task_status = TaskStatusEnum.completed
    await task.save_report("Speech generated successfully")
