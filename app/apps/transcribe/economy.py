"""
Paid economy transcription on the local Shenava sidecar.

Same engine as the free grace tier, but for funded users who chose it: it
runs right away instead of waiting in the free queue, and it is metered at
the ``shenava`` per-minute price (one tenth of Soniox). Billing happens only
after a transcript exists, so a failed run costs the user nothing.
"""

import asyncio
import logging

from server.config import Settings
from utils import conditions, task_metrics
from utils.billing import finance

from . import diarizer, services
from .free_engine import get_engine
from .models import TranscribeTask

logger = logging.getLogger(__name__)


async def process_economy(task: TranscribeTask) -> TranscribeTask:
    """Transcribe ``task`` on the Shenava sidecar and meter it."""
    if not Settings.free_stt_base_url:
        return await services.save_error(
            task,
            "economy_engine_unavailable",
            failure_stage="economy_transcription",
        )
    engine = get_engine()
    task.model = engine.model
    task.processing_phase = "economy_transcription"
    task_metrics.mark_started(task, provider=services.ECONOMY_PROVIDER)
    await task.update_and_emit(processing_phase=task.processing_phase)
    try:
        async with asyncio.timeout(Settings.free_fallback_job_timeout_seconds):
            audio = (await task.file_content()).getvalue()
            diarizer.start(task, audio)  # runs while Shenava transcribes
            text, duration, words = await engine.transcribe_with_words(audio)
    except Exception as exc:
        logger.exception("economy.stt_failed task=%s", task.uid)
        return await services.save_error(
            task,
            f"economy_transcription_failed: {type(exc).__name__}",
            failure_stage="economy_transcription",
        )

    if duration <= 0:
        duration = float(task.audio_duration or 0)
    if duration > 0:
        task.audio_duration_seconds = duration
    cost = finance.estimate_transcribe_cost(
        minutes=duration / 60, provider=services.ECONOMY_PROVIDER
    )
    usage = None
    try:
        usage = await finance.meter_cost(
            task.user_id,
            cost,
            meta_data={
                "service": "transcribe",
                "provider": services.ECONOMY_PROVIDER,
                "model": engine.model,
                "audio_duration_ms": int(duration * 1000),
                "task_uid": task.uid,
            },
            workspace_id=task.workspace_id,
        )
    except Exception as exc:
        # The transcript exists; a billing failure must not withhold it.
        finance.log_metering_failure(task.uid, exc, kind="economy")

    speaker_info, finish_speakers = services.sidecar_speakers(
        task, words, audio_seconds=duration, engine=services.ECONOMY_PROVIDER
    )
    saved = await services.save_result(
        task,
        text,
        float(usage.amount) if usage else cost,
        usage.uid if usage else None,
        speaker_info=speaker_info,
    )
    diarizer.follow_up(saved, finish_speakers)
    await conditions.get_conditions().release_condition(task.uid)
    return saved
