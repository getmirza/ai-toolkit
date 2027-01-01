"""
Paid economy transcription on the local sidecar (Persian or English).

Same engine as the free grace tier, but for funded users who chose it: it
runs right away instead of waiting in the free queue, and it is metered at
the ``shenava`` per-minute price (one tenth of Soniox). Billing happens only
after a transcript exists, so a failed run costs the user nothing.

The sidecar checks the language first. Persian and English stay here; any
other language goes to Soniox at the Soniox price (the owner's decision,
2026-10-31: the economy models cannot write it at all), and the task's
``meta_data["economy_language"]`` tells the bot to say why. Without enough
credit for Soniox the sidecar writes it with its model for that language, at
the economy price; ``unsupported_language`` is left for languages with none.
"""

import asyncio
import logging

from server.config import Settings
from utils import conditions, task_metrics
from utils.billing import finance
from utils.billing.attempts import attempt_meta

from . import batch_price, diarizer, services
from .free_engine import (
    NoClearSpeechError,
    SidecarAsrEngine,
    SidecarResult,
    UnsupportedLanguageError,
    chosen_models,
    get_engine,
)
from .models import TranscribeTask
from .subtitles import cues_from_words

logger = logging.getLogger(__name__)

STANDARD_PROVIDER = "soniox"


async def process_economy(
    task: TranscribeTask, *, sync: bool = False
) -> TranscribeTask:
    """Transcribe ``task`` on the local sidecar and meter it."""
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
            diarizer.start(task, audio)  # runs while the sidecar transcribes
            result = await _transcribe(task, engine, audio)
    except UnsupportedLanguageError as exc:
        return await services.save_error(
            task,
            "unsupported_language",
            failure_stage="economy_transcription",
            error_message=(
                f"no local model for {exc.language}"
                + ("" if chosen_models(task) else "; not enough credit for standard")
            ),
        )
    except NoClearSpeechError as exc:
        logger.warning("economy.no_clear_speech task=%s %s", task.uid, exc)
        return await services.save_error(
            task,
            "no_clear_speech",
            failure_stage="economy_transcription",
            error_message=str(exc),
        )
    except Exception as exc:
        logger.exception("economy.stt_failed task=%s", task.uid)
        return await services.save_error(
            task,
            f"economy_transcription_failed: {type(exc).__name__}",
            failure_stage="economy_transcription",
        )

    if isinstance(result, str):
        return await _move_to_standard(task, result, sync=sync)

    text, duration, words = result.text, result.duration, result.words
    task.model = result.model
    task.meta_data = {**(task.meta_data or {}), "stt_language": result.language}
    if duration <= 0:
        duration = float(task.audio_duration or 0)
    if duration > 0:
        task.audio_duration_seconds = duration
    cost = batch_price.transcription_cost(
        task,
        finance.estimate_transcribe_cost(
            minutes=duration / 60, provider=services.ECONOMY_PROVIDER
        ),
    )
    usage = None
    try:
        usage = await finance.meter_cost(
            task.user_id,
            cost,
            meta_data={
                "service": "transcribe",
                "provider": services.ECONOMY_PROVIDER,
                "model": result.model,
                "language": result.language,
                "audio_duration_ms": int(duration * 1000),
                "task_uid": task.uid,
                **batch_price.meter_meta(task),
                **attempt_meta(task),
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
        cues=cues_from_words(words),
        speaker_info=speaker_info,
    )
    diarizer.follow_up(saved, finish_speakers)
    await conditions.get_conditions().release_condition(task.uid)
    return saved


async def _transcribe(
    task: TranscribeTask, engine: SidecarAsrEngine, audio: bytes
) -> SidecarResult | str:
    """Transcribe locally, or return the language the standard model must write."""
    if options := chosen_models(task):
        # These models were asked for by name: no other tier takes their place.
        return await engine.transcribe_result(audio, **options)
    try:
        return await engine.transcribe_result(audio)
    except UnsupportedLanguageError as exc:
        if exc.seconds > 0:
            # The credit check for Soniox needs the real length, not a guess.
            task.audio_duration_seconds = exc.seconds
        if await services._check_and_deduct_quota(task, STANDARD_PROVIDER):
            return exc.language
    return await engine.transcribe_result(audio, any_language=True)


async def _move_to_standard(
    task: TranscribeTask, language: str, *, sync: bool
) -> TranscribeTask:
    """Send a task in another language to Soniox; the caller checked the credit."""
    logger.warning(
        "economy.other_language task=%s language=%s -> %s",
        task.uid, language, STANDARD_PROVIDER,
    )  # fmt: skip
    task.meta_data = {**(task.meta_data or {}), "economy_language": language}
    task.provider = STANDARD_PROVIDER
    task_metrics.mark_started(task, provider=STANDARD_PROVIDER)
    return await services.run_on_soniox(task, sync=sync)
