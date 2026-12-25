"""
Hedge a slow Soniox job on a short voice with the Shenava sidecar.

On 2026-10-29 Soniox took 4 min 13 s on a 23 s voice while our side took 2 s.
For short audio, if the Soniox job has not finished after
``TRANSCRIBE_HEDGE_AFTER_SECONDS``, the same file also goes to Shenava; the
first transcript to *claim* the task is the one the user gets.

Rules:
  * One winner: ``claim`` is an atomic update on ``completion_claim``. The
    Soniox webhook claims too; the loser writes nothing and bills nothing.
  * The user pays for what they got: a Shenava win is metered at the
    economy (Shenava) price.
  * The hedge never makes things worse: if Shenava fails or loses, the
    Soniox job carries on exactly as before.
"""

from __future__ import annotations

import asyncio
import logging

from fastapi_mongo_base.tasks import TaskStatusEnum

from server.config import Settings
from utils import conditions
from utils.billing import finance
from utils.billing.attempts import attempt_meta
from utils.tracing import trace_scope

from . import batch_price
from .models import TranscribeTask
from .subtitles import cues_from_words

logger = logging.getLogger(__name__)
SHENAVA = "shenava"
SONIOX = "soniox"
_DONE = {TaskStatusEnum.completed.value, TaskStatusEnum.error.value}
_background: set[asyncio.Task[None]] = set()
# Tasks whose hedge is running: a Soniox error webhook then waits for it.
running: set[str] = set()


def _status(task: TranscribeTask) -> str:
    value = task.task_status
    return str(getattr(value, "value", value))


def wanted(task: TranscribeTask) -> bool:
    """
    Tell whether to hedge: a short standard-tier voice, hedge and Shenava on.

    Never for the batch lane: it is in no hurry (see batch_price.py).
    """
    seconds = task.audio_duration
    return bool(
        Settings.transcribe_hedge_after_seconds > 0
        and not batch_price.is_batch(task)
        and Settings.free_stt_base_url
        and task.provider == SONIOX
        and 0 < seconds <= Settings.transcribe_hedge_max_audio_seconds
    )


def schedule(task: TranscribeTask) -> None:
    """Start the hedge timer for a submitted Soniox job (never raises)."""
    try:
        if not wanted(task):
            return
        job = asyncio.get_running_loop().create_task(_hedge(task.uid))
        _background.add(job)
        job.add_done_callback(_background.discard)
    except Exception:
        logger.warning("stt_hedge not scheduled task=%s", task.uid, exc_info=True)


async def claim(uid: str, winner: str) -> bool:
    """
    Atomically become the one source of this task's result.

    Repeatable by the same winner (a retried Soniox webhook after a failed
    transcript fetch must still get through).
    """
    result = await TranscribeTask.get_pymongo_collection().update_one(
        {
            "uid": uid,
            "task_status": {"$nin": list(_DONE)},
            "completion_claim": {"$in": [None, winner]},
        },
        {"$set": {"completion_claim": winner}},
    )
    return result.matched_count == 1


async def _load(uid: str) -> TranscribeTask | None:
    return await TranscribeTask.find_one({"uid": uid})


def _event(task: TranscribeTask, status: str, detail: str) -> None:
    try:
        from apps.trace.services import emit

        emit(
            "transcribe.hedge",
            trace_id=(task.meta_data or {}).get("trace_id"),
            status=status,
            refs=[f"task:{task.uid}"],
            detail=detail,
        )
    except Exception:
        logger.debug("hedge trace event failed", exc_info=True)


async def _hedge(uid: str) -> None:
    await asyncio.sleep(Settings.transcribe_hedge_after_seconds)
    task = await _load(uid)
    if task is None or _status(task) in _DONE:
        return
    with trace_scope((task.meta_data or {}).get("trace_id")):
        running.add(uid)
        try:
            await _race(task)
        except Exception as exc:
            logger.warning("stt_hedge failed task=%s", uid, exc_info=True)
            _event(task, "fail", f"shenava {type(exc).__name__}; soniox continues")
            running.discard(uid)
            await _apply_held_soniox_error(uid)
        finally:
            running.discard(uid)


async def _apply_held_soniox_error(uid: str) -> None:
    """Apply a Soniox error that arrived while the hedge was running."""
    from . import services

    task = await _load(uid)
    if task is None or _status(task) in _DONE:
        return
    message = (task.meta_data or {}).get("held_soniox_error")
    if message:
        await services.process_error_webhook(task, str(message))


async def _race(task: TranscribeTask) -> None:
    from . import services
    from .free_engine import get_engine

    waited = Settings.transcribe_hedge_after_seconds
    logger.warning(
        "stt_hedge started task=%s soniox_job=%s after_s=%s",
        task.uid, task.transcription_job_id, waited,
    )  # fmt: skip
    engine = get_engine()
    async with asyncio.timeout(Settings.free_fallback_job_timeout_seconds):
        audio = await task.file_content()
        # Hedged clips are short (TRANSCRIBE_HEDGE_MAX_AUDIO_SECONDS), so they
        # get sentence times but no diarizer run: all speaker 1.
        # Another language (422) or too little text raises: Soniox keeps going.
        result = await engine.transcribe_result(audio.getvalue())
    text, duration, words = result.text, result.duration, result.words
    if not await claim(task.uid, SHENAVA):
        _event(task, "skip", "soniox finished first")
        return
    task = await _load(task.uid) or task
    if duration <= 0:
        duration = float(task.audio_duration or 0)
    if duration > 0:
        task.audio_duration_seconds = duration
    cost = finance.estimate_transcribe_cost(minutes=duration / 60, provider=SHENAVA)
    usage = None
    try:
        usage = await finance.meter_cost(
            task.user_id,
            cost,
            meta_data={
                "service": "transcribe",
                "provider": SHENAVA,
                "model": result.model,
                "audio_duration_ms": int(duration * 1000),
                "task_uid": task.uid,
                "hedged_soniox_job": task.transcription_job_id,
                **attempt_meta(task),
            },
            workspace_id=task.workspace_id,
        )
    except Exception as exc:
        finance.log_metering_failure(task.uid, exc, kind="hedge")
    task.model = result.model
    task.meta_data = {**(task.meta_data or {}), "served_by": SHENAVA, "hedged": True}
    await services.save_result(
        task,
        text,
        float(usage.amount) if usage else cost,
        usage.uid if usage else None,
        cues=cues_from_words(words),
        speaker_info=services.sidecar_speaker_info(
            words, None, audio_seconds=duration, engine=SHENAVA
        ),
    )
    await conditions.get_conditions().release_condition(task.uid)
    logger.warning("stt_hedge won task=%s", task.uid)
    _event(task, "ok", f"shenava won after soniox ran {int(waited)}s+")
