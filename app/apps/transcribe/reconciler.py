"""
Finish transcription jobs whose Soniox webhook never arrived.

Source: 2026-10 task data. Completion depended only on Soniox calling our public
webhook; when that call failed (ConnectTimeout, SSO 5xx surfaced as 401) the task
stayed ``processing`` for 33-66 minutes or forever, so long files looked broken.
This loop asks Soniox for the job status instead, so the webhook becomes an
optimisation and not a single point of failure.

Idempotent: ``process_transcription_webhook`` ignores tasks already completed, so
a late webhook and a reconcile pass cannot flip or re-bill a result.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Literal

from fastapi_mongo_base.tasks import TaskStatusEnum
from soniox.types import TranscriptionJobStatus, TranscriptionWebhook

from server.config import Settings
from utils.lifecycle import wait_for_shutdown

from . import diarizer, download_retry, realtime, services
from .models import TranscribeTask

logger = logging.getLogger(__name__)

Outcome = Literal["completed", "failed", "pending", "expired"]
_BATCH_LIMIT = 50


def _age_seconds(task: TranscribeTask, now: datetime) -> float:
    created = task.created_at.replace(tzinfo=None)
    return (now.replace(tzinfo=None) - created).total_seconds()


async def reconcile_task(
    task: TranscribeTask, *, now: datetime | None = None
) -> Outcome:
    """Settle one ``processing`` task from the Soniox job state."""
    now = now or datetime.now(UTC)
    soniox = services.get_soniox_client()
    job = await soniox.get_transcription_job_async(task.transcription_job_id)

    if job.status == TranscriptionJobStatus.COMPLETED:
        await services.process_transcription_webhook(
            task, TranscriptionWebhook(id=job.id, status=job.status)
        )
        return "completed"
    if job.status == TranscriptionJobStatus.ERROR:
        if await download_retry.retry_as_bytes(task, job):
            return "pending"
        await services.save_error(
            task, "transcription_job_failed", error_message=job.error_message
        )
        return "failed"
    if _age_seconds(task, now) > Settings.transcribe_reconcile_max_age_seconds:
        await services.save_error(task, "transcription_timeout")
        return "expired"
    return "pending"


async def reconcile_once(*, now: datetime | None = None) -> dict[str, int]:
    """Reconcile every stale ``processing`` task once; return outcome counts."""
    now = now or datetime.now(UTC)
    stale_before = now - timedelta(seconds=Settings.transcribe_reconcile_stale_seconds)
    tasks = await TranscribeTask.find(
        {
            "task_status": TaskStatusEnum.processing.value,
            "transcription_job_id": {"$nin": [None, ""]},
            "updated_at": {"$lt": stale_before},
        }
    ).limit(_BATCH_LIMIT).to_list()

    counts: dict[str, int] = {}
    for task in tasks:
        try:
            outcome = await reconcile_task(task, now=now)
        except Exception:
            logger.exception("Transcribe reconcile failed for task %s", task.uid)
            outcome = "pending"
        counts[outcome] = counts.get(outcome, 0) + 1
        if outcome in {"completed", "failed", "expired"}:
            logger.warning(
                "transcribe.reconciled task=%s outcome=%s", task.uid, outcome
            )
    return counts


async def run_transcribe_reconciler() -> None:
    """App lifespan worker: periodically settle stuck transcription tasks."""
    if not Settings.transcribe_reconcile_enabled:
        return
    interval = max(10.0, Settings.transcribe_reconcile_interval_seconds)
    while not await wait_for_shutdown(interval):
        try:
            await reconcile_once()
        except Exception:
            logger.exception("Transcribe reconcile pass failed")
        try:
            if settled := await diarizer.settle_abandoned():
                logger.warning("transcribe.speakers_settled count=%s", settled)
        except Exception:
            logger.exception("Transcribe speaker settle pass failed")
        try:
            if lost := await realtime.settle_pending_audio():
                logger.error("transcribe.realtime_audio_lost count=%s", lost)
        except Exception:
            logger.exception("Realtime pending-audio settle pass failed")
