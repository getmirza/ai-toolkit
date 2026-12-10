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

from apps.library import heal as library_heal
from server.config import Settings
from utils.lifecycle import wait_for_shutdown

from . import compose_run, diarizer, download_retry, realtime, services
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
    tasks = (
        await TranscribeTask
        .find({
            "task_status": TaskStatusEnum.processing.value,
            "transcription_job_id": {"$nin": [None, ""]},
            "updated_at": {"$lt": stale_before},
        })
        .limit(_BATCH_LIMIT)
        .to_list()
    )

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


# A keyed task (made through an Idempotency-Key, see utils/task_routes.py) still
# in "draft" this long after it was made was never started: the create that made
# it died before starting it, and a resend only returns the same task. Long
# enough that a merely slow first start is not run a second time.
NEVER_STARTED_SECONDS = 300


async def start_never_started(*, now: datetime | None = None) -> int:
    """
    Start, exactly once each, keyed tasks whose create died before starting them.

    Only with the queue on: there start_processing leaves "draft" at once, so an
    old draft never started. With it off, start_now may keep "draft" while it
    downloads, so this could run a task twice.
    """
    if not Settings.transcribe_queue_enabled:
        return 0
    now = now or datetime.now(UTC)
    before = now - timedelta(seconds=NEVER_STARTED_SECONDS)
    tasks = (
        await TranscribeTask
        .find({
            "idempotency_key": {"$nin": [None, ""]},  # missing or null: no key
            "task_status": TaskStatusEnum.draft.value,
            "cache_source_uid": {"$in": [None, ""]},
            "created_at": {"$lt": before},
            "meta_data.never_started_claim": {"$exists": False},
        })
        .limit(_BATCH_LIMIT)
        .to_list()
    )
    started = 0
    for task in tasks:
        claimed = await TranscribeTask.get_pymongo_collection().find_one_and_update(
            {
                "uid": task.uid,
                "task_status": TaskStatusEnum.draft.value,
                "meta_data.never_started_claim": {"$exists": False},
            },
            {"$set": {"meta_data.never_started_claim": now}},
        )
        if claimed is None:
            continue  # another pass or replica took it, or it moved on
        task.meta_data = {**(task.meta_data or {}), "never_started_claim": now}
        try:
            await task.start_processing()
        except Exception:
            logger.exception("transcribe.never_started start failed task=%s", task.uid)
            # Release the claim so the next pass tries again.
            await TranscribeTask.get_pymongo_collection().update_one(
                {"uid": task.uid, "task_status": TaskStatusEnum.draft.value},
                {"$unset": {"meta_data.never_started_claim": ""}},
            )
            continue
        started += 1
        logger.warning("transcribe.never_started task=%s started", task.uid)
    return started


# Longer than any compose can run (``compose_run.LIMIT_SECONDS``): a task
# still in that phase after this was cut off by a restart.
COMPOSE_STUCK_SECONDS = 30 * 60
# A compose runs inside this process (there is one). A task last written before
# the process started was cut off by that restart: take it at once.
_PROCESS_STARTED = datetime.now(UTC)


async def restart_stuck_compose(*, now: datetime | None = None) -> int:
    """
    Transcribe the whole file of compose tasks a restart cut off; return how many.

    A compose task (``compose_run``) has no provider job the loop above could
    ask about, so without this it would stay ``processing`` forever.
    """
    now = now or datetime.now(UTC)
    stuck = {
        "task_status": TaskStatusEnum.processing.value,
        "processing_phase": compose_run.PHASE,
    }
    collection = TranscribeTask.get_pymongo_collection()
    before = max(now - timedelta(seconds=COMPOSE_STUCK_SECONDS), _PROCESS_STARTED)
    docs = await collection.find(
        {**stuck, "updated_at": {"$lt": before}}, {"uid": 1}
    ).to_list(length=_BATCH_LIMIT)
    restarted = 0
    for doc in docs:
        claimed = await collection.find_one_and_update(
            {**stuck, "uid": doc["uid"]},
            {"$set": {"processing_phase": "soniox_transcription", "updated_at": now}},
        )
        if claimed is None:
            continue  # another pass or replica took it, or it finished
        task = await TranscribeTask.find_one({"uid": doc["uid"]})
        if task is None:
            continue
        logger.warning("transcribe.compose_interrupted task=%s full_pass", task.uid)
        try:
            await services.run_on_soniox(task)
        except Exception:
            logger.exception("transcribe.compose_restart_failed task=%s", task.uid)
            await services.save_error(task, "compose_interrupted")
        restarted += 1
    return restarted


async def settle_parked_choices(*, now: datetime | None = None) -> dict[str, int]:
    """
    Settle free-tier questions that nobody can finish.

    A claim left in "choosing" longer than the claim timeout (a crash between
    the claim and the free route) goes back to the question, so a re-tap works.
    A question unanswered for the TTL is declined, so it never waits forever,
    even when the bot is gone.
    """
    now = now or datetime.now(UTC)
    collection = TranscribeTask.get_pymongo_collection()
    counts = {"choice_recovered": 0, "choice_expired": 0}

    claim_before = now - timedelta(seconds=Settings.free_choice_claim_timeout_seconds)
    stale = collection.find(
        {
            "fallback_state": "choosing",
            "is_free_fallback": {"$ne": True},
            "fallback_choice_at": {"$lt": claim_before},
        },
        {"uid": 1},
    )
    for doc in await stale.to_list(length=_BATCH_LIMIT):
        released = await collection.find_one_and_update(
            {
                "uid": doc["uid"],
                "fallback_state": "choosing",
                "fallback_choice_at": {"$lt": claim_before},
            },
            {"$set": {"fallback_state": "needs_choice"}},
        )
        if released is not None:
            counts["choice_recovered"] += 1
            logging.warning(
                "free_fallback.choice_recovered task=%s from=choosing to=needs_choice",
                doc["uid"],
            )

    expired_before = now - timedelta(seconds=Settings.free_choice_ttl_seconds)
    unanswered = collection.find(
        {
            "fallback_state": "needs_choice",
            "fallback_asked_at": {"$lt": expired_before},
        },
        {"uid": 1},
    )
    for doc in await unanswered.to_list(length=_BATCH_LIMIT):
        declined = await collection.find_one_and_update(
            {"uid": doc["uid"], "fallback_state": "needs_choice"},
            {"$set": {"fallback_state": "declined"}},
        )
        if declined is None:
            continue
        task = await TranscribeTask.find_one({"uid": doc["uid"]})
        if task is None:
            continue
        # The bot's decline code: a bot that is still alive stays quiet about it.
        await services.save_error(task, services.DECLINED_FREE_CHOICE_CODE)
        counts["choice_expired"] += 1
        logging.warning("free_fallback.choice_expired task=%s", doc["uid"])
    return counts


async def _compose_and_library_pass() -> None:
    try:
        await restart_stuck_compose()
    except Exception:
        logger.exception("Transcribe stuck-compose pass failed")
    await library_heal.run_once()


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
            await start_never_started()
        except Exception:
            logger.exception("Transcribe never-started pass failed")
        await _compose_and_library_pass()
        try:
            settled_choices = await settle_parked_choices()
            if any(settled_choices.values()):
                logger.warning("transcribe.parked_choices_settled %s", settled_choices)
        except Exception:
            logger.exception("Parked free-tier choice pass failed")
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
