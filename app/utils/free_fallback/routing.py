"""Credit-exhaustion interception: move an unfunded task to the free queue."""

import logging
from enum import StrEnum
from typing import Protocol

from fastapi_mongo_base.tasks import TaskStatusEnum

from utils.redis_client import get_redis

from . import queue
from .policy import (
    FREE_FALLBACK_NOTICE,
    FREE_FALLBACK_TIER,
    PENDING_STATES,
    Capability,
    FallbackState,
    admission_scope,
    backlog_alerts,
    is_enabled,
)
from .worker import get_worker

logger = logging.getLogger(__name__)


class RouteResult(StrEnum):
    """Outcome of offering a task to the free fallback tier."""

    queued = "queued"
    disabled = "disabled"


class FreeFallbackTask(Protocol):
    """Stored task with fallback fields (see FreeFallbackFieldsMixin)."""

    uid: str
    user_id: str
    workspace_id: str | None
    task_status: TaskStatusEnum
    is_free_fallback: bool
    fallback_tier: str | None
    fallback_state: FallbackState | None
    fallback_notice: str | None

    async def save_report(self, report: str, **kwargs: object) -> None:
        """Persist the report, log it, and emit task signals."""


def _log_admission(
    job: queue.FreeFallbackJob, admission: queue.Admission | None
) -> None:
    """Log where a job went; warn when a backlog threshold is reached."""
    if admission is None:
        logger.info(
            "free_fallback.admitted capability=%s task=%s scope=%s state=in_process",
            job.capability,
            job.task_uid,
            job.scope,
        )
        return
    logger.info(
        "free_fallback.admitted capability=%s task=%s scope=%s state=%s"
        " queue_depth=%s scope_waiting=%s",
        job.capability,
        job.task_uid,
        job.scope,
        admission.state,
        admission.queue_depth,
        admission.scope_waiting,
    )
    for alert in backlog_alerts(
        queue_depth=admission.queue_depth, scope_waiting=admission.scope_waiting
    ):
        logger.warning(
            "free_fallback.%s capability=%s task=%s scope=%s"
            " queue_depth=%s scope_waiting=%s",
            alert,
            job.capability,
            job.task_uid,
            job.scope,
            admission.queue_depth,
            admission.scope_waiting,
        )


async def _admit(job: queue.FreeFallbackJob) -> None:
    """Admit to Redis; run in-process (still bounded) if Redis is unusable."""
    redis = get_redis()
    if redis is not None:
        try:
            admission = await queue.admit(redis, job)
        except Exception:
            logger.exception("free_fallback.admit_failed task=%s", job.task_uid)
        else:
            _log_admission(job, admission)
            return
    _log_admission(job, None)
    get_worker().submit_local(job)


def is_offered(task: object, capability: Capability) -> bool:
    """Tell whether ``route_task`` would accept this task, without side effects."""
    denied = getattr(task, "fallback_denied", False) is True
    return not denied and is_enabled(capability)


async def route_task(task: FreeFallbackTask, capability: Capability) -> RouteResult:
    """
    Offer an unfunded task to the free tier.

    Call this where a service would otherwise fail with insufficient quota.
    ``queued``: the task is accepted and persisted with the grace-tier
    notice; the caller returns it unchanged. If its workspace (else user)
    already has a task in the free queue, it waits in line behind it and
    is never rejected. ``disabled``: the caller keeps its quota error path (also the
    outcome for API-key callers, see ``fallback_denied``).
    """
    if not is_offered(task, capability):
        return RouteResult.disabled

    task.is_free_fallback = True
    task.fallback_tier = FREE_FALLBACK_TIER
    task.fallback_state = "queued"
    task.fallback_notice = FREE_FALLBACK_NOTICE
    task.task_status = TaskStatusEnum.init
    await task.save_report(FREE_FALLBACK_NOTICE)
    scope = admission_scope(workspace_id=task.workspace_id, user_id=task.user_id)
    await _admit(
        queue.FreeFallbackJob(capability=capability, task_uid=task.uid, scope=scope)
    )
    return RouteResult.queued


async def begin_processing(task: FreeFallbackTask) -> bool:
    """
    Mark a dequeued task as processing; False when it is no longer queued.

    Guards against running a job twice (recovered in-flight entry, duplicate
    enqueue) or running a task that was deleted or finished meanwhile.
    """
    if not task.is_free_fallback or task.fallback_state not in PENDING_STATES:
        return False
    task.fallback_state = "processing"
    task.task_status = TaskStatusEnum.processing
    await task.save_report("free_fallback_processing")
    return True
