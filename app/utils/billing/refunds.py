"""
Give the coins back when a task fails.

Before (2026-11): a task is charged while it runs (``finance.meter_cost``),
often before its last step. When that last step failed, the task ended in
"error", the user got nothing, and the charge stayed. On 2026-11-04 a 2-page
PDF failed twice after both readings were charged.

Now (owner decision, 2026-11-05): every charge of a task that ends in "error"
is cancelled, so the coins go back to whoever paid (user or workspace).

How:
- After each successful charge that names its task (``meta_data.task_uid``),
  the charge is written to the ``task_charges`` ledger (``remember_charge``).
- When a task becomes final, ``after_final`` refunds it if it failed.
- A background sweep refunds failed tasks the fast path missed (a restart, a
  task failed without a final webhook, Finance briefly down).

Safety:
- Refunding twice is harmless: Finance answers a second cancel of the same
  usage with the first reversal, and a refunded row is marked and skipped.
- A row is marked refunded only after Finance accepted the cancel (2xx).
  A busy or unreachable Finance (503, other 5xx, timeout) leaves the row
  ``refund_state="pending"`` with a ``next_retry_at``; the sweep retries it
  with a growing wait. An answer that will not change (409 ``refund_conflict``,
  401/403, other 4xx) sets ``refund_state="needs_review"``: it is not retried
  and is logged and counted for a person to look at (card 66).
- Only tasks whose status is "error" are refunded; a finished task keeps its
  charge, and the sweep then stops checking it.
- Nothing here ever raises into the task: a failed refund is logged and tried
  again by the next sweep.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any, cast

from pymongo.asynchronous.collection import AsyncCollection

from server.config import Settings
from utils.billing import finance
from utils.lifecycle import wait_for_shutdown
from utils.prom import REGISTRY, Counter
from utils.tracing import get_trace_id

logger = logging.getLogger(__name__)

COLLECTION = "task_charges"
FAILED = "error"
FINISHED = {"completed", "done"}
# The sweep looks at charges this recent; older open rows are left alone.
SWEEP_LOOKBACK = timedelta(days=3)
# A just-failed task is left to the fast path for this long.
SWEEP_GRACE = timedelta(minutes=2)
BATCH_LIMIT = 200
# A pending refund waits RETRY_BASE_DELAY, then twice as long, up to the cap.
RETRY_BASE_DELAY = timedelta(minutes=1)
RETRY_MAX_DELAY = timedelta(minutes=30)
PENDING = "pending"
NEEDS_REVIEW = "needs_review"
REFUNDED = "refunded"

REFUND_PROBLEMS = REGISTRY.register(
    Counter(
        "mirza_toolkit_billing_refund_problems_total",
        "Refunds saas did not accept: pending = will be retried, "
        "needs_review = a person must look.",
        {"outcome": (PENDING, NEEDS_REVIEW)},
    )
)

Ledger = AsyncCollection[dict[str, Any]]


def _log() -> logging.Logger:
    """Return the module logger, re-enabled if ``dictConfig`` disabled it."""
    log = logging.getLogger(__name__)
    log.disabled = False
    return log


def _now() -> datetime:
    return datetime.now(UTC)


def _ledger() -> Ledger:
    """Return the ledger collection (same database as the task collections)."""
    from apps.transcribe.models import TranscribeTask

    model = cast("Any", TranscribeTask)
    return model.get_pymongo_collection().database[COLLECTION]


def _status(task: object) -> str:
    status = getattr(task, "task_status", None)
    return str(getattr(status, "value", status) or "")


async def remember_charge(
    usage: object,
    meta_data: dict | None,
    *,
    user_id: str | None = None,
    charge_key: str | None = None,
) -> None:
    """
    Write a successful charge to the ledger under its task. Never raises.

    A charge of an attempt also keeps its attempt, user and charge key, so a
    refund lowers what the attempt counts as charged (``attempts.refunded``).
    """
    meta = meta_data or {}
    task_uid = meta.get("task_uid")
    usage_uid = getattr(usage, "uid", None)
    if not task_uid or not usage_uid:
        return
    row: dict[str, Any] = {
        "task_uid": str(task_uid),
        "service": meta.get("service"),
        "source": "realtime" if meta.get("realtime") else "batch",
        "amount": float(getattr(usage, "amount", 0) or 0),
        "trace_id": get_trace_id(),
        "created_at": _now(),
        "refunded_at": None,
        "kept": False,
    }
    if meta.get("attempt_id"):
        row.update({
            "attempt_id": meta["attempt_id"],
            "requested_amount": meta.get("attempt_requested"),
            "user_id": user_id,
            "charge_key": charge_key,
        })
    try:
        await _ledger().update_one(
            {"_id": str(usage_uid)}, {"$setOnInsert": row}, upsert=True
        )
    except Exception:
        logger.exception(
            "billing.charge_not_recorded usage=%s task=%s", usage_uid, task_uid
        )


def _retry_delay(attempts: int, retry_after: float | None) -> timedelta:
    """Wait before the next try: doubling per failed round, at least Retry-After."""
    delay = RETRY_BASE_DELAY * 2 ** max(attempts - 1, 0)
    if retry_after:
        delay = max(delay, timedelta(seconds=retry_after))
    return min(delay, RETRY_MAX_DELAY)


async def _not_done(
    row: dict[str, Any], task_uid: str, exc: Exception, now: datetime
) -> None:
    """Keep a refund Finance did not accept as pending or needs_review."""
    if isinstance(exc, finance.RefundNotDoneError):
        retryable, status_code, error_code = (
            exc.retryable,
            exc.status_code,
            exc.error_code,
        )
        retry_after = exc.retry_after
    else:  # an unexpected error: try again later, keep the stack trace
        _log().exception("billing.refund_failed task=%s usage=%s", task_uid, row["_id"])
        retryable, status_code, error_code, retry_after = (
            True,
            None,
            type(exc).__name__,
            None,
        )
    state = PENDING if retryable else NEEDS_REVIEW
    attempts = int(row.get("refund_attempts") or 0) + 1
    update: dict[str, Any] = {
        "refund_state": state,
        "refund_attempts": attempts,
        "last_refund_error": {"status_code": status_code, "error_code": error_code},
        "next_retry_at": (
            now + _retry_delay(attempts, retry_after) if retryable else None
        ),
    }
    try:
        await _ledger().update_one(
            {"_id": row["_id"], "refunded_at": None}, {"$set": update}
        )
    except Exception:
        _log().exception("billing.refund_state_not_saved usage=%s", row["_id"])
    REFUND_PROBLEMS.inc(outcome=state)
    # No secrets and no user content: ids, status and the saas error code only.
    _log().warning(
        "billing.refund_%s trace=%s task=%s usage=%s status=%s error_code=%s "
        "attempts=%s amount=%s service=%s",
        state,
        get_trace_id() or row.get("trace_id"),
        task_uid,
        row["_id"],
        status_code,
        error_code,
        attempts,
        row.get("amount"),
        row.get("service"),
    )


async def refund_task(
    task_uid: str,
    *,
    reason: str,
    include_kept: bool = False,
    now: datetime | None = None,
) -> int:
    """
    Cancel every charge of ``task_uid`` not refunded yet; return how many.

    A charge is counted only when Finance accepted its cancel. One that is
    waiting for its next try, or needs review, is skipped (see module doc).

    ``include_kept`` also refunds charges the sweep kept because the task
    finished: the bot asks for it when the finished result never reached the
    user (``POST /billing/tasks/{uid}/refund``, owner decision 2026-11-07).
    """
    ledger = _ledger()
    now = now or _now()
    query: dict[str, Any] = {
        "task_uid": task_uid,
        "refunded_at": None,
        "refund_state": {"$ne": NEEDS_REVIEW},
        "$or": [{"next_retry_at": None}, {"next_retry_at": {"$lte": now}}],
    }
    if not include_kept:
        query["kept"] = {"$ne": True}
    rows = await ledger.find(query).to_list(None)
    refunded = 0
    for row in rows:
        try:
            await finance.cancel_usage(row["_id"])
        except Exception as exc:
            await _not_done(row, task_uid, exc, now)
            continue
        result = await ledger.update_one(
            {"_id": row["_id"], "refunded_at": None},
            {
                "$set": {
                    "refunded_at": now,
                    "refund_reason": reason,
                    "refund_state": REFUNDED,
                    "next_retry_at": None,
                }
            },
        )
        if not result.modified_count:
            continue  # a concurrent pass already recorded it
        if row.get("attempt_id"):
            from utils.billing import attempts

            await attempts.refunded(row)
        refunded += 1
        logger.warning(
            "billing.refunded task=%s usage=%s amount=%s service=%s reason=%s",
            task_uid,
            row["_id"],
            row.get("amount"),
            row.get("service"),
            reason,
        )
    return refunded


async def after_final(task: object) -> None:
    """Refund a task that just ended in "error". Never raises."""
    if not Settings.refund_failed_tasks_enabled or _status(task) != FAILED:
        return
    try:
        await refund_task(str(getattr(task, "uid", "")), reason="task_failed")
    except Exception:
        logger.exception("billing.refund_pass_failed task=%s", getattr(task, "uid", ""))


def _task_models() -> list[Any]:
    """Task kinds that charge per task (their charges carry ``task_uid``)."""
    from apps.language.promptic.models import PrompticTask
    from apps.language.translate.models import TranslateTask
    from apps.ocr.models import OcrTask
    from apps.transcribe.models import TranscribeTask
    from apps.webpage.models import WebpageTask
    from apps.youtube.models import YoutubeTranscriptTask

    return [
        OcrTask,
        TranscribeTask,
        PrompticTask,
        WebpageTask,
        YoutubeTranscriptTask,
        TranslateTask,
    ]


async def task_status(task_uid: str) -> str | None:
    """Read a task's status from whichever task collection holds it."""
    for model in _task_models():
        row = await model.get_pymongo_collection().find_one(
            {"uid": task_uid}, {"task_status": 1}
        )
        if row:
            # Stored as "error"; some drivers keep "TaskStatusEnum.error".
            return str(row.get("task_status") or "").rsplit(".", 1)[-1]
    return None


async def sweep_once(now: datetime | None = None) -> dict[str, int]:
    """Refund failed tasks the fast path missed; stop checking finished ones."""
    now = now or _now()
    ledger = _ledger()
    rows = (
        await ledger
        .find(
            {
                "refunded_at": None,
                "kept": {"$ne": True},
                "refund_state": {"$ne": NEEDS_REVIEW},
                "created_at": {"$gte": now - SWEEP_LOOKBACK, "$lt": now - SWEEP_GRACE},
            },
            {"task_uid": 1},
        )
        .limit(BATCH_LIMIT)
        .to_list(None)
    )
    counts = {"refunded": 0, "kept": 0, "open": 0, "retried": 0}
    swept = {row["task_uid"] for row in rows}
    for task_uid in sorted(swept):
        status = await task_status(task_uid)
        if status == FAILED:
            counts["refunded"] += await refund_task(task_uid, reason="sweep", now=now)
        elif status in FINISHED:
            result = await ledger.update_many(
                {"task_uid": task_uid, "refunded_at": None}, {"$set": {"kept": True}}
            )
            counts["kept"] += result.modified_count
        else:
            counts["open"] += 1  # still running (or unknown): look again later
    # A refund Finance did not accept is already decided: retry it when due,
    # also when the sweep would skip its row (kept, or older than the lookback).
    due = (
        await ledger
        .find(
            {
                "refunded_at": None,
                "refund_state": PENDING,
                "next_retry_at": {"$lte": now},
            },
            {"task_uid": 1},
        )
        .limit(BATCH_LIMIT)
        .to_list(None)
    )
    for task_uid in sorted({row["task_uid"] for row in due} - swept):
        counts["retried"] += await refund_task(
            task_uid, reason="retry", include_kept=True, now=now
        )
    return counts


async def init_indexes() -> None:
    """Fast lookup by task, and of open rows for the sweep."""
    ledger = _ledger()
    await ledger.create_index([("task_uid", 1)])
    await ledger.create_index([("refunded_at", 1), ("created_at", 1)])
    await ledger.create_index([("refunded_at", 1), ("kept", 1), ("created_at", 1)])
    await ledger.create_index([("refund_state", 1), ("next_retry_at", 1)])


async def run_worker() -> None:
    """App lifespan worker: the refund sweep."""
    if not Settings.refund_failed_tasks_enabled:
        return
    interval = max(30.0, Settings.refund_sweep_interval_seconds)
    while not await wait_for_shutdown(interval):
        try:
            counts = await sweep_once()
            if counts["refunded"] or counts["retried"]:
                logger.warning("billing.refund_sweep %s", counts)
        except Exception:
            logger.exception("billing.refund_sweep failed")
