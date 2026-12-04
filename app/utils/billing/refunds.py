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
- Order on success: Finance accepts the cancel, then the attempt's accounting
  (``attempts.refunded``, safe to repeat), then the row is marked. A crash or a
  failed write in between leaves the row open; the next pass repeats all three.
- Load control: ``finance.cancel_usage`` shares a circuit breaker (after five
  unanswered requests in a row no cancel is sent for a minute), waits get
  jitter, and one sweep touches at most ``SWEEP_MAX_ROWS`` rows.
- ``refund_task_outcome`` says "refunded", "pending" or "needs_review"; the
  bot's route (``POST /billing/tasks/{uid}/refund``) turns it into 200, 503
  or 409 so a caller never announces a refund that did not happen.
- Only tasks whose status is "error" are refunded; a finished task keeps its
  charge, and the sweep then stops checking it.
- Nothing here ever raises into the task: a failed refund is logged and tried
  again by the next sweep.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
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
# One sweep touches at most this many charge rows (a long outage must not
# make every sweep a burst of requests).
SWEEP_MAX_ROWS = 100
# Part of it kept for refunds already decided (pending, kept or old), so newer
# failed tasks cannot use the whole budget every sweep.
SWEEP_RESERVED_SHARE = 0.2
SWEEP_RESERVED_MIN_BUDGET = 5  # below this the whole budget keeps the normal order
# A refund whose reversal was saved by an old saas is replayed with null contract
# fields for ever. When saas is clearly new (it has answered with the contract),
# a row that still gets no contract after this many tries or this long is sent
# to a person.
CONTRACT_MISSING_TRIES = 6
CONTRACT_MISSING_AFTER = timedelta(hours=24)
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
    """Wait before the next try: doubling per failed round, with jitter, capped."""
    # Clamp the exponent first: a huge count must not overflow the duration.
    exponent = min(max(attempts - 1, 0), 16)
    delay = timedelta(
        seconds=finance.jitter(RETRY_BASE_DELAY.total_seconds() * 2**exponent)
    )
    if retry_after:
        delay = max(delay, timedelta(seconds=min(retry_after, 86_400)))
    return min(delay, RETRY_MAX_DELAY)


def _contract_missing(row: dict[str, Any], now: datetime) -> tuple[int, datetime, bool]:
    """
    Count a try without the refund contract; say if the row must go to a person.

    Returns ``(tries, first_seen, escalate)``. Escalation needs saas to be clearly
    new (it has answered with the contract): then a row that still gets none
    after ``CONTRACT_MISSING_TRIES`` tries or ``CONTRACT_MISSING_AFTER`` has a
    reversal saved before the contract, and asking again never helps.
    """
    tries = int(row.get("contract_missing_tries") or 0) + 1
    since = row.get("contract_missing_since")
    first = _aware(since) if since else now
    late = tries >= CONTRACT_MISSING_TRIES or now - first >= CONTRACT_MISSING_AFTER
    return tries, first, finance.contract_seen() and late


def _log_not_done(
    state: str,
    row: dict[str, Any],
    task_uid: str,
    error_code: str | None,
    status_code: int | None,
    attempts: int,
    amounts: dict[str, str],
) -> None:
    """Write the structured warning of a refund that is not done."""
    if error_code == "reversal_predates_contract":
        _log().warning(
            "billing.refund_reversal_predates_contract task=%s usage=%s: reversal "
            "predates the contract: reconcile manually",
            task_uid,
            row["_id"],
        )
    elif error_code == "refund_contract_missing" and not finance.contract_seen():
        _log().warning(
            "billing.refund_contract_missing task=%s usage=%s: saas refund contract "
            "missing: deploy saas first (the refund waits, it is not done)",
            task_uid,
            row["_id"],
        )
    # No secrets and no user content: ids, status and the saas error code only.
    _log().warning(
        "billing.refund_%s trace=%s task=%s usage=%s status=%s error_code=%s "
        "attempts=%s amount=%s service=%s returned=%s manual=%s unusable=%s",
        state,
        get_trace_id() or row.get("trace_id"),
        task_uid,
        row["_id"],
        status_code,
        error_code,
        attempts,
        row.get("amount"),
        row.get("service"),
        amounts.get("returned"),
        amounts.get("manual"),
        amounts.get("unusable"),
    )


async def _not_done(
    row: dict[str, Any], task_uid: str, exc: Exception, now: datetime
) -> str:
    """Keep a refund Finance did not accept as pending or needs_review."""
    if isinstance(exc, finance.RefundNotDoneError):
        retryable, status_code = exc.retryable, exc.status_code
        error_code, retry_after = finance.safe_code(exc.error_code), exc.retry_after
    else:  # an unexpected error: try again later, keep the stack trace
        _log().exception("billing.refund_failed task=%s usage=%s", task_uid, row["_id"])
        retryable, status_code, error_code, retry_after = (
            True,
            None,
            type(exc).__name__,
            None,
        )
    amounts = getattr(exc, "amounts", None) or {}
    missing: tuple[int, datetime] | None = None
    if error_code == "refund_contract_missing":
        tries, first, escalate = _contract_missing(row, now)
        missing = (tries, first)
        if escalate:
            retryable, error_code = False, "reversal_predates_contract"
    if amounts and row.get("attempt_id"):
        from utils.billing import attempts

        # Only what really came back leaves the attempt's charge (idempotent).
        if not await attempts.partly_refunded(row, amounts["returned"]):
            retryable, status_code, error_code, retry_after, amounts = (
                True,
                None,
                "attempt_ledger",
                None,
                {},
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
    if missing:
        update["contract_missing_tries"], update["contract_missing_since"] = missing
    if amounts:  # saas recorded the cancel but part of it needs a person
        update["refund_returned_amount"] = amounts["returned"]
        update["refund_manual_amount"] = amounts["manual"]
        update["refund_unusable_amount"] = amounts["unusable"]
    try:
        await _ledger().update_one(
            {"_id": row["_id"], "refunded_at": None}, {"$set": update}
        )
    except Exception:
        _log().exception("billing.refund_state_not_saved usage=%s", row["_id"])
    REFUND_PROBLEMS.inc(outcome=state)
    _log_not_done(state, row, task_uid, error_code, status_code, attempts, amounts)
    return state


@dataclass(frozen=True)
class RefundOutcome:
    """
    What a refund pass achieved for one task, in rows.

    ``outcome`` is "needs_review" if any row waits for a person, else
    "pending" if any row is waiting for its next try, else "refunded" (also
    when the task had nothing to refund).
    """

    refunded: int = 0
    pending: int = 0
    needs_review: int = 0
    attempted: int = 0  # rows for which a cancel was tried in this pass
    # Coins that came back / are left for a person, over the rows that need review.
    returned_amount: str = "0"
    manual_amount: str = "0"
    unusable_amount: str = "0"

    @property
    def owed_amount(self) -> str:
        """Coins still owed to the user: those left for a person plus the unusable."""
        owed = _dec(self.manual_amount) + _dec(self.unusable_amount)
        return format(owed.normalize(), "f") if owed else "0"

    @property
    def outcome(self) -> str:
        """Name the worst state of the task's rows."""
        if self.needs_review:
            return NEEDS_REVIEW
        return PENDING if self.pending else REFUNDED

    @property
    def rows(self) -> int:
        """Charge rows this pass looked at."""
        return self.refunded + self.pending + self.needs_review


async def _refund_row(
    row: dict[str, Any], task_uid: str, reason: str, now: datetime
) -> str:
    """Refund one charge; return "refunded", "pending" or "needs_review"."""
    try:
        returned = await finance.cancel_usage(row["_id"])
        if row.get("attempt_id"):
            from utils.billing import attempts

            # First the attempt's accounting (safe to repeat), then the row:
            # a crash in between leaves the row open and the next pass repeats
            # the cancel (saas answers with the same reversal) and this call.
            if not await attempts.refunded(row):
                failure = finance.RefundNotDoneError(
                    row["_id"],
                    retryable=True,
                    status_code=None,
                    error_code="attempt_ledger",
                )
                return await _not_done(row, task_uid, failure, now)
        result = await _ledger().update_one(
            {"_id": row["_id"], "refunded_at": None},
            {
                "$set": {
                    "refunded_at": now,
                    "refund_reason": reason,
                    "refund_state": REFUNDED,
                    "next_retry_at": None,
                    **(
                        {"refund_returned_amount": returned}
                        if isinstance(returned, str)
                        else {}
                    ),
                }
            },
        )
    except Exception as exc:
        return await _not_done(row, task_uid, exc, now)
    if not result.modified_count:
        return REFUNDED  # a concurrent pass already recorded it
    logger.warning(
        "billing.refunded task=%s usage=%s amount=%s service=%s reason=%s",
        task_uid,
        row["_id"],
        row.get("amount"),
        row.get("service"),
        reason,
    )
    return "refunded_now"


async def refund_task_outcome(
    task_uid: str,
    *,
    reason: str,
    include_kept: bool = False,
    now: datetime | None = None,
    limit: int | None = None,
) -> RefundOutcome:
    """
    Cancel every charge of ``task_uid`` not refunded yet; say how it went.

    A charge counts as refunded only when Finance accepted its cancel. One
    waiting for its next try is reported as pending without a new request; one
    that needs a person is reported as needs_review (see module doc).

    ``include_kept`` also refunds charges the sweep kept because the task
    finished: the bot asks for it when the finished result never reached the
    user (``POST /billing/tasks/{uid}/refund``, owner decision 2026-11-07).

    ``limit`` stops after that many cancels were tried; the rows left stay
    open (reported as pending) for the next pass.
    """
    now = now or _now()
    query: dict[str, Any] = {"task_uid": task_uid, "refunded_at": None}
    if not include_kept:
        query["kept"] = {"$ne": True}
    rows = await _ledger().find(query).to_list(None)
    refunded = pending = review = attempted = 0
    for row in rows:
        if row.get("refund_state") == NEEDS_REVIEW:
            review += 1
        elif (retry_at := row.get("next_retry_at")) and _aware(retry_at) > now:
            pending += 1
        elif limit is not None and attempted >= limit:
            pending += 1  # over the budget of this pass: left for the next one
        else:
            attempted += 1
            state = await _refund_row(row, task_uid, reason, now)
            refunded += state == "refunded_now"
            pending += state == PENDING
            review += state == NEEDS_REVIEW
    returned = manual = unusable = Decimal(0)
    # Over every row of the task: a fully refunded row and a partial one both count.
    async for row in _ledger().find({"task_uid": task_uid}):
        returned += _dec(row.get("refund_returned_amount"))
        if row.get("refund_state") == NEEDS_REVIEW and row.get("refunded_at") is None:
            manual += _dec(row.get("refund_manual_amount"))
            unusable += _dec(row.get("refund_unusable_amount"))
    return RefundOutcome(
        refunded,
        pending,
        review,
        attempted,
        format(returned.normalize(), "f") if returned else "0",
        format(manual.normalize(), "f") if manual else "0",
        format(unusable.normalize(), "f") if unusable else "0",
    )


async def refund_task(
    task_uid: str,
    *,
    reason: str,
    include_kept: bool = False,
    now: datetime | None = None,
) -> int:
    """Cancel the charges of ``task_uid``; return how many were refunded now."""
    outcome = await refund_task_outcome(
        task_uid, reason=reason, include_kept=include_kept, now=now
    )
    return outcome.refunded


def _dec(value: object) -> Decimal:
    try:
        number = Decimal(str(value))
    except (ArithmeticError, ValueError):
        return Decimal(0)
    return number if number.is_finite() and number >= 0 else Decimal(0)


def _aware(moment: datetime) -> datetime:
    """Return ``moment`` with a time zone (a driver may hand it back naive UTC)."""
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


async def complete_manual_credit(usage_uid: str, *, note: str = "") -> bool:
    """
    Close a refund a person has finished by hand. Return False if it was not open.

    Only a ``needs_review`` row can be completed. The rest of the attempt's
    charge is released first (safe to repeat), then the row is marked refunded.
    """
    row = await _ledger().find_one({
        "_id": usage_uid,
        "refund_state": NEEDS_REVIEW,
        "refunded_at": None,
    })
    if row is None:
        return False
    if row.get("attempt_id"):
        from utils.billing import attempts

        if not await attempts.refunded(row):
            return False
    result = await _ledger().update_one(
        {"_id": usage_uid, "refund_state": NEEDS_REVIEW, "refunded_at": None},
        {
            "$set": {
                "refunded_at": _now(),
                "refund_reason": "manual_credit",
                "refund_state": REFUNDED,
                "refund_note": note[:200],
            }
        },
    )
    _log().warning(
        "billing.refund_manual_completed usage=%s task=%s", usage_uid, row["task_uid"]
    )
    return bool(result.modified_count)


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


def reserved_rows(budget: int) -> int:
    """Return how many cancels of a sweep are reserved for decided (pending) refunds."""
    if budget < SWEEP_RESERVED_MIN_BUDGET:
        return 0
    return int(budget * SWEEP_RESERVED_SHARE)


async def _sweep_due(
    ledger: Ledger,
    now: datetime,
    budget: int,
    tried: set[str],
    counts: dict[str, int],
) -> int:
    """Retry due pending refunds, most overdue first; return the budget left."""
    due = (
        await ledger
        .find({
            "refunded_at": None,
            "refund_state": PENDING,
            "next_retry_at": {"$lte": now},
        })
        .sort("next_retry_at", 1)
        .limit(BATCH_LIMIT)
        .to_list(None)
    )
    for row in due:
        if budget <= 0 or finance.cancel_breaker_wait() > 0:
            break
        if row["_id"] in tried:
            continue
        tried.add(row["_id"])
        budget -= 1
        state = await _refund_row(row, row["task_uid"], "retry", now)
        counts["retried"] += state == "refunded_now"
    return budget


async def sweep_once(now: datetime | None = None) -> dict[str, int]:
    """
    Refund failed tasks the fast path missed; stop checking finished ones.

    One sweep tries at most ``SWEEP_MAX_ROWS`` cancels, in this order, so no
    row starves:

    1. a reserved share (``SWEEP_RESERVED_SHARE`` of the budget) goes to refunds
       that are already decided and due (pending ones, kept or old), most
       overdue first;
    2. the rest goes to rows of failed tasks, most overdue first;
    3. whatever is left goes to due refunds again.
    """
    now = now or _now()
    ledger = _ledger()
    counts = {"refunded": 0, "kept": 0, "open": 0, "retried": 0}
    tried: set[str] = set()
    reserve = reserved_rows(SWEEP_MAX_ROWS)
    left = await _sweep_due(ledger, now, reserve, tried, counts)
    budget = SWEEP_MAX_ROWS - reserve + left  # what phase 1 did not use
    rows = (
        await ledger
        .find({
            "refunded_at": None,
            "kept": {"$ne": True},
            "refund_state": {"$ne": NEEDS_REVIEW},
            "created_at": {"$gte": now - SWEEP_LOOKBACK, "$lt": now - SWEEP_GRACE},
            # Only rows that can be tried now: a retry still waiting for its
            # time must not use up the budget or the batch.
            "$or": [{"next_retry_at": None}, {"next_retry_at": {"$lte": now}}],
        })
        # Rows of tasks found still running go to the back (sweep_checked_at), so
        # a pile of them cannot hide a failed row behind the batch limit.
        .sort([("sweep_checked_at", 1), ("next_retry_at", 1), ("created_at", 1)])
        .limit(BATCH_LIMIT)
        .to_list(None)
    )
    status_of: dict[str, str | None] = {}
    for row in rows:
        if budget <= 0 or finance.cancel_breaker_wait() > 0:
            break  # Finance is unreachable or the sweep is big: the next one goes on
        if row["_id"] in tried:
            continue
        task_uid = row["task_uid"]
        if task_uid not in status_of:
            status_of[task_uid] = await task_status(task_uid)
            if status_of[task_uid] in FINISHED:
                result = await ledger.update_many(
                    {"task_uid": task_uid, "refunded_at": None},
                    {"$set": {"kept": True}},
                )
                counts["kept"] += result.modified_count
            elif status_of[task_uid] != FAILED:
                counts["open"] += 1  # still running (or unknown): look again later
                await ledger.update_many(
                    {"task_uid": task_uid, "refunded_at": None},
                    {"$set": {"sweep_checked_at": now}},
                )
        if status_of[task_uid] == FAILED:
            tried.add(row["_id"])
            budget -= 1
            state = await _refund_row(row, task_uid, "sweep", now)
            counts["refunded"] += state == "refunded_now"
    await _sweep_due(ledger, now, budget, tried, counts)
    return counts


async def init_indexes() -> None:
    """Fast lookup by task, and of open rows for the sweep."""
    ledger = _ledger()
    await ledger.create_index([("task_uid", 1)])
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
