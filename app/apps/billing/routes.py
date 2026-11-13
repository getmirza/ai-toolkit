"""
Internal billing API for trusted Mirza services (same key as the trace API).

The bot calls it when a finished result could not reach the user, for example
because the user blocked the bot (owner decision, 2026-11-07): the user pays
only for a result they received.
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from apps.insights.routes import require_event_ingest_key
from utils.billing import refunds

router = APIRouter(
    prefix="/billing",
    tags=["Billing"],
    dependencies=[Depends(require_event_ingest_key)],
)


class RefundRequest(BaseModel):
    """Why the task is refunded; one fixed reason for now."""

    reason: Literal["undelivered"]


@router.post("/tasks/{task_uid}/refund")
async def refund_task(task_uid: str, body: RefundRequest) -> JSONResponse:
    """
    Give back every charge of a task whose result never reached its user.

    Safe to repeat: charges already refunded are skipped, so a retry answers
    ``{"outcome": "refunded", "refunded": 0}``. A task that is still running
    cannot be refunded (409). A refund Finance has not accepted yet answers
    503 ``{"outcome": "pending"}`` with ``Retry-After`` (the sweep keeps
    trying); one that needs a person answers 409 ``{"outcome": "needs_review"}``.
    """
    task_status = await refunds.task_status(task_uid)
    if task_status is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "task not found")
    if task_status not in {*refunds.FINISHED, refunds.FAILED}:
        raise HTTPException(status.HTTP_409_CONFLICT, "task is still running")
    result = await refunds.refund_task_outcome(
        task_uid, reason=body.reason, include_kept=True
    )
    payload = {
        "outcome": result.outcome,
        "refunded": result.refunded,
        "pending": result.pending,
        "needs_review": result.needs_review,
        # Coins that came back / are left for a person (rows that need review).
        "returned_amount": result.returned_amount,
        "manual_amount": result.manual_amount,
        "unusable_amount": result.unusable_amount,
        # What is still owed to the user: left for a person + not spendable.
        "owed_amount": result.owed_amount,
    }
    if result.outcome == refunds.REFUNDED:
        return JSONResponse(payload)
    if result.outcome == refunds.PENDING:
        # Not refunded yet: the caller must not tell anyone it was.
        return JSONResponse(
            payload,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            headers={"Retry-After": "60"},
        )
    return JSONResponse(payload, status_code=status.HTTP_409_CONFLICT)
