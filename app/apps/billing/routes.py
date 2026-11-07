"""
Internal billing API for trusted Mirza services (same key as the trace API).

The bot calls it when a finished result could not reach the user, for example
because the user blocked the bot (owner decision, 2026-11-07): the user pays
only for a result they received.
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, status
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
async def refund_task(task_uid: str, body: RefundRequest) -> dict[str, int]:
    """
    Give back every charge of a task whose result never reached its user.

    Safe to repeat: charges already refunded are skipped, so a retry answers
    ``{"refunded": 0}``. A task that is still running cannot be refunded.
    """
    task_status = await refunds.task_status(task_uid)
    if task_status is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "task not found")
    if task_status not in {*refunds.FINISHED, refunds.FAILED}:
        raise HTTPException(status.HTTP_409_CONFLICT, "task is still running")
    refunded = await refunds.refund_task(
        task_uid, reason=body.reason, include_kept=True
    )
    return {"refunded": refunded}
