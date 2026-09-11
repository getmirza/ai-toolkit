"""Trusted internal API for Mirza operational events and summaries."""

from __future__ import annotations

import hmac
from datetime import UTC, datetime, timedelta
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Query, status

from server.config import get_settings

from .models import InsightEvent
from .schemas import InsightEventCreate, InsightEventSchema
from .services import summarize_events

router = APIRouter(prefix="/insights", tags=["Insights"])


def require_event_ingest_key(
    x_mirza_events_key: Annotated[str | None, Header()] = None,
) -> None:
    """Allow only configured internal services to read or write event data."""
    expected = get_settings().mirza_events_api_key
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Mirza event ingest is not configured",
        )
    if not x_mirza_events_key or not hmac.compare_digest(
        x_mirza_events_key, expected
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Mirza event ingest key",
        )


@router.post(
    "/events",
    response_model=InsightEventSchema,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_event_ingest_key)],
)
async def create_event(data: InsightEventCreate) -> InsightEvent:
    """Append a privacy-safe event; events are never updated in place."""
    return await InsightEvent.create_item(data.model_dump())


@router.get(
    "/operations",
    dependencies=[Depends(require_event_ingest_key)],
)
async def operations_summary(
    days: Annotated[int, Query(ge=1, le=90)] = 7,
) -> dict:
    """Return the control-room summary for the requested rolling window."""
    since = datetime.now(UTC) - timedelta(days=days)
    events = await InsightEvent.find(InsightEvent.occurred_at >= since).to_list()
    return {
        "from": since,
        "days": days,
        **summarize_events([event.model_dump() for event in events]),
    }
