"""Internal API for request events (same key as the Insights API)."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Body, Depends, HTTPException, Query, status
from fastapi.responses import PlainTextResponse

from apps.insights.routes import require_event_ingest_key
from utils.tracing import sanitize_trace_id

from . import services
from .schemas import RequestEventCreate

router = APIRouter(
    prefix="/trace",
    tags=["Trace"],
    dependencies=[Depends(require_event_ingest_key)],
)


@router.post("/events", status_code=status.HTTP_202_ACCEPTED)
async def write_events(
    events: Annotated[list[RequestEventCreate], Body(max_length=100)],
) -> dict[str, int]:
    """Append up to 100 events from a trusted service."""
    return {"written": await services.record(events)}


@router.get("/resolve")
async def resolve(
    handle: Annotated[str, Query(min_length=1, max_length=220)],
) -> dict[str, list[str]]:
    """Map a trace id, 8-char code, task/purchase uid, case or message URI."""
    return {"trace_ids": await services.resolve(handle)}


@router.get("/{trace_id}", response_model=None)
async def read_trace(
    trace_id: str,
    output: Annotated[Literal["text", "json"], Query(alias="format")] = "text",
) -> PlainTextResponse | dict:
    """Events of a trace and its child traces, oldest first."""
    clean = sanitize_trace_id(trace_id)
    if clean is None:
        raise HTTPException(status_code=422, detail="trace_id must be a UUID")
    events = await services.events_for(clean)
    if output == "json":
        return {"trace_id": clean, "events": events}
    return PlainTextResponse(services.render(events))
