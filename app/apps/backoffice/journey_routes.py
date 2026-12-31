"""Back-office API of one person's journey. Mounted at /backoffice/journeys."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Path, Response

from . import journey
from .access import Admin, require_backoffice
from .audit import access_log, record

router = APIRouter(prefix="/backoffice/journeys", tags=["Backoffice"])
READ_PEOPLE = require_backoffice("read", human_only=True)
UserId = Annotated[str, Path(min_length=1, max_length=64)]


@router.get("/{user_id}")
async def get_journey(
    user_id: UserId,
    response: Response,
    admin: Admin = Depends(READ_PEOPLE),
    day: date | None = None,
) -> dict[str, Any]:
    """Return what one person did on one day, and which days have activity."""
    response.headers["Cache-Control"] = "no-store"
    with access_log("journeys.detail", admin) as log:
        await record(admin, "view_journey", f"user:{user_id}")
        data = await journey.journey(user_id, day, datetime.now(UTC))
        log["rows"] = len(data["items"])
    return data
