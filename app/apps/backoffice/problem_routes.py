"""Back-office API of user problems. Mounted at /backoffice/problems."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any, Literal

import httpx
from fastapi import APIRouter, Depends, HTTPException, Path, Query, status
from pydantic import BaseModel, StringConstraints

from . import problem_source, problems, shortfalls, word_misses
from .access import Admin, require_backoffice
from .audit import access_log, record
from .sources import collection

router = APIRouter(prefix="/backoffice/problems", tags=["Backoffice"])
READ = require_backoffice("read")
# Who met a problem and what they did before it: a signed-in person only.
READ_PEOPLE = require_backoffice("read", human_only=True)
DECIDE = require_backoffice("update", human_only=True)
Surface = Literal["keyboard", "bot", "other", "server"]
Days = Annotated[int, Query(ge=1, le=30)]
Key = Annotated[
    str, Path(max_length=140, pattern=r"^(app|server|task):[^/\x00-\x1f]{1,130}$")
]
EventId = Annotated[str, Path(pattern=r"^[0-9a-f-]{32,36}$")]


class DecisionIn(BaseModel):
    """The decision on one problem; ``state`` null takes it back."""

    state: Literal["fix", "later", "ignore", "fixed"] | None
    note: (
        Annotated[str, StringConstraints(strip_whitespace=True, max_length=500)] | None
    ) = None


@router.get("")
async def list_problems(admin: Admin = Depends(READ), days: Days = 7) -> dict[str, Any]:
    """Problems seen in the period, most affected people first."""
    with access_log("problems.list", admin) as log:
        await record(admin, "list_problems", "problems")
        data = await problems.list_problems(days, datetime.now(UTC))
        log["rows"] = len(data["items"])
    return data


@router.get("/words")
async def list_word_misses(
    admin: Admin = Depends(READ_PEOPLE), days: Days = 7
) -> dict[str, Any]:
    """Where people changed the keyboard's words or it did not help them."""
    with access_log("problems.words", admin) as log:
        await record(admin, "list_word_misses", "problems")
        data = await word_misses.word_misses(days, datetime.now(UTC))
        log["rows"] = sum(len(kind["items"]) for kind in data["kinds"].values())
    return data


@router.get("/shortfalls")
async def list_shortfalls(
    admin: Admin = Depends(READ), days: Days = 7
) -> dict[str, Any]:
    """How often the keyboard fell short: sums by week and released version."""
    with access_log("problems.shortfalls", admin) as log:
        await record(admin, "list_shortfalls", "problems")
        data = await shortfalls.shortfalls(days, datetime.now(UTC))
        log["rows"] = len(data["kinds"]["restored"]["versions"])
    return data


@router.get("/steps/{event_id}")
async def problem_steps(
    event_id: EventId, admin: Admin = Depends(READ_PEOPLE)
) -> dict[str, Any]:
    """Return what the person did just before one report."""
    with access_log("problems.steps", admin) as log:
        await record(admin, "view_problem_steps", f"event:{event_id}")
        row = await collection(problem_source.EVENTS).find_one({"event_id": event_id})
        if row is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "report not found")
        try:
            steps = await problem_source.read_steps(row["issue_id"], event_id)
        except httpx.HTTPError as exc:
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY, "error tracker unavailable"
            ) from exc
        log["rows"] = len(steps or [])
    return {"available": steps is not None, "steps": steps or []}


@router.get("/{key}/people")
async def problem_people(
    key: Key,
    admin: Admin = Depends(READ_PEOPLE),
    days: Days = 7,
    surface: Surface | None = None,
) -> dict[str, Any]:
    """Who met one problem, on which phone, and the newest occurrences."""
    with access_log("problems.people", admin) as log:
        await record(admin, "view_problem", f"problem:{key}")
        data = await problems.problem_people(key, days, datetime.now(UTC), surface)
        log["rows"] = len(data["recent"])
    return data


@router.put("/{key}/decision")
async def decide(
    key: Key, data: DecisionIn, admin: Admin = Depends(DECIDE)
) -> dict[str, Any]:
    """Save, change or take back the decision on one problem."""
    with access_log("problems.decide", admin) as log:
        await record(admin, f"decide_problem:{data.state or 'open'}", f"problem:{key}")
        decision = await problems.decide(
            key, data.state, data.note, admin.user_id, datetime.now(UTC)
        )
        log["rows"] = 1
    return {"key": key, "decision": decision}
