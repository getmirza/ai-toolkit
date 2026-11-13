"""Back-office API (phase 1, read-only except admin notes). Mounted at /backoffice."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Response, status

from server.config import Settings

from . import benchmarks, tasks, users
from .access import Admin, require_backoffice
from .audit import access_log, record
from .models import BackofficeAudit
from .schemas import (
    AuditPage,
    AuditRow,
    Channel,
    NoteIn,
    NoteOut,
    TaskPage,
    TaskType,
    UserPage,
    UserSort,
)
from .sources import utc
from .tasks import TaskFilter

router = APIRouter(prefix="/backoffice", tags=["Backoffice"])
READ = require_backoffice("read")
WRITE = require_backoffice("update")
# Contact data and full task content: a signed-in person only. An API key,
# even an admin one (e.g. mirza-bot), is refused.
REVEAL = require_backoffice("read", human_only=True)
FULL_CONTENT = require_backoffice("read", human_only=True)
# The menu probe: the same read check, for a person only (menus are for people).
PROBE = require_backoffice("read", human_only=True)
PeriodDays = Annotated[int, Query(ge=1, le=365)]
IdPath = Annotated[str, Path(min_length=1, max_length=64)]
Limit = Annotated[int, Query(ge=1, le=200)]


def _now() -> datetime:
    return datetime.now(UTC)


@router.get("/access")
async def access_probe(
    response: Response, admin: Admin = Depends(PROBE)
) -> dict[str, bool]:
    """Tell a signed-in person whether the back-office menu may be shown."""
    response.headers["Cache-Control"] = "no-store"
    with access_log("access", admin) as log:
        log["rows"] = 0
    return {"allowed": True}


@router.get("/summary")
async def summary(admin: Admin = Depends(READ)) -> dict[str, Any]:
    """Users, activity, tasks by type and status, failures and cost."""
    with access_log("summary", admin) as log:
        data = await tasks.summary(_now())
        log["rows"] = 1
    return data


@router.get("/users", response_model=UserPage)
async def list_users(
    admin: Admin = Depends(READ),
    sort: UserSort = "last_active",
    order: Literal["asc", "desc"] = "desc",
    channel: Channel | None = None,
    active_since: datetime | None = None,
    q: Annotated[str | None, Query(max_length=64)] = None,
    period_days: PeriodDays = 30,
    limit: Limit = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> UserPage:
    """Users sorted by coins used in the period (default), tasks or last activity."""
    with access_log("users.list", admin) as log:
        await record(admin, "list_users", "users")
        rows, total, truncated = await users.list_users(
            sort=sort,
            descending=order == "desc",
            limit=limit,
            offset=offset,
            flt=users.UserFilter(
                channel=channel,
                active_since=utc(active_since),
                q=q or None,
            ),
            period_days=period_days,
            now=_now(),
        )
        log["rows"] = len(rows)
    return UserPage(
        items=rows, total=total, limit=limit, offset=offset, truncated=truncated
    )


@router.get("/users/{user_id}")
async def get_user(
    user_id: IdPath,
    admin: Admin = Depends(READ),
    period_days: PeriodDays = 30,
) -> dict[str, Any]:
    """One user: totals, per-type counts, finance and the 20 newest tasks."""
    with access_log("users.detail", admin) as log:
        await record(admin, "view_user", f"user:{user_id}")
        data = await users.user_detail(user_id, period_days=period_days, now=_now())
        if data is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "user not found")
        log["rows"] = len(data["recent_tasks"]) + 1
    return data


@router.post("/users/{user_id}/reveal-contact")
async def reveal_contact(
    user_id: IdPath, response: Response, admin: Admin = Depends(REVEAL)
) -> dict[str, Any]:
    """Return Telegram id, Bale id and phone. The audit row is written first."""
    response.headers["Cache-Control"] = "no-store"
    with access_log("users.reveal_contact", admin) as log:
        await record(admin, "reveal_contact", f"user:{user_id}")
        contact = await users.reveal_contact(user_id)
        log["rows"] = 1
    return contact


@router.get("/contacts")
async def contacts(
    response: Response,
    user_ids: Annotated[str, Query(max_length=6600, description="Comma-separated")],
    admin: Admin = Depends(REVEAL),
) -> dict[str, Any]:
    """Contact handles for up to 100 users (task list). Audited before return."""
    response.headers["Cache-Control"] = "no-store"
    ids = [u.strip() for u in user_ids.split(",") if u.strip()]
    if len(ids) > users.MAX_CONTACT_USERS or any(len(u) > 64 for u in ids):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "too many or bad ids")
    with access_log("users.contacts", admin) as log:
        for user_id in dict.fromkeys(ids):
            await record(admin, "reveal_contact", f"user:{user_id}")
        data = await users.contacts_for(ids)
        log["rows"] = len(data)
    return {"items": data}


@router.get("/tasks", response_model=TaskPage)
async def list_tasks(
    admin: Admin = Depends(READ),
    task_type: Annotated[TaskType | None, Query(alias="type")] = None,
    user_id: Annotated[str | None, Query(max_length=64)] = None,
    task_status: Annotated[str | None, Query(alias="status", max_length=32)] = None,
    channel: Channel | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    before: Annotated[datetime | None, Query(description="Cursor: next_before")] = None,
    before_uid: Annotated[
        str | None, Query(max_length=64, description="Cursor: next_before_uid")
    ] = None,
    limit: Limit = 50,
) -> TaskPage:
    """List tasks of all types, newest first. Page with ``before``."""
    with access_log("tasks.list", admin) as log:
        await record(admin, "list_tasks", "tasks")
        flt = TaskFilter(
            task_type=task_type,
            user_id=user_id,
            status=task_status,
            channel=channel,
            since=utc(since),
            until=utc(until),
        )
        rows, more = await tasks.list_tasks(
            flt, before=utc(before), before_uid=before_uid, limit=limit
        )
        log["rows"] = len(rows)
    last = rows[-1] if more and rows else None
    return TaskPage(
        items=rows,
        next_before=last["created_at"] if last else None,
        next_before_uid=last["uid"] if last else None,
    )


@router.get("/tasks/{task_type}/{uid}")
async def get_task(
    task_type: TaskType, uid: IdPath, admin: Admin = Depends(FULL_CONTENT)
) -> dict[str, Any]:
    """Return the full task view: input, result, timeline, trace, cost, notes."""
    with access_log("tasks.detail", admin) as log:
        await record(admin, "view_task", f"task:{task_type}:{uid}")
        detail = await tasks.task_detail(task_type, uid)
        if detail is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "task not found")
        log["rows"] = 1
    return detail


@router.post(
    "/tasks/{task_type}/{uid}/notes",
    status_code=status.HTTP_201_CREATED,
    response_model=NoteOut,
)
async def add_task_note(
    task_type: TaskType, uid: IdPath, data: NoteIn, admin: Admin = Depends(WRITE)
) -> dict[str, Any]:
    """Add a rating, note and tags to a task. Stored with the admin id and time."""
    with access_log("tasks.note", admin) as log:
        await record(admin, "add_note", f"task:{task_type}:{uid}")
        if await tasks.find_task(task_type, uid) is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "task not found")
        saved = await tasks.add_note(
            task_type,
            uid,
            admin_user_id=admin.user_id,
            rating=data.rating,
            note=data.note,
            tags=data.tags,
        )
        log["rows"] = 1
    return saved


@router.get("/audit", response_model=AuditPage)
async def list_audit(
    admin: Admin = Depends(READ),
    admin_user_id: Annotated[str | None, Query(max_length=64)] = None,
    action: Annotated[str | None, Query(max_length=64)] = None,
    limit: Limit = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> AuditPage:
    """Who viewed or revealed what, newest first."""
    query: dict[str, Any] = {}
    if admin_user_id:
        query["admin_user_id"] = admin_user_id
    if action:
        query["action"] = action
    with access_log("audit.list", admin) as log:
        total = await BackofficeAudit.find(query).count()
        found = (
            await BackofficeAudit
            .find(query)
            .sort("-ts")
            .skip(offset)
            .limit(limit)
            .to_list()
        )
        log["rows"] = len(found)
    items = [
        AuditRow(
            ts=row.ts,
            admin_user_id=row.admin_user_id,
            action=row.action,
            target=row.target,
            trace_id=row.trace_id,
        )
        for row in found
    ]
    return AuditPage(items=items, total=total, limit=limit, offset=offset)


@router.get("/benchmarks")
async def list_benchmarks(admin: Admin = Depends(READ)) -> dict[str, Any]:
    """Bench runs under BACKOFFICE_BENCH_DIR. ``configured`` is false when unset."""
    with access_log("benchmarks.list", admin) as log:
        data = await asyncio.to_thread(
            benchmarks.list_runs, Settings.backoffice_bench_dir
        )
        log["rows"] = len(data["items"])
    return data


@router.get("/benchmarks/{area}/{run_id}")
async def get_benchmark(
    area: str, run_id: str, admin: Admin = Depends(READ)
) -> dict[str, Any]:
    """run.json, score rows and report of one bench run."""
    with access_log("benchmarks.detail", admin) as log:
        data = await asyncio.to_thread(
            benchmarks.read_run, Settings.backoffice_bench_dir, area, run_id
        )
        if data is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "bench run not found")
        log["rows"] = len(data["scores"])
    return data
