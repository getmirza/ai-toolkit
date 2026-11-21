"""Back-office API (phase 1, read-only except admin notes). Mounted at /backoffice."""

from __future__ import annotations

import asyncio
import csv
import io
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Response, status
from fastapi.responses import FileResponse

from server.config import Settings

from . import benchmarks, listening, prejudgment, problems, tasks, users
from .access import Admin, require_backoffice
from .audit import access_log, record
from .models import BackofficeAudit
from .schemas import (
    AuditPage,
    AuditRow,
    Channel,
    ListeningRatingIn,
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
# Listening: audio and ratings belong to a signed-in person, never to a key.
LISTEN_AUDIO = require_backoffice("read", human_only=True)
LISTEN_RATE = require_backoffice("update", human_only=True)
PeriodDays = Annotated[int, Query(ge=1, le=365)]
IdPath = Annotated[str, Path(min_length=1, max_length=64)]
Limit = Annotated[int, Query(ge=1, le=200)]


def _now() -> datetime:
    return datetime.now(UTC)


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


def _listening_samples(run_id: str) -> list[dict[str, str]]:
    samples = listening.read_samples(Settings.backoffice_listening_dir, run_id)
    if samples is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "listening run not found")
    return samples


@router.get("/listening")
async def list_listening(admin: Admin = Depends(READ)) -> dict[str, Any]:
    """Blind listening runs with the caller's progress. Off when the dir is unset."""
    with access_log("listening.list", admin) as log:
        runs = await asyncio.to_thread(
            listening.list_run_ids, Settings.backoffice_listening_dir
        )
        configured = bool(Settings.backoffice_listening_dir)
        done = listening.progress(await listening.my_ratings(admin.user_id), list(runs))
        items = [
            {"run_id": run_id, "total": len(samples), "done": done[run_id]}
            for run_id, samples in runs.items()
        ]
        log["rows"] = len(items)
    return {"configured": configured, "items": items}


@router.get("/listening/{run_id}")
async def get_listening(run_id: str, admin: Admin = Depends(READ)) -> dict[str, Any]:
    """Return the samples (id and reference text only) with the caller's own scores."""
    with access_log("listening.detail", admin) as log:
        samples = await asyncio.to_thread(_listening_samples, run_id)
        await record(admin, "view_listening", f"listening:{run_id}")
        mine = {
            r.sample_id: r for r in await listening.my_ratings(admin.user_id, run_id)
        }
        items = []
        for sample in samples:
            row = mine.get(sample["sample_id"])
            items.append({
                **sample,
                "naturalness": row.naturalness if row else None,
                "intelligibility": row.intelligibility if row else None,
                "note": row.note if row else None,
                "verdict": row.verdict if row else None,
                "best": bool(row and row.best),
            })
        done = sum(1 for s in samples if listening.is_done(mine.get(s["sample_id"])))
        log["rows"] = len(items)
    return {"run_id": run_id, "total": len(items), "done": done, "samples": items}


async def _listening_evidence(run_id: str, sample_id: str) -> prejudgment.Evidence:
    return await asyncio.to_thread(
        listening.assistant_evidence,
        Settings.backoffice_listening_dir,
        run_id,
        sample_id,
    )


@router.get("/listening/{run_id}/prejudgment/{sample_id}")
async def listening_prejudgment(
    run_id: str, sample_id: str, admin: Admin = Depends(LISTEN_AUDIO)
) -> prejudgment.PrejudgmentView | None:
    """Read the signed-in judge's draft review and the shared proposal."""
    evidence = await _listening_evidence(run_id, sample_id)
    return await prejudgment.get_proposal(evidence, admin.user_id, False)


@router.post("/listening/{run_id}/prejudgment/{sample_id}")
async def generate_listening_prejudgment(
    run_id: str, sample_id: str, admin: Admin = Depends(LISTEN_RATE)
) -> prejudgment.PrejudgmentView | None:
    """Generate a draft based on the actual recording and reference."""
    evidence = await _listening_evidence(run_id, sample_id)
    return await prejudgment.get_proposal(evidence, admin.user_id, True)


@router.put("/listening/{run_id}/prejudgment/{sample_id}/{version}")
async def save_listening_prejudgment(
    run_id: str,
    sample_id: str,
    version: str,
    data: prejudgment.ReviewIn,
    admin: Admin = Depends(LISTEN_RATE),
) -> prejudgment.ReviewIn:
    """Save a private confirmation or correction separately from scores."""
    evidence = await _listening_evidence(run_id, sample_id)
    return await prejudgment.review_proposal(evidence, admin.user_id, version, data)


@router.get("/listening/{run_id}/audio/{sample_id}")
async def get_listening_audio(
    run_id: str, sample_id: str, admin: Admin = Depends(LISTEN_AUDIO)
) -> FileResponse:
    """Stream one listed sample. No audit row per file (86 plays); the log has it."""
    with access_log("listening.audio", admin) as log:
        path = await asyncio.to_thread(
            listening.audio_path, Settings.backoffice_listening_dir, run_id, sample_id
        )
        if path is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "sample not found")
        log["rows"] = 1
    return FileResponse(
        path,
        media_type="audio/mpeg",
        headers={"Cache-Control": "private, max-age=600"},
    )


@router.put("/listening/{run_id}/ratings/{sample_id}")
async def rate_listening(
    run_id: str,
    sample_id: str,
    data: ListeningRatingIn,
    admin: Admin = Depends(LISTEN_RATE),
) -> dict[str, Any]:
    """Replace the caller's scores for one sample. The audit row holds no note."""
    with access_log("listening.rate", admin) as log:
        samples = await asyncio.to_thread(_listening_samples, run_id)
        if sample_id not in {s["sample_id"] for s in samples}:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "sample not found")
        await record(admin, "rate_listening", f"listening:{run_id}:{sample_id}")
        row = await listening.save_rating(
            admin.user_id,
            run_id,
            sample_id,
            naturalness=data.naturalness,
            intelligibility=data.intelligibility,
            note=data.note,
            verdict=data.verdict,
            best=data.best,
        )
        log["rows"] = 1
    return {
        "sample_id": sample_id,
        "naturalness": row.naturalness,
        "intelligibility": row.intelligibility,
        "note": row.note,
        "verdict": row.verdict,
        "best": row.best,
    }


@router.get("/listening/{run_id}/export")
async def export_listening(run_id: str, admin: Admin = Depends(READ)) -> Response:
    """Return the caller's scores as CSV, one row per sample in form order."""
    with access_log("listening.export", admin) as log:
        samples = await asyncio.to_thread(_listening_samples, run_id)
        await record(admin, "export_listening", f"listening:{run_id}")
        mine = {
            r.sample_id: r for r in await listening.my_ratings(admin.user_id, run_id)
        }
        out = io.StringIO()
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow([
            "sample_id",
            "naturalness_1_to_5",
            "intelligibility_1_to_5",
            "notes",
            "verdict",
            "best",
        ])
        for sample in samples:
            row = mine.get(sample["sample_id"])
            writer.writerow([
                sample["sample_id"],
                row.naturalness if row and row.naturalness is not None else "",
                row.intelligibility if row and row.intelligibility is not None else "",
                row.note if row and row.note else "",
                row.verdict if row and row.verdict else "",
                "1" if row and row.best else "",
            ])
        log["rows"] = len(samples)
    return Response(
        out.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="listening-{run_id}.csv"',
            "Cache-Control": "no-store",
        },
    )


@router.get("/problems/{kind}")
async def list_problems(
    kind: problems.Kind, admin: Admin = Depends(LISTEN_AUDIO)
) -> dict[str, Any]:
    """Problems found while judging one kind, with their triage state."""
    with access_log("problems.list", admin) as log:
        items = await problems.collect(kind, admin.user_id)
        log["rows"] = len(items)
    return {"kind": kind, "categories": problems.CATEGORIES[kind], "items": items}


@router.put("/problems/{kind}/state")
async def set_problem_state(
    kind: problems.Kind,
    data: problems.ProblemStateIn,
    admin: Admin = Depends(LISTEN_RATE),
) -> dict[str, Any]:
    """Mark one problem open or resolved, or set its type."""
    with access_log("problems.state", admin) as log:
        await record(admin, "problem_state", f"problems:{kind}:{data.key}")
        saved = await problems.save_state(kind, admin.user_id, data)
        log["rows"] = 1
    return saved


@router.post("/problems/{kind}/categorize")
async def categorize_problems(
    kind: problems.Kind, admin: Admin = Depends(LISTEN_RATE)
) -> dict[str, int]:
    """Let the assistant set the type of every problem that has none yet."""
    with access_log("problems.categorize", admin) as log:
        await record(admin, "problems_categorize", f"problems:{kind}")
        saved = await problems.categorize(kind, admin.user_id)
        log["rows"] = saved
    return {"categorized": saved}
