"""List and open a user's realtime (browser extension) transcription sessions."""

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from usso import UserData

from utils.auth import require_tenant_id, require_user_id
from utils.integrations.media import public_media_url
from utils.usso import get_usso

from .models import TranscribeTask

router = APIRouter(prefix="/transcribes/realtime", tags=["Transcribe"])
auth = get_usso(raise_exception=True)

MAX_PAGE = 100


def _item(task: Any) -> dict[str, Any]:  # noqa: ANN401
    meta = task.meta_data or {}
    file_url = task.file_url or ""
    playable = bool(file_url) and not file_url.startswith("realtime://")
    return {
        "uid": str(task.uid),
        "created_at": task.created_at,
        "duration_seconds": task.audio_duration_seconds,
        "audio_url": public_media_url(file_url) if playable else None,
        "text": task.result or "",
        "status": str(task.task_status),
        "audio_saved": meta.get("audio_saved", True),
    }


@router.get("")
async def list_realtime_sessions(
    offset: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=MAX_PAGE),
    user: UserData = Depends(auth),
) -> dict[str, Any]:
    """Newest-first realtime sessions of the signed-in user."""
    query = {
        "tenant_id": require_tenant_id(user),
        "user_id": require_user_id(user),
        "is_deleted": False,
        "meta_data.realtime": True,
    }
    rows = (
        await TranscribeTask.find(query)
        .sort("-created_at")
        .skip(offset)
        .limit(limit)
        .to_list()
    )
    total = await TranscribeTask.find(query).count()
    return {
        "items": [_item(row) for row in rows],
        "total": total,
        "offset": offset,
        "limit": limit,
    }


@router.get("/{uid}")
async def get_realtime_session(
    uid: str,
    user: UserData = Depends(auth),
) -> dict[str, Any]:
    """One realtime session; 404 for unknown, foreign, deleted or non-realtime tasks."""
    task = await TranscribeTask.get_item(
        uid,
        tenant_id=require_tenant_id(user),
        user_id=require_user_id(user),
    )
    meta = (task.meta_data or {}) if task else {}
    if task is None or task.is_deleted or not meta.get("realtime"):
        raise HTTPException(status_code=404, detail="Realtime session not found")
    return _item(task)
