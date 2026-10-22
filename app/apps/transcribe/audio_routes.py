"""Audio export endpoint: the audio of a video task as a messenger-sized mp3."""

from typing import Literal

from fastapi import APIRouter, Depends, Request
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from pydantic import BaseModel, Field
from usso import UserData

from apps.youtube.models import YoutubeTranscriptTask
from utils.auth import require_user_id, resolve_on_behalf_ids
from utils.usso import get_usso

from . import audio_export
from .audio_export import AudioExportError
from .models import TranscribeTask

router = APIRouter(prefix="/audio-exports", tags=["Audio"])
auth = get_usso(raise_exception=True)

_STATUS = {
    "rate_limited": 429,
    "too_long": 422,
    "too_large": 422,
    "source_too_large": 422,
    "unsupported_source": 422,
    "unknown_duration": 422,
    "source_unavailable": 502,
    "media_unreadable": 503,
    "transcode_failed": 502,
    "transcode_timeout": 504,
}
_MODELS = {"transcribe": TranscribeTask, "youtube": YoutubeTranscriptTask}


class AudioExportRequest(BaseModel):
    """Task whose audio is wanted; ``user_id`` is for API-key services (the bot)."""

    task_type: Literal["transcribe", "youtube"]
    task_uid: str = Field(min_length=1, max_length=64)
    user_id: str | None = Field(default=None, max_length=64)


def _error(code: str) -> BaseHTTPException:
    return BaseHTTPException(
        status_code=_STATUS.get(code, 500),
        error_code=code,
        detail=code,
        message={"en": code, "fa": code},
    )


@router.post("")
async def create_audio_export(
    request: Request,
    body: AudioExportRequest,
    user: UserData = Depends(auth),
) -> dict[str, object]:
    """Return the capped mp3 for a task owned by the caller (free of charge)."""
    owner_id, _ = resolve_on_behalf_ids(
        request,
        require_user_id(user),
        getattr(user, "workspace_id", None),
        user=user,
        override_user_id=body.user_id,
        override_workspace_id=None,
    )
    task = await _MODELS[body.task_type].find_one({
        "uid": body.task_uid,
        "is_deleted": False,
    })
    if task is None or task.user_id != owner_id:
        raise BaseHTTPException(
            status_code=404,
            error_code="task_not_found",
            detail="task_not_found",
            message={"en": "Task not found", "fa": "کار پیدا نشد"},
        )
    try:
        export = await audio_export.export_task_audio(body.task_type, task)
    except AudioExportError as exc:
        raise _error(exc.code) from exc
    return export.as_dict()
