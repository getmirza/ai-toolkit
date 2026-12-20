"""Subtitled-video endpoint: a user's own video with its subtitles burned in."""

from fastapi import APIRouter, Depends, Request
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from pydantic import BaseModel, Field
from usso import UserData

from utils.auth import require_user_id, resolve_on_behalf_ids
from utils.usso import get_usso

from . import subtitle_video_export
from .audio_export import AudioExportError
from .models import TranscribeTask

router = APIRouter(prefix="/subtitle-videos", tags=["Video"])
auth = get_usso(raise_exception=True)

_STATUS = {
    "unsupported_language": 400,
    "insufficient_quota": 402,
    "rate_limited": 429,
    "not_completed": 409,
    "no_timestamps": 422,
    "translation_failed": 502,
    "too_large": 422,
    "source_too_large": 422,
    "source_too_long": 422,
    "not_video": 422,
    "unsupported_source": 422,
    "unknown_duration": 422,
    "source_unavailable": 502,
    "media_unreadable": 503,
    "transcode_failed": 502,
    "transcode_timeout": 504,
}


class SubtitleVideoRequest(BaseModel):
    """
    Transcribe task of the video, and the language of the subtitles.

    ``language`` is a target code (see ``subtitle_export.LANGUAGES``); leave it
    out for the original language. ``user_id`` is for API-key services (the bot).
    """

    task_uid: str = Field(min_length=1, max_length=64)
    language: str | None = Field(default=None, max_length=8)
    user_id: str | None = Field(default=None, max_length=64)


@router.post("")
async def create_subtitle_video(
    request: Request,
    body: SubtitleVideoRequest,
    user: UserData = Depends(auth),
) -> dict[str, object]:
    """Return the subtitled video for a task owned by the caller."""
    owner_id, _ = resolve_on_behalf_ids(
        request,
        require_user_id(user),
        getattr(user, "workspace_id", None),
        user=user,
        override_user_id=body.user_id,
        override_workspace_id=None,
    )
    task = await TranscribeTask.find_one({"uid": body.task_uid, "is_deleted": False})
    if task is None or task.user_id != owner_id:
        raise BaseHTTPException(
            status_code=404,
            error_code="task_not_found",
            detail="task_not_found",
            message={"en": "Task not found", "fa": "کار پیدا نشد"},
        )
    try:
        video = await subtitle_video_export.export_subtitle_video(task, body.language)
    except AudioExportError as exc:
        raise BaseHTTPException(
            status_code=_STATUS.get(exc.code, 500),
            error_code=exc.code,
            detail=exc.code,
            message={"en": exc.code, "fa": exc.code},
        ) from exc
    return video.as_dict()
