"""Subtitle export endpoint: a task's timed lines as SRT, optionally translated."""

from typing import Literal

from fastapi import APIRouter, Depends, Request
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from pydantic import BaseModel, Field
from usso import UserData

from apps.youtube.models import YoutubeTranscriptTask
from utils.auth import require_user_id, resolve_on_behalf_ids
from utils.usso import get_usso

from . import subtitle_export
from .models import TranscribeTask
from .subtitle_export import SubtitleExportError

router = APIRouter(prefix="/subtitle-exports", tags=["Subtitles"])
auth = get_usso(raise_exception=True)

_STATUS = {
    "unsupported_language": 400,
    "insufficient_quota": 402,
    "not_completed": 409,
    "no_timestamps": 422,
    "translation_failed": 502,
}
_MODELS = {"transcribe": TranscribeTask, "youtube": YoutubeTranscriptTask}


class SubtitleExportRequest(BaseModel):
    """
    Task whose subtitles are wanted.

    ``language`` is a target code (see ``subtitle_export.LANGUAGES``); leave it
    out for the original language. ``user_id`` is for API-key services (the bot).
    """

    task_type: Literal["transcribe", "youtube"]
    task_uid: str = Field(min_length=1, max_length=64)
    language: str | None = Field(default=None, max_length=8)
    user_id: str | None = Field(default=None, max_length=64)


@router.post("")
async def create_subtitle_export(
    request: Request,
    body: SubtitleExportRequest,
    user: UserData = Depends(auth),
) -> dict[str, object]:
    """Return the SRT for a task owned by the caller."""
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
        export = await subtitle_export.export_subtitles(task, body.language)
    except SubtitleExportError as exc:
        raise BaseHTTPException(
            status_code=_STATUS.get(exc.code, 500),
            error_code=exc.code,
            detail=exc.code,
            message={"en": exc.code, "fa": exc.code},
        ) from exc
    return export.as_dict()
