"""Highlight-clip endpoint: a video of the key moments of a user's own video."""

from fastapi import APIRouter, Depends, Request
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from pydantic import BaseModel, Field
from usso import UserData

from utils.auth import require_user_id, resolve_on_behalf_ids
from utils.usso import get_usso

from . import highlight_export
from .audio_export import AudioExportError
from .models import TranscribeTask

router = APIRouter(prefix="/highlight-clips", tags=["Video"])
auth = get_usso(raise_exception=True)

_STATUS = {
    "not_allowed": 403,
    "insufficient_quota": 402,
    "rate_limited": 429,
    "too_large": 422,
    "source_too_large": 422,
    "source_too_long": 422,
    "no_moments": 422,
    "not_video": 422,
    "unsupported_source": 422,
    "unknown_duration": 422,
    "source_unavailable": 502,
    "media_unreadable": 503,
    "transcode_failed": 502,
    "transcode_timeout": 504,
}


class Moment(BaseModel):
    """One key moment: where it starts and, when known, where it ends (seconds)."""

    start: float
    end: float | None = None


class HighlightClipRequest(BaseModel):
    """Transcribe task of the video, and its key moments."""

    task_uid: str = Field(min_length=1, max_length=64)
    moments: list[Moment] = Field(min_length=1, max_length=highlight_export.MAX_MOMENTS)
    user_id: str | None = Field(default=None, max_length=64)


@router.post("")
async def create_highlight_clip(
    request: Request,
    body: HighlightClipRequest,
    user: UserData = Depends(auth),
) -> dict[str, object]:
    """Return the highlight video for a task owned by the caller."""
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
        clip = await highlight_export.export_highlight_clip(
            task,
            highlight_export.moments_from_request([m.model_dump() for m in body.moments]),
        )
    except AudioExportError as exc:
        raise BaseHTTPException(
            status_code=_STATUS.get(exc.code, 500),
            error_code=exc.code,
            detail=exc.code,
            message={"en": exc.code, "fa": exc.code},
        ) from exc
    return clip.as_dict()
