"""USSO-authenticated Mirza Flow dictation API."""

from fastapi import APIRouter, Depends
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from fastapi_mongo_base.tasks import TaskStatusEnum
from usso import UserData

from utils.auth import require_tenant_id, require_user_id
from utils.usso import get_usso

from . import services
from .schemas import (
    CleanupRequest,
    CleanupResponse,
    FeedbackRequest,
    VocabularyUpdate,
)

router = APIRouter(prefix="/dictation", tags=["Dictation"])
auth = get_usso(raise_exception=True)


def _workspace_id(user: UserData) -> str | None:
    """Bill the JWT workspace; clients cannot pick one."""
    raw = getattr(user, "workspace_id", None)
    return raw if isinstance(raw, str) else None


@router.get("/vocabulary", response_model=VocabularyUpdate)
async def get_vocabulary(user: UserData = Depends(auth)) -> VocabularyUpdate:
    """Return the caller's personal dictation vocabulary."""
    terms = await services.get_vocabulary_terms(
        tenant_id=require_tenant_id(user), user_id=require_user_id(user)
    )
    return VocabularyUpdate(terms=terms)


@router.put("/vocabulary", response_model=VocabularyUpdate)
async def put_vocabulary(
    data: VocabularyUpdate, user: UserData = Depends(auth)
) -> VocabularyUpdate:
    """Replace the caller's personal dictation vocabulary."""
    doc = await services.set_vocabulary_terms(
        tenant_id=require_tenant_id(user),
        user_id=require_user_id(user),
        terms=data.terms,
    )
    return VocabularyUpdate(terms=doc.terms)


@router.post("/cleanup", response_model=CleanupResponse)
async def cleanup(
    data: CleanupRequest, user: UserData = Depends(auth)
) -> CleanupResponse:
    """Turn raw dictation into typed text with the cleanup prompt."""
    task = await services.cleanup_dictation(
        text=data.text,
        tenant_id=require_tenant_id(user),
        user_id=require_user_id(user),
        workspace_id=_workspace_id(user),
        transcribe_task_uid=data.transcribe_task_uid,
    )
    if task.task_status != TaskStatusEnum.completed or not task.result:
        insufficient = task.error == "insufficient_quota"
        raise BaseHTTPException(
            status_code=402 if insufficient else 502,
            error_code="insufficient_quota" if insufficient else "cleanup_failed",
            detail=task.error or "Cleanup failed",
            message={
                "en": "Not enough credit" if insufficient else "Cleanup failed",
                "fa": "اعتبار کافی نیست" if insufficient else "پاک‌نویس انجام نشد",
            },
        )
    return CleanupResponse(uid=str(task.uid), text=task.result, raw_text=data.text)


@router.post("/cleanup/{uid}/feedback", status_code=204)
async def feedback(
    uid: str, data: FeedbackRequest, user: UserData = Depends(auth)
) -> None:
    """Record a good/bad rating for one cleanup result."""
    await services.record_feedback(
        uid=uid,
        tenant_id=require_tenant_id(user),
        user_id=require_user_id(user),
        rating=data.rating,
        note=data.note,
    )
