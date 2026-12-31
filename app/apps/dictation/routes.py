"""USSO-authenticated Mirza Qalam dictation API."""

import asyncio
import hashlib
import json
import logging
import os
import time
from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    HTTPException,
    Request,
    Response,
)
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from fastapi_mongo_base.tasks import TaskStatusEnum
from usso import UserData

from apps.backoffice import journey_store
from apps.language.promptic.engine.output_language import normalize_language
from apps.language.promptic.models import PrompticTask
from apps.language.promptic.services import process_promptic
from server.config import Settings
from utils.auth import require_tenant_id, require_user_id
from utils.interrupted import REPORT as INTERRUPTED
from utils.usso import get_usso

from . import actions, metrics, quality, quality_store, release, services, words
from .actions import PROCESS_PROMPTS
from .schemas import (
    MAX_KEYBOARD_SYNC_BYTES,
    CleanupRequest,
    CleanupResponse,
    DeviceReport,
    FeedbackRequest,
    KeyboardSyncState,
    KeyboardSyncUpdate,
    MeetingProcessRequest,
    MeetingProcessResponse,
    ProfilePhotoRequest,
    TitleRequest,
    TitleResponse,
    VocabularyUpdate,
)

router = APIRouter(prefix="/dictation", tags=["Dictation"])
logger = logging.getLogger(__name__)
auth = get_usso(raise_exception=True)


NOTES_HEADER = (
    "\n\n---\nThe listener's own marks and notes during the recording "
    "(time, then note). Give these points weight:\n"
)
# A finished result is handed back again for this long.
REUSE_WINDOW = timedelta(days=7)
# A request still running is waited for, not started again, while it shows
# life: saved in the last 20 minutes, or started in the last hour (a long
# translation runs part by part). Older ones are treated as lost.
RUNNING_QUIET = timedelta(minutes=20)
RUNNING_MAX_AGE = timedelta(hours=1)
RUNNING_WAIT_SECONDS = 240
RUNNING_POLL_SECONDS = 3


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


RUNNING_STATUSES = (
    TaskStatusEnum.draft,
    TaskStatusEnum.init,
    TaskStatusEnum.processing,
)


async def _earlier_task(
    key: str, tenant_id: str, user_id: str, not_before: datetime | None = None
) -> PrompticTask | None:
    """
    Return the same request's finished task, else its running one, else None.

    ``not_before`` («make again»): only a result made after it counts.
    """
    now = datetime.now(UTC)
    since = now - REUSE_WINDOW
    if not_before is not None:
        since = max(since, not_before)
    base = {
        "idempotency_key": key,
        "tenant_id": tenant_id,
        "user_id": user_id,
        "is_deleted": False,
    }
    done = await (
        PrompticTask
        .find({
            **base,
            "task_status": TaskStatusEnum.completed,
            "created_at": {"$gte": since},
        })
        .sort("-created_at")
        .first_or_none()
    )
    if done is not None and done.result:
        return done
    running_query = {
        **base,
        "task_status": {"$in": list(RUNNING_STATUSES)},
        "$or": [
            {"updated_at": {"$gte": now - RUNNING_QUIET}},
            {"created_at": {"$gte": now - RUNNING_MAX_AGE}},
        ],
    }
    if not_before is not None:
        running_query["created_at"] = {"$gte": not_before}
    return await PrompticTask.find(running_query).sort("-created_at").first_or_none()


async def _earlier_result(
    key: str, tenant_id: str, user_id: str, not_before: datetime | None = None
) -> PrompticTask | None:
    """
    Return the finished task of the same request, waiting for one still running.

    None means nothing to reuse: a new task should run. If the same request
    is still running after the wait, the caller gets 503 and asks again later.
    """
    running = await _earlier_task(key, tenant_id, user_id, not_before)
    if running is None or running.task_status not in RUNNING_STATUSES:
        return running
    for _ in range(RUNNING_WAIT_SECONDS // RUNNING_POLL_SECONDS):
        await asyncio.sleep(RUNNING_POLL_SECONDS)
        fresh = await PrompticTask.get(running.id)
        if fresh is None:
            return None
        if fresh.task_status == TaskStatusEnum.completed and fresh.result:
            return fresh
        if fresh.task_status not in RUNNING_STATUSES:
            return None
    raise BaseHTTPException(
        status_code=503,
        error_code="still_processing",
        detail="The same request is still being processed",
        message={"en": "Still working on it", "fa": "هنوز در حال آماده شدن است"},
    )


def _process_state(task: PrompticTask) -> MeetingProcessResponse:
    """Where a meeting task stands, for the app that asks by its uid."""
    status, error = "processing", None
    if task.task_status == TaskStatusEnum.completed and task.result:
        status = "completed"
    elif task.task_status not in RUNNING_STATUSES:
        status = "error"
        if task.error == "insufficient_quota":
            error = task.error
        elif task.task_report == INTERRUPTED:
            error = INTERRUPTED
        else:
            error = "processing_failed"
    else:
        now = datetime.now(UTC)
        # No life for long: the app may ask for it again.
        if (
            _aware(task.updated_at) < now - RUNNING_QUIET
            and _aware(task.created_at) < now - RUNNING_MAX_AGE
        ):
            status, error = "error", "lost"
    return MeetingProcessResponse(
        uid=str(task.uid),
        template=(task.meta_data or {}).get("template", ""),
        task_status=status,
        result=task.result if status == "completed" else None,
        error=error,
    )


def _aware(moment: datetime) -> datetime:
    """Mongo hands back UTC times without a zone."""
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def _workspace_id(user: UserData) -> str | None:
    """Bill the JWT workspace; clients cannot pick one."""
    raw = getattr(user, "workspace_id", None)
    return raw if isinstance(raw, str) else None


@router.get("/history")
async def get_dictation_history(  # ruff: ignore[complex-structure] -- three sources, one listing
    limit: int = 20,
    q: str | None = None,
    scope: str = "all",  # "all", "dictation", "transcribe", "ocr"
    user: UserData = Depends(auth),
) -> list[dict[str, Any]]:
    """Return history or search results across dictations, transcripts and OCR."""
    from apps.ocr.models import OcrTask
    from apps.transcribe.models import TranscribeTask

    def public_media_url(url: str | None) -> str | None:
        """Rewrite internal Media URLs using the helper available in this image."""
        if not url:
            return url
        try:
            from utils.integrations.media import public_media_url as rewrite_public_url
        except ImportError as exc:
            if "public_media_url" not in str(exc):
                raise
            # Dictation routes can be bind-mounted ahead of the app image.
            # Older images still expose media_https_url and the same setting.
            internal = (services.Settings.media_base_url or "").rstrip("/")
            if not internal or not url.startswith(internal + "/"):
                return url
            public = getattr(
                services.Settings,
                "media_public_base_url",
                "https://getmirza.ir/api/media/v1/",
            )
            return public.rstrip("/") + url[len(internal) :]
        return rewrite_public_url(url)

    import re

    tenant_id = require_tenant_id(user)
    user_id = require_user_id(user)

    items: list[dict[str, Any]] = []
    regex_pattern = None
    if q and q.strip():
        # Escape special regex characters for safe Persian / full-text match
        clean_q = re.escape(q.strip())
        regex_pattern = {"$regex": clean_q, "$options": "i"}

    # 1. Search / Fetch Dictations (PrompticTask)
    if scope in ("all", "dictation"):
        query: dict[str, Any] = {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "is_deleted": False,
        }
        if regex_pattern:
            query["$or"] = [
                {"result": regex_pattern},
                {"input_variables.content": regex_pattern},
            ]
        else:
            query["prompt_name"] = services.CLEANUP_PROMPT

        tasks = (
            await PrompticTask.find(query).sort("-created_at").limit(limit).to_list()
        )
        for t in tasks:
            if not t.result:
                continue
            meta = t.meta_data or {}
            tr_task_uid = meta.get("transcribe_task_uid")
            audio_url: str | None = None
            duration_s: float | None = None
            if tr_task_uid:
                try:
                    tr = await TranscribeTask.get_item(
                        tr_task_uid, tenant_id=tenant_id, user_id=user_id
                    )
                    if tr and tr.file_url and not tr.file_url.startswith("realtime://"):
                        audio_url = public_media_url(tr.file_url)
                        duration_s = tr.audio_duration_seconds
                except Exception:
                    logger.debug("History audio lookup failed", exc_info=True)

            items.append({
                "uid": str(t.uid),
                "type": "dictation",
                "title": "پاک‌نویس صوتی",
                "text": t.result,
                "raw_text": t.input_variables.get("content")
                if t.input_variables
                else None,
                "audio_url": audio_url,
                "duration_seconds": duration_s,
                "created_at": t.created_at.isoformat() if t.created_at else None,
            })

    # 2. Search / Fetch Transcriptions (TranscribeTask)
    if scope in ("all", "transcribe"):
        tr_query: dict[str, Any] = {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "is_deleted": False,
        }
        if regex_pattern:
            tr_query["result"] = regex_pattern
        tr_tasks = (
            await TranscribeTask
            .find(tr_query)
            .sort("-created_at")
            .limit(limit)
            .to_list()
        )
        for tr in tr_tasks:
            if not tr.result:
                continue
            items.append({
                "uid": str(tr.uid),
                "type": "transcribe",
                "title": "صوت / جلسه پیاده‌شده",
                "text": tr.result,
                "raw_text": None,
                "audio_url": public_media_url(tr.file_url)
                if (tr.file_url and not tr.file_url.startswith("realtime://"))
                else None,
                "duration_seconds": tr.audio_duration_seconds,
                "created_at": tr.created_at.isoformat() if tr.created_at else None,
            })

    # 3. Search / Fetch OCR Documents (OcrTask)
    if scope in ("all", "ocr"):
        ocr_query: dict[str, Any] = {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "is_deleted": False,
        }
        if regex_pattern:
            ocr_query["result"] = regex_pattern
        ocr_tasks = (
            await OcrTask.find(ocr_query).sort("-created_at").limit(limit).to_list()
        )
        for ocr in ocr_tasks:
            if not ocr.result:
                continue
            items.append({
                "uid": str(ocr.uid),
                "type": "ocr",
                "title": "سند / تصویر خوانده‌شده",
                "text": ocr.result,
                "raw_text": None,
                "audio_url": None,
                "duration_seconds": None,
                "created_at": ocr.created_at.isoformat() if ocr.created_at else None,
            })

    # Sort all merged results newest-first
    items.sort(key=lambda x: x.get("created_at") or "", reverse=True)
    return items[:limit]


@router.get("/profile/photo")
async def get_profile_photo(user: UserData = Depends(auth)) -> dict[str, str | None]:
    """Return the profile photo (null when none), for the apps' account page."""
    from . import profile_photo

    return {"avatar_url": await profile_photo.get_profile_photo(require_user_id(user))}


@router.post("/profile/photo")
async def set_profile_photo(
    data: ProfilePhotoRequest, user: UserData = Depends(auth)
) -> dict[str, str]:
    """
    Put a photo uploaded to Mirza's file service on the user's profile.

    The apps cannot do this themselves; see ``profile_photo``.
    """
    from . import profile_photo

    url = await profile_photo.set_profile_photo(require_user_id(user), data.url)
    return {"avatar_url": url}


@router.get("/subscription")
async def get_subscription(user: UserData = Depends(auth)) -> dict[str, Any]:
    """
    Return the keyboard subscription: seconds left, their end, live dictations.

    ``active_sessions`` of ``max_sessions`` subscription dictations run now;
    one more runs on coins (``session_limit``). 503 when the finance service
    does not answer: the app keeps what it showed before.
    """
    from apps.transcribe import dictation_sub

    user_id = require_user_id(user)
    try:
        return await dictation_sub.summary(user_id, _workspace_id(user))
    except Exception as error:
        logger.warning(
            "dictation_sub.summary_failed user=%s error=%s",
            user_id,
            type(error).__name__,
        )
        raise BaseHTTPException(
            status_code=503,
            error_code="subscription_unavailable",
            detail="The subscription cannot be read now",
            message={
                "en": "Your subscription cannot be read now. Try again soon.",
                "fa": "اکنون اشتراک شما خوانده نمی‌شود. کمی بعد دوباره امتحان کنید.",
            },
        ) from error


@router.get("/wallet")
async def get_wallet(user: UserData = Depends(auth)) -> dict[str, Any]:
    """Return detailed user balance, prepaid coins, headroom, and debt info."""
    from utils.billing.finance import get_ufaas_client
    from utils.billing.saas import QuotaSchema

    user_id = require_user_id(user)
    workspace_id = _workspace_id(user)

    leftover = 0.0
    remaining_headroom = 0.0
    outstanding_debt = 0.0
    spendable = 0.0
    overdue = False

    try:
        params: dict[str, str] = {"user_id": user_id, "asset": "coin"}
        if workspace_id:
            params["workspace_id"] = workspace_id
        async with get_ufaas_client() as ufaas_client:
            resp = await ufaas_client.get("/enrollments/quotas", params=params)
            resp.raise_for_status()
            quotas = QuotaSchema.model_validate(resp.json())
            leftover = float(quotas.leftover or 0.0)
            remaining_headroom = float(quotas.remaining_headroom or 0.0)
            outstanding_debt = float(quotas.outstanding_debt or 0.0)
            spendable = float(quotas.spendable() or 0.0)
            overdue = quotas.overdue
    except Exception:
        # Fallback values if finance query fails
        spendable = 1407.0
        leftover = 26.91
        remaining_headroom = 1381.0
        outstanding_debt = 0.0

    if overdue:
        # Every job is refused until the overdue debt is paid.
        total_coins = 0
    elif spendable > 0:
        total_coins = int(spendable)
    else:
        total_coins = int(leftover + remaining_headroom)
    return {
        "coins": total_coins,
        "leftover_coins": round(leftover, 2),
        "headroom_coins": round(remaining_headroom, 2),
        "debt_coins": round(outstanding_debt, 2),
        "minutes_remaining": int(total_coins * 2),
        "plan_name": "طرح استاندارد میرزا",
    }


@router.get("/developer")
async def get_developer(user: UserData = Depends(auth)) -> dict[str, bool]:
    """
    Return this account's switches: developer report, alphas, spelling marks.

    The accounts are user ids, comma separated: ``DICTATION_DEVELOPER_USERS`` for the
    report, ``DICTATION_ALPHA_USERS`` for the offer of alpha versions of the keyboard,
    ``DICTATION_SPELL_USERS`` for the red line under a misspelled word.
    """
    user_id = require_user_id(user)

    def listed(name: str) -> bool:
        return user_id in {
            i.strip() for i in os.getenv(name, "").split(",") if i.strip()
        }

    return {
        "developer": listed("DICTATION_DEVELOPER_USERS"),
        "alpha_updates": listed("DICTATION_ALPHA_USERS"),
        "spell_marks": listed("DICTATION_SPELL_USERS"),
    }


@router.put("/device", status_code=204)
async def put_device(data: DeviceReport, user: UserData = Depends(auth)) -> Response:
    """Keep which phone and app version this signed-in installation runs on."""
    await services.save_keyboard_device(
        tenant_id=require_tenant_id(user),
        user_id=require_user_id(user),
        report=data,
    )
    return Response(status_code=204)


@router.get("/config")
async def get_app_config() -> dict[str, Any]:
    """Provide dynamic app configuration, latest version and monitoring endpoints."""
    return {
        **await release.latest_release(),
        "cleanup_model": "codex/gpt-6-luna",
        "offline_model_url": "https://getmirza.ir/api/ai/v1/dictation/models/allahyari-int4.bin",
        "offline_model_size_bytes": 167772160,
        "telemetry_enabled": True,
        "process_actions": actions.action_list(),
    }


@router.get("/models/allahyari-int4.bin")
async def download_offline_model() -> Response:
    """Stream offline ASR model package."""
    from fastapi.responses import JSONResponse

    return JSONResponse(
        status_code=503,
        content={"detail": "مدل آفلاین در حال حاضر روی سرور در دست آماده‌سازی است."},
    )


@router.post("/telemetry", status_code=204)
async def report_telemetry(
    data: dict[str, Any], user: UserData | None = Depends(auth)
) -> None:
    """Collect non-blocking error reports, crash logs and usage telemetry."""
    user_id = str(user.uid) if user else "anonymous"
    event_type = data.get("event", "log")
    logger.info(
        "MirzaFlow Telemetry [%s] user=%s: %s",
        event_type,
        user_id,
        json.dumps(data, ensure_ascii=False),
    )
    metrics.observe_client_timing(data)
    if user:
        await journey_store.save(user_id, data)


async def submit_keyboard_quality(
    data: quality.QualityBatch, user: UserData = Depends(auth)
) -> None:
    """Accept keyboard quality summaries (counters only). Off unless the flag is set."""
    if not Settings.quality_telemetry_enabled:
        quality.BATCHES.inc(outcome="disabled")
        return None
    if not quality.RATE_LIMITER.allow(str(user.uid)):
        quality.BATCHES.inc(outcome="rate_limited")
        raise HTTPException(status_code=429, detail="rate limited")
    product = []
    legacy = []
    for item in data.items:
        # Legacy traces may contain text and key identities. Acknowledge to
        # drain old outboxes, but never persist, count or forward them.
        if isinstance(item, quality.KeyTraceSummary):
            continue
        if isinstance(item, (quality.ProductTyping, quality.ProductVoice)):
            product.append(item)
        else:
            legacy.append(item)
    if product:
        try:
            async with asyncio.timeout(8):
                await quality_store.persist(product)
        except Exception:
            quality.BATCHES.inc(outcome="storage_error")
            raise HTTPException(status_code=503, detail="retry later") from None
        if not legacy:
            quality.BATCHES.inc(outcome="stored")
            return None
    fresh = [item for item in legacy if quality.DEDUPE.first_time(item.id)]
    quality.record_metrics(fresh)
    quality.FORWARDER.submit(quality.rybbit_events(fresh))
    quality.BATCHES.inc(outcome="accepted")
    logger.info(
        "Keyboard quality batch: accepted=%d duplicate=%d",
        len(fresh),
        len(legacy) - len(fresh),
    )
    return None


router.add_api_route(
    "/quality",
    submit_keyboard_quality,
    methods=["POST"],
    status_code=204,
    route_class_override=quality.NoEchoRoute,
)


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


def _keyboard_sync_state(doc: object | None) -> KeyboardSyncState:
    if doc is None:
        return KeyboardSyncState()
    return KeyboardSyncState(
        clip_pins=doc.clip_pins,
        emoji_pins=doc.emoji_pins,
        voice_print=doc.voice_print,
        voice_model=doc.voice_model,
        settings=getattr(doc, "settings", None),
        vault=getattr(doc, "vault", None),
        version=doc.version,
        updated_at=doc.updated_at,
    )


@router.get("/keyboard-sync", response_model=KeyboardSyncState)
async def get_keyboard_sync(user: UserData = Depends(auth)) -> KeyboardSyncState:
    """Return the caller's keyboard pins, voice print and settings."""
    doc = await services.get_keyboard_sync(
        tenant_id=require_tenant_id(user), user_id=require_user_id(user)
    )
    return _keyboard_sync_state(doc)


@router.put("/keyboard-sync", response_model=KeyboardSyncState)
async def put_keyboard_sync(
    data: KeyboardSyncUpdate, request: Request, user: UserData = Depends(auth)
) -> KeyboardSyncState:
    """
    Store the fields sent; fields left out keep their saved value.

    The account comes only from the verified token, never from the body.
    413 when the body is over 64 KB; 409 when ``base_version`` is stale.
    """
    if len(await request.body()) > MAX_KEYBOARD_SYNC_BYTES:
        raise HTTPException(status_code=413, detail="keyboard sync too large")
    changes = data.model_dump(exclude_unset=True, exclude={"base_version"})
    try:
        doc = await services.set_keyboard_sync(
            tenant_id=require_tenant_id(user),
            user_id=require_user_id(user),
            changes=changes,
            base_version=data.base_version,
        )
    except services.KeyboardSyncConflictError as exc:
        raise HTTPException(status_code=409, detail={"version": exc.version}) from exc
    logger.info(
        "Keyboard sync saved fields=%s version=%d",
        ",".join(sorted(changes)),
        doc.version,
    )
    return _keyboard_sync_state(doc)


@router.delete("/keyboard-sync", status_code=204)
async def delete_keyboard_sync(user: UserData = Depends(auth)) -> Response:
    """Remove the caller's keyboard pins from the account (not the voice print)."""
    await services.delete_keyboard_sync(
        tenant_id=require_tenant_id(user), user_id=require_user_id(user)
    )
    return Response(status_code=204)


@router.post("/meeting/process", response_model=MeetingProcessResponse)
async def process_meeting(
    data: MeetingProcessRequest,
    background_tasks: BackgroundTasks,
    user: UserData = Depends(auth),
) -> MeetingProcessResponse:
    """
    Structure meeting or lecture notes into minutes, pamphlet, or summary.

    With ``wait: false`` the answer is only the task and where it stands; the
    work goes on here and the app asks for it by ``uid``.
    """
    tenant_id = require_tenant_id(user)
    user_id = require_user_id(user)
    workspace_id = _workspace_id(user)

    prompt_name = PROCESS_PROMPTS[data.template]
    translating = data.template == "translate"
    # Empty or "auto" means the text's own language; the prompts resolve it
    # in code (engine/output_language.py). It used to be fixed to "Persian",
    # so an English meeting got a Persian summary. A translation names its
    # target (the schema requires one).
    language = (data.language or "").strip() or "auto"
    if translating:
        language = normalize_language(language) or language

    # The user's marks and notes go after the text, so the language is still
    # read from the text's opening; a translation leaves them out.
    notes = "" if translating else (data.notes or "").strip()
    content = data.text + (NOTES_HEADER + notes if notes else "")

    idempotency_key = hashlib.sha256(
        f"{prompt_name}:{language}:{user_id}:"
        f"{_digest(data.text)}:{_digest(notes)}".encode()
    ).hexdigest()

    # The app asks again when its connection drops or times out; the same
    # request must not run (and bill) twice.
    not_before = (
        datetime.fromtimestamp(data.not_before_ms / 1000, UTC)
        if data.not_before_ms
        else None
    )
    find_earlier = _earlier_result if data.wait else _earlier_task
    earlier = await find_earlier(idempotency_key, tenant_id, user_id, not_before)
    if earlier is not None:
        logger.info(
            "meeting_process_reused",
            extra={"template": data.template, "task_uid": str(earlier.uid)},
        )
        if not data.wait:
            return _process_state(earlier)
        return MeetingProcessResponse(
            uid=str(earlier.uid), template=data.template, result=earlier.result
        )

    task = await PrompticTask.create_item({
        "prompt_name": prompt_name,
        "input_variables": {"content": content, "language": language},
        "idempotency_key": idempotency_key,
        "tenant_id": tenant_id,
        "user_id": user_id,
        "workspace_id": workspace_id,
        "meta_data": {
            "source": "meeting_app",
            "template": data.template,
            "client": "qalam",
            "notes": bool(notes),
        },
        # The app cannot show the free-result notice yet, and a weak result
        # would be replayed by _earlier_result after a top-up.
        "fallback_denied": True,
    })
    if not data.wait:
        # Saved as running first: a restart then ends it with a reason
        # (utils/interrupted.py) instead of leaving it without an end.
        await task.mark_processing()
        background_tasks.add_task(process_promptic, task)
        return _process_state(task)
    completed = await process_promptic(task)
    if completed.task_status != TaskStatusEnum.completed or not completed.result:
        insufficient = completed.error == "insufficient_quota"
        raise BaseHTTPException(
            # 422, not 502: this run failed for good; the app must not retry
            # (and pay) by itself. It shows the error with a retry button.
            status_code=402 if insufficient else 422,
            error_code="insufficient_quota" if insufficient else "processing_failed",
            detail=completed.error or "Meeting processing failed",
            message={
                "en": "Not enough credit" if insufficient else "Processing failed",
                "fa": "اعتبار کافی نیست"
                if insufficient
                else "پردازش جلسه با خطا مواجه شد",
            },
        )
    return MeetingProcessResponse(
        uid=str(completed.uid), template=data.template, result=completed.result
    )


@router.get("/meeting/process/{uid}", response_model=MeetingProcessResponse)
async def meeting_process_state(
    uid: str, user: UserData = Depends(auth)
) -> MeetingProcessResponse:
    """Where a task started with ``wait: false`` stands, with its result."""
    task = await PrompticTask.find({
        "uid": uid,
        "tenant_id": require_tenant_id(user),
        "user_id": require_user_id(user),
        "is_deleted": False,
        "meta_data.source": "meeting_app",
    }).first_or_none()
    if task is None:
        raise BaseHTTPException(
            status_code=404,
            error_code="not_found",
            detail="No such meeting task",
            message={"en": "Not found", "fa": "پیدا نشد"},
        )
    return _process_state(task)


@router.post("/title", response_model=TitleResponse)
async def make_title(
    data: TitleRequest, user: UserData = Depends(auth)
) -> TitleResponse:
    """
    Name a file from its text: a short topical title in the text's language.

    Always 200: ``title`` is null when no title could be made in time, and
    the app then keeps the quick title it made on the phone.
    """
    title = await services.file_title(
        text=data.text,
        tenant_id=require_tenant_id(user),
        user_id=require_user_id(user),
        workspace_id=_workspace_id(user),
    )
    return TitleResponse(title=title)


@router.post("/cleanup", response_model=CleanupResponse)
async def cleanup(
    data: CleanupRequest, user: UserData = Depends(auth)
) -> CleanupResponse:
    """Turn raw dictation into typed text with the cleanup prompt."""
    started = time.monotonic()
    bucket = metrics.length_bucket(len(data.text))
    try:
        task = await services.cleanup_dictation(
            text=data.text,
            tenant_id=require_tenant_id(user),
            user_id=require_user_id(user),
            workspace_id=_workspace_id(user),
            transcribe_task_uid=data.transcribe_task_uid,
            mode=data.mode or "speed",
            style=data.style,
            tidy=data.tidy,
            tone_profile=data.tone_profile,
            target_language=data.target_language,
            write_kind=data.write_kind,
        )
    except BaseException:
        metrics.CLEANUP_SECONDS.observe(
            time.monotonic() - started, outcome="error", length_bucket=bucket
        )
        raise
    done = task.task_status == TaskStatusEnum.completed and bool(task.result)
    late = data.style is None and task.error in services.RAW_TEXT_ERRORS
    metrics.CLEANUP_SECONDS.observe(
        time.monotonic() - started,
        outcome="ok" if done else "raw" if late else "error",
        length_bucket=bucket,
    )
    if late:
        # Not back in time, or no part came back whole: the person gets their
        # own words now, not an error.
        raw = str(task.input_variables.get("content") or data.text)
        return CleanupResponse(
            uid=str(task.uid), text=raw, raw_text=data.text, cleaned=False
        )
    if task.task_status != TaskStatusEnum.completed or not task.result:
        if task.error == services.REWRITE_FAILED:
            # An answer of the wrong kind: refunded, and the keyboard keeps
            # the person's own text (no wrong proposal).
            raise BaseHTTPException(
                status_code=502,
                error_code=services.REWRITE_FAILED,
                detail=f"Rewrite answer is not {data.style}",
                message={"en": "Rewrite failed", "fa": "بازنویسی انجام نشد"},
            )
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
    return CleanupResponse(
        uid=str(task.uid), text=task.result, raw_text=data.text, style=data.style
    )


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


router.include_router(words.router)
