"""Transcription task processing services."""

import asyncio
import logging
import math
import mimetypes
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from decimal import Decimal
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from beanie.exceptions import CollectionWasNotInitialized
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from fastapi_mongo_base.tasks import TaskStatusEnum
from soniox import SonioxClient
from soniox.languages import Language
from soniox.types import (
    TranscriptionConfig,
    TranscriptionJob,
    TranscriptionJobStatus,
    TranscriptionResult,
    TranscriptionWebhook,
)

from apps.library import hooks as library_hooks
from server.config import Settings
from utils import conditions, free_fallback, task_metrics, texttools
from utils.billing import finance
from utils.billing.attempts import attempt_meta
from utils.downloaders.gdrive import is_gdrive_url
from utils.files.mime import check_file_type
from utils.free_fallback.policy import FallbackState
from utils.inline_source import is_media_reference
from utils.integrations.media import (
    internal_media_url,
    provider_safe_url,
    public_media_url,
    upload_file,
)
from utils.prom import REGISTRY, Counter
from utils.secret_scrub import redact_url

from . import (
    audio_extract,
    batch_price,
    compose,
    diarizer,
    download_retry,
    eta,
    soniox_files,
    speakers,
)
from . import chunker_ffmpeg as chunker
from .auto_structure import maybe_structure_long_transcript
from .models import TranscribeTask
from .schemas import ChunkMetadata
from .subtitles import SubtitleCue, cues_from_tokens, from_stored, to_stored
from .x_media import XMediaDownloadError, download_x_audio
from .x_post import (
    XPost,
    XPostUnavailableError,
    fetch_x_post,
    with_photo_sections,
)
from .x_url import is_social_video_url, is_x_video_url

CHUNK_STORAGE_ROOT = Path(Settings.storage_path) / "transcribe-chunks"
_soniox_client: SonioxClient | None = None


class SonioxConfigurationError(RuntimeError):
    """Raised when Soniox is used without its required configuration."""


class TranscriptionJobError(RuntimeError):
    """Raised when a Soniox transcription job fails."""


class LazySonioxClient:
    """Patchable lazy proxy for Soniox API methods."""

    def _client(self) -> SonioxClient:
        global _soniox_client
        if _soniox_client is None:
            if not Settings.soniox_api_key:
                error = SonioxConfigurationError("SONIOX_API_KEY is not configured")
                raise error
            _soniox_client = SonioxClient(Settings.soniox_api_key)
        return _soniox_client

    async def transcribe_url_async(
        self,
        url: str,
        config: TranscriptionConfig | None = None,
        **kwargs: object,
    ) -> TranscriptionJob:
        """Proxy transcribe URL calls to a lazily-created client."""
        return await self._client().transcribe_url_async(url, config, **kwargs)

    async def transcribe_file_async(
        self,
        file_path: str,
        config: TranscriptionConfig | None = None,
        **kwargs: object,
    ) -> TranscriptionJob:
        """Proxy transcribe file calls to a lazily-created client."""
        return await self._client().transcribe_file_async(file_path, config, **kwargs)

    async def delete_file_async(self, file_id: str) -> None:
        """Delete an uploaded file from Soniox storage (the SDK has no call)."""
        # Uploads stay in Soniox storage until deleted.
        async with self._client()._get_async_client() as client:
            response = await client.delete(f"/v1/files/{file_id}")
        if response.status_code not in {200, 204, 404}:
            response.raise_for_status()

    async def get_transcription_job_async(
        self,
        job_id: str,
    ) -> TranscriptionJob:
        """Proxy job lookup calls to a lazily-created client."""
        return await self._client().get_transcription_job_async(job_id)

    async def get_transcription_result_async(
        self,
        job_id: str,
    ) -> TranscriptionResult:
        """Proxy result lookup calls to a lazily-created client."""
        return await self._client().get_transcription_result_async(job_id)


soniox = LazySonioxClient()


def get_soniox_client() -> LazySonioxClient:
    """Create a Soniox client only when transcription processing is requested."""
    return soniox


# Paid economy tier: the local Shenava sidecar at one tenth of the Soniox
# price, run right away (no free-queue wait). Unfunded economy tasks still
# fall back to the grace queue like any other.
ECONOMY_PROVIDER = "shenava"


def _task_provider(task: TranscribeTask) -> str:
    """Return a valid provider value from persisted tasks or loose test doubles."""
    provider = getattr(task, "provider", "soniox")
    return provider if isinstance(provider, str) else "soniox"


# Readiness budget for a source file someone else uploaded to Media. mirza-bot
# uploads do not block. On 2026-10-20 three of its mp3s were still unreadable
# after a 5 x 1 s probe, yet Soniox read each of them with 200 about 6 s after
# the upload.
SOURCE_READY_ATTEMPTS = 15
SOURCE_READY_DELAY_S = 2.0


class MediaNotReadableError(RuntimeError):
    """A just-uploaded Media file never became readable; do not hand it on."""

    def __init__(
        self,
        url: str,
        *,
        attempts: int,
        last_status: int | None,
        last_error: str | None,
    ) -> None:
        """Keep the redacted URL and the last observed answer."""
        self.url = redact_url(url)
        self.attempts = attempts
        self.last_status = last_status
        self.last_error = last_error
        super().__init__(
            f"media_unreadable url={self.url} attempts={attempts} "
            f"last_status={last_status} last_error={last_error}"
        )


async def wait_until_readable(
    url: str, *, attempts: int = 15, delay: float = 2.0
) -> None:
    """
    Wait until Media serves a just-uploaded file, or raise.

    Source: 2026-10-16 Media log. Soniox's first GET of a fresh upload got 404
    and the job failed with "File download failed"; seconds later the same URL
    answered 200. Until 2026-10-22 this gave up with a warning and the caller
    handed the unreadable URL to the STT provider anyway (3 times on 10-20).

    Raises:
        MediaNotReadableError: no attempt got a status below 400.
    """
    last_status: int | None = None
    last_error: str | None = None
    for attempt in range(attempts):
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                response = await client.get(url, headers={"Range": "bytes=0-0"})
            if response.status_code < 400:
                return
            last_status, last_error = response.status_code, None
        except httpx.HTTPError as exc:
            last_status, last_error = None, type(exc).__name__
            logging.debug("Media not reachable yet for %s", redact_url(url))
        if attempt < attempts - 1:
            await asyncio.sleep(delay)
    raise MediaNotReadableError(
        url, attempts=attempts, last_status=last_status, last_error=last_error
    )


VIDEO_EXTENSIONS = {
    ".mp4",
    ".mkv",
    ".mov",
    ".avi",
    ".webm",
    ".flv",
    ".wmv",
    ".m4v",
    ".3gp",
    ".ts",
}


def is_video_file_url(url: str | None, meta: dict[str, object] | None = None) -> bool:
    """Return whether url or task metadata indicates a video file."""
    if meta:
        ct = str(meta.get("content_type") or "").lower()
        if ct == "video":
            return True
        st = str(meta.get("source_type") or "").lower()
        if any(ext.lstrip(".") in st for ext in VIDEO_EXTENSIONS):
            return True
        hint = str(meta.get("file_name_hint") or "").lower()
        if any(hint.endswith(ext) for ext in VIDEO_EXTENSIONS):
            return True
    if not url:
        return False
    parsed = urlparse(url)
    suffix = Path(parsed.path).suffix.lower()
    return suffix in VIDEO_EXTENSIONS


async def extract_audio_from_video_bytes(video_bytes: bytes) -> bytes:
    """Extract audio stream from video using ffmpeg without re-encoding."""
    with tempfile.TemporaryDirectory(prefix="mirza-extract-audio-") as tmpdir:
        src = Path(tmpdir) / "input.video"
        dst = Path(tmpdir) / "output.m4a"
        src.write_bytes(video_bytes)

        # 1. Try fast stream copy (-c:a copy) without re-encoding
        cmd_copy = ["ffmpeg", "-y", "-i", str(src), "-vn", "-c:a", "copy", str(dst)]
        proc = await asyncio.create_subprocess_exec(
            *cmd_copy,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await proc.communicate()

        if proc.returncode == 0 and dst.exists() and dst.stat().st_size > 0:
            return dst.read_bytes()

        # 2. Fallback to re-encoding audio to mono 64k mp3 if codec incompatible
        dst_mp3 = Path(tmpdir) / "output.mp3"
        cmd_transcode = [
            "ffmpeg",
            "-y",
            "-i",
            str(src),
            "-vn",
            "-ac",
            "1",
            "-b:a",
            "64k",
            str(dst_mp3),
        ]
        proc_trans = await asyncio.create_subprocess_exec(
            *cmd_transcode,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await proc_trans.communicate()
        if (
            proc_trans.returncode == 0
            and dst_mp3.exists()
            and dst_mp3.stat().st_size > 0
        ):
            return dst_mp3.read_bytes()

    raise RuntimeError("audio_extraction_failed")


async def _prepare_video_audio(task: TranscribeTask) -> None:
    """If task is a video, extract its audio, upload to media, and replace file_url."""
    if not is_video_file_url(task.file_url, getattr(task, "meta_data", None)):
        return
    task.processing_phase = "video_audio_extraction"
    await task.update_and_emit(processing_phase=task.processing_phase)
    logging.info("Task %s is video, extracting audio stream...", task.uid)
    content = await task.file_content()
    video_bytes = content.getvalue()
    if not video_bytes:
        return
    audio_bytes = await extract_audio_from_video_bytes(video_bytes)
    base_name = "audio"
    if task.meta_data and task.meta_data.get("file_name_hint"):
        base_name = Path(str(task.meta_data["file_name_hint"])).stem
    audio_filename = f"{base_name}.m4a"

    audio_url = await upload_file(
        BytesIO(audio_bytes),
        user_id=task.user_id,
        workspace_id=task.workspace_id,
        filename=audio_filename,
        content_type="audio/mp4",
    )
    # Switch to the extracted audio only once it is readable; on failure the
    # caller logs it and keeps the original video URL.
    await wait_until_readable(audio_url)
    _remember_video_source(task)
    task.file_url = audio_url
    task._file_content = BytesIO(audio_bytes)
    logging.info("Task %s video audio extracted -> %s", task.uid, audio_url)


def _remember_video_source(task: TranscribeTask) -> None:
    """Keep where the picture came from before the task is swapped to sound.

    The subtitled-video export burns the lines into this source again.
    """
    meta = task.meta_data or {}
    url = task.file_url
    if meta.get("video_source_url") or not isinstance(url, str):
        return  # a retry sees the sound; keep the first record
    if len(url) > 2048 or not url.startswith(("http://", "https://")):
        return
    task.meta_data = {**meta, "video_source_url": url}


async def _prepare_x_video(task: TranscribeTask) -> None:
    """Resolve an X URL and replace it with an owned Media URL."""
    _remember_video_source(task)
    audio = await download_x_audio(
        task.file_url,
        cobalt_url=Settings.cobalt_api_url,
    )
    task.file_url = await upload_file(
        BytesIO(audio.content),
        user_id=task.user_id,
        workspace_id=task.workspace_id,
        filename=audio.filename,
        content_type="audio/mpeg",
    )
    await wait_until_readable(task.file_url)


async def _read_x_post(task: TranscribeTask) -> XPost | None:
    """Read X post text up front; ``None`` when the URL is not an X status."""
    if not (isinstance(task.file_url, str) and is_x_video_url(task.file_url)):
        return None
    try:
        return await fetch_x_post(task.file_url)
    except XPostUnavailableError as exc:
        logging.warning("X post text unavailable for %s: %s", task.uid, exc)
        return None


_ALLOWED_X_PHOTO_HOSTS = frozenset({"pbs.twimg.com", "ton.twimg.com"})
_MAX_X_PHOTO_BYTES = 15 * 1024 * 1024
_X_PHOTO_TIMEOUT_S = 20.0

X_POST_MEDIA_GAPS = REGISTRY.register(
    Counter(
        "mirza_toolkit_x_post_media_gaps_total",
        "X post media that could not be extracted or had an unsupported type.",
        {
            "reason": (
                "photo_download_failed",
                "photo_ocr_failed",
                "unsupported_media_type",
                "unsafe_photo_url",
            )
        },
    )
)


def _is_allowed_x_photo_url(url: str) -> bool:
    """Allow only official X image CDN HTTPS URLs (SSRF boundary)."""
    parsed = urlparse(url)
    return (
        parsed.scheme == "https"
        and (parsed.hostname or "").lower() in _ALLOWED_X_PHOTO_HOSTS
    )


async def _ocr_one_x_photo(
    client: httpx.AsyncClient, url: str, alt_text: str
) -> tuple[str, str, str, str | None]:
    """Download and OCR one X photo; never raises. Returns (url, alt, text, failure_reason)."""
    if not _is_allowed_x_photo_url(url):
        return url, alt_text, "", "unsafe_photo_url"
    try:
        response = await client.get(url)
        response.raise_for_status()
        content = response.content
        if not content or len(content) > _MAX_X_PHOTO_BYTES:
            return url, alt_text, "", "photo_download_failed"
    except Exception as exc:
        logging.warning("X post photo download failed (%s): %s", url, exc)
        return url, alt_text, "", "photo_download_failed"
    try:
        from apps.ocr.ocr_services import ocr_to_text

        extracted = await ocr_to_text(BytesIO(content), block_type="image")
    except Exception as exc:
        logging.warning("X post photo OCR failed (%s): %s", url, exc)
        return url, alt_text, "", "photo_ocr_failed"
    return url, alt_text, extracted or "", None


async def _extract_x_post_photos(
    post: XPost, task_uid: str
) -> tuple[list[tuple[str, str, str]], int, int]:
    """Extract text from photos attached to an X post, best-effort."""
    if not post.photo_urls:
        return [], 0, 0
    alts = post.photo_alts + ("",) * max(0, len(post.photo_urls) - len(post.photo_alts))
    async with httpx.AsyncClient(
        timeout=_X_PHOTO_TIMEOUT_S, follow_redirects=True
    ) as client:
        results = await asyncio.gather(
            *(
                _ocr_one_x_photo(client, url, alt)
                for url, alt in zip(post.photo_urls, alts, strict=False)
            )
        )
    extractions: list[tuple[str, str, str]] = []
    succeeded = 0
    failed = 0
    for url, alt, extracted, failure_reason in results:
        extractions.append((url, alt, extracted))
        if failure_reason:
            failed += 1
            X_POST_MEDIA_GAPS.inc(reason=failure_reason)
            logging.warning(
                "x_post.media_gap task=%s reason=%s url=%s",
                task_uid,
                failure_reason,
                url,
            )
        else:
            succeeded += 1
    return extractions, succeeded, failed


async def _complete_with_x_post(task: TranscribeTask, post: XPost) -> TranscribeTask:
    """
    Finish an X task with the post's own text (and photo OCR) instead of audio.

    Text-only posts, photo posts, and X Articles have no audio for Soniox;
    before this, they ran Cobalt/yt-dlp, failed, and the user got a generic error.
    Billed like a webpage read, not as a transcription minute.
    """
    amount = finance.estimate_fixed_cost("webpage", "per_request")
    quota = await finance.check_quota(
        task.user_id,
        amount,
        raise_exception=False,
        workspace_id=task.workspace_id,
    )
    if quota < amount:
        return await save_error(task, "insufficient_quota")
    usage = None
    try:
        usage = await finance.meter_cost(
            task.user_id,
            amount,
            meta_data={
                "service": "webpage",
                "provider": "fxtwitter",
                "task_uid": task.uid,
            },
            workspace_id=task.workspace_id,
        )
    except Exception as exc:
        finance.log_metering_failure(task.uid, exc, kind="x_post")
    photo_extractions, ocr_ok, ocr_failed = await _extract_x_post_photos(post, task.uid)
    for dropped in post.dropped_media_types:
        X_POST_MEDIA_GAPS.inc(reason="unsupported_media_type")
        logging.warning(
            "x_post.media_gap task=%s reason=unsupported_media_type type=%s",
            task.uid,
            dropped,
        )
    markdown = with_photo_sections(post, photo_extractions)
    task.result = markdown
    task.task_status = TaskStatusEnum.completed
    task.usage_amount = float(usage.amount) if usage else amount
    task.usage_id = usage.uid if usage else None
    provider_meta: dict[str, Any] = {
        "provider": "fxtwitter",
        "source": "x_post",
        "title": post.title,
        "has_video": False,
        "has_photos": bool(post.photo_urls),
        "photo_count": len(post.photo_urls),
        "photo_ocr_succeeded": ocr_ok,
        "photo_ocr_failed": ocr_failed,
        "photo_urls": list(post.photo_urls),
    }
    if post.dropped_media_types:
        provider_meta["dropped_media_types"] = list(post.dropped_media_types)
    task.provider_meta = provider_meta
    await task.update_and_emit(task_report="Task processed successfully")
    await conditions.get_conditions().release_condition(task.uid)
    return task


async def _prepare_social_video_or_finish(
    task: TranscribeTask, x_post: XPost | None
) -> TranscribeTask | None:
    """Fetch social audio; return a finished task when audio is unavailable."""
    try:
        await _prepare_x_video(task)
    except XMediaDownloadError as exc:
        if exc.plan is not None:
            task.provider_meta = {
                "recovery": {
                    "status": "exhausted",
                    "plan": {
                        "providers": list(exc.plan.providers),
                        "reason": exc.plan.reason,
                    },
                }
            }
        if x_post is not None:
            logging.warning(
                "X audio unavailable for %s (%s); using post text", task.uid, exc
            )
            return await _complete_with_x_post(task, x_post)
        return await save_error(task, f"x_video_unavailable:{exc}")
    return None


async def _route_unfunded(task: TranscribeTask) -> TranscribeTask:
    """Queue an unfunded task on the free tier, else keep the quota error."""
    routed = await free_fallback.route_task(task, free_fallback.Capability.stt)
    if routed is free_fallback.RouteResult.queued:
        # Wake blocking callers so they get the queued status and notice.
        await conditions.get_conditions().release_condition(task.uid)
        return task
    return await save_error(task, "insufficient_quota")


DURATION_PROBE_TIMEOUT_S = 60

PRECHECK_DURATION = REGISTRY.register(
    Counter(
        "mirza_toolkit_transcribe_precheck_duration_total",
        "Audio with no declared duration, measured before the coin check or not.",
        {"result": ("measured", "unknown")},
    )
)


async def _measure_duration(task: TranscribeTask) -> None:
    """
    Fill in the duration of a file on our Media, so the coin check prices it.

    Bale sends none, and the check then priced a long file as one minute while
    the charge after the transcription was refused (2027-01-02). Only our own
    Media is read; on any failure the check goes on as before.
    """
    if task.audio_duration > 0 or not isinstance(task.file_url, str):
        return
    url = internal_media_url(task.file_url)
    if not url:
        return
    try:
        await wait_until_readable(
            url, attempts=3, delay=SOURCE_READY_DELAY_S
        )
        duration_ms = await asyncio.wait_for(
            asyncio.to_thread(chunker._get_audio_duration_ms, url),
            DURATION_PROBE_TIMEOUT_S,
        )
    except Exception as exc:
        # The type only: the message of a probe failure carries the file URL.
        logging.warning(
            "duration unknown before coin check task=%s error=%s",
            task.uid,
            type(exc).__name__,
        )
        PRECHECK_DURATION.inc(result="unknown")
        return
    task.audio_duration_seconds = duration_ms / 1000
    PRECHECK_DURATION.inc(result="measured")


async def _quota_for_transcription(
    task: TranscribeTask, provider: str
) -> tuple[Decimal | float, Decimal | float]:
    """Return ``(coins the user can spend, coins this transcription needs)``."""
    await _measure_duration(task)
    estimated_minutes = task.audio_duration / 60
    if estimated_minutes <= 0:
        estimated_minutes = 1
    estimated_cost = batch_price.transcription_cost(
        task,
        finance.estimate_transcribe_cost(
            minutes=estimated_minutes,
            provider=provider,
        ),
    )
    quota = await finance.check_quota(
        task.user_id,
        estimated_cost,
        raise_exception=False,
        workspace_id=task.workspace_id,
    )
    return quota, estimated_cost


async def _check_and_deduct_quota(task: TranscribeTask, provider: str) -> bool:
    """Pre-flight quota deduction for transcribe."""
    quota, estimated_cost = await _quota_for_transcription(task, provider)
    return quota >= estimated_cost


def _choice_conflict() -> BaseHTTPException:
    return BaseHTTPException(
        status_code=409,
        error_code="free_choice_not_pending",
        detail="No free-tier question is open for this task.",
        message={"en": "No free-tier question is open for this task."},
    )


async def _hold_for_free_choice(
    task: TranscribeTask, *, quota: Decimal | float, cost: Decimal | float
) -> TranscribeTask:
    """
    Stop an opted-in unfunded task until the user answers the question.

    Nothing is processed and nothing is charged; the free tier starts only
    through ``choose_free_fallback``.
    """
    task.fallback_state = "needs_choice"
    task.fallback_choice_amount = float(cost)
    task.fallback_choice_balance = float(quota)
    task.fallback_asked_at = datetime.now(UTC)
    task.task_status = TaskStatusEnum.init
    logging.info(
        "free_fallback.choice_asked capability=stt task=%s required=%s balance=%s",
        task.uid,
        float(cost),
        float(quota),
    )
    await task.update_and_emit(task_report="Waiting for the user's free-tier choice")
    await conditions.get_conditions().release_condition(task.uid)
    return task


async def choose_free_fallback(task: TranscribeTask, choice: str) -> TranscribeTask:
    """
    Apply the user's answer to the free-tier question.

    ``free`` queues the task on the free tier exactly as automatic routing
    does. ``decline`` ends it without processing. Repeating the same answer
    returns the task unchanged; the other answer after one is a conflict.
    """
    target: FallbackState = "choosing" if choice == "free" else "declined"
    claimed_at = datetime.now(UTC)
    if not await _claim_choice(task, target, claimed_at):
        # Another tap (or request) answered first, or no question is open.
        return await _settled_choice(task, choice)

    # Mirror the claim in memory: the route saves this whole object, and a stale
    # value there would erase the claim time in the database.
    task.fallback_state = target
    task.fallback_choice_at = claimed_at
    logging.info(
        "free_fallback.choice_made capability=stt task=%s choice=%s", task.uid, choice
    )
    if choice == "decline":
        return await save_error(task, DECLINED_FREE_CHOICE_CODE)

    try:
        routed = await free_fallback.route_task(task, free_fallback.Capability.stt)
    except Exception as exc:
        # Never leave the claim behind: the question goes back, so a re-tap works.
        released = await _release_claim(task)
        logging.exception(
            "free_fallback.choice_failed capability=stt task=%s released=%s",
            task.uid,
            released,
        )
        raise BaseHTTPException(
            status_code=503,
            error_code="free_choice_unavailable",
            detail="The free-tier answer could not be recorded. Try again.",
            message={"en": "The free-tier answer could not be recorded. Try again."},
        ) from exc
    if routed is free_fallback.RouteResult.queued:
        await conditions.get_conditions().release_condition(task.uid)
        return task
    task.fallback_state = "failed"
    return await save_error(task, "insufficient_quota")


async def _release_claim(task: TranscribeTask) -> bool:
    """Put a claimed question back to needs_choice; False when it was no longer ours."""
    collection = TranscribeTask.get_pymongo_collection()
    released = await collection.find_one_and_update(
        {"uid": task.uid, "fallback_state": "choosing"},
        {"$set": {"fallback_state": "needs_choice"}},
    )
    if released is not None:
        task.fallback_state = "needs_choice"
    return released is not None


# Error code of a declined question. Not a quota code: the bot must not show a
# quota message for it (see mirza-bot routes, _notify_task_error).
DECLINED_FREE_CHOICE_CODE = "free_choice_declined"


async def _claim_choice(
    task: TranscribeTask, target: FallbackState, claimed_at: datetime
) -> bool:
    """
    Move a parked task to ``target`` in one conditional write.

    Only the first caller matches ``fallback_state == "needs_choice"``; every
    other tap or race sees no match. The check and the write are one database
    operation, so two taps (or a free tap and a decline) cannot both win.
    """
    collection = TranscribeTask.get_pymongo_collection()
    claimed = await collection.find_one_and_update(
        {"uid": task.uid, "fallback_state": "needs_choice"},
        {"$set": {"fallback_state": target, "fallback_choice_at": claimed_at}},
    )
    return claimed is not None


async def _stored_choice_state(task: TranscribeTask) -> dict[str, Any] | None:
    """Read the stored choice fields of a task (None when it no longer exists)."""
    collection = TranscribeTask.get_pymongo_collection()
    return await collection.find_one(
        {"uid": task.uid}, {"fallback_state": 1, "is_free_fallback": 1}
    )


async def _settled_choice(task: TranscribeTask, choice: str) -> TranscribeTask:
    """Answer a tap that lost the claim: repeat of the same answer, or a conflict."""
    stored = await _stored_choice_state(task) or {}
    state = stored.get("fallback_state")
    if choice == "free" and (
        stored.get("is_free_fallback") is True or state == "choosing"
    ):
        return task
    if choice == "decline" and state == "declined":
        return task
    raise _choice_conflict()


async def process_transcribe(
    task: TranscribeTask,
    *,
    force_restart: bool = False,
    sync: bool = False,
    **kwargs: object,
) -> TranscribeTask:
    """
    Process a transcription task.

    Chunk audio and submit to transcription service.
    """
    logging.info("Starting processing for task %s", task.uid)
    is_social_video = isinstance(task.file_url, str) and is_social_video_url(
        task.file_url
    )
    task.attempt_count = int((task.meta_data or {}).get("task_attempt") or 1)
    task.failure_stage = None
    task.failure_code = None
    task.failure_detail = None
    provider = _task_provider(task)
    if provider not in {"soniox", ECONOMY_PROVIDER}:
        return await save_error(
            task,
            f"Unsupported transcribe provider: {provider}",
        )
    x_post = await _read_x_post(task) if is_social_video else None
    if x_post is not None and not x_post.has_video:
        return await _complete_with_x_post(task, x_post)

    quota, estimated_cost = await _quota_for_transcription(task, provider)
    if quota < estimated_cost:
        # Ask only when the free route can really run for this caller.
        if task.ask_before_free_fallback is True and free_fallback.is_offered(
            task, free_fallback.Capability.stt
        ):
            return await _hold_for_free_choice(task, quota=quota, cost=estimated_cost)
        return await _route_unfunded(task)
    if is_social_video:
        task.processing_phase = "video_audio_extraction"
        await task.update_and_emit(processing_phase=task.processing_phase)
        finished = await _prepare_social_video_or_finish(task, x_post)
        if finished is not None:
            return finished
    else:
        # For uploaded direct videos (Telegram/Bale/Web), strip video and extract
        # lightweight audio before handing to Soniox / chunking.
        try:
            await _prepare_video_audio(task)
        except Exception:
            logging.exception(
                "Failed to prepare video audio for %s, keeping original URL",
                task.uid,
            )

    if provider == ECONOMY_PROVIDER:
        from .economy import process_economy

        return await process_economy(task, sync=sync)

    return await _compose_or_run_on_soniox(task, sync=sync)


async def _compose_or_run_on_soniox(
    task: TranscribeTask, *, sync: bool
) -> TranscribeTask:
    """Finish a meeting from its live text when it asks for that, else as before."""
    if compose.enabled_for(task):
        from . import compose_run

        # None: a doubt or an error; the whole file is transcribed.
        composed = await compose_run.run(task)
        if composed is not None:
            return composed
    return await run_on_soniox(task, sync=sync)


async def run_on_soniox(task: TranscribeTask, *, sync: bool = False) -> TranscribeTask:
    """Transcribe a prepared task (audio ready, quota checked) on Soniox."""
    task.processing_phase = "soniox_transcription"
    await task.update_and_emit(processing_phase=task.processing_phase)
    if Settings.transcribe_enable_chunking:
        logging.info("Chunked transcription enabled for task %s", task.uid)
        try:
            return await _process_chunked_transcribe(task, sync=sync)
        except Exception:
            logging.exception("Chunked transcription failed for %s", task.uid)
            if not Settings.transcribe_chunking_fallback_single:
                return await save_error(task, "chunk_transcription_failed")
            logging.info("Falling back to single job transcription for %s", task.uid)

    return await _process_single_job(task, sync=sync)


UPLOAD_ATTEMPTS = 3
UPLOAD_RETRY_DELAY_S = 3.0


async def submit_bytes(
    task: TranscribeTask,
    file_content: BytesIO,
    *,
    sniff_type: bool = False,
    suffix: str | None = None,
) -> TranscriptionJob:
    """
    Upload the audio itself to Soniox and start a job (webhook on).

    The uploaded file is noted on the task (the caller saves it) so it can be
    deleted once the task is settled.
    """
    config = _build_transcription_config(task, chunk_id=None, use_webhook=True)
    suffix = suffix or chunker._guess_extension(task.file_url)
    if sniff_type:
        mime_type = check_file_type(file_content)
        suffix = mimetypes.guess_extension(mime_type) or suffix
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp_file:
        tmp_file.write(file_content.getvalue())
        tmp_file.flush()
        # A dropped connection mid-upload is transient (2026-11-03 ReadError on
        # a Drive video); retry the same file a bounded number of times.
        for attempt in range(1, UPLOAD_ATTEMPTS + 1):
            try:
                job = await get_soniox_client().transcribe_file_async(
                    tmp_file.name, config
                )
            except httpx.TransportError:
                if attempt == UPLOAD_ATTEMPTS:
                    raise
                logging.warning(
                    "Soniox upload dropped task=%s attempt=%d/%d",
                    task.uid,
                    attempt,
                    UPLOAD_ATTEMPTS,
                )
                await asyncio.sleep(UPLOAD_RETRY_DELAY_S * attempt)
            else:
                # Note the uploaded file so it is deleted once the task settles.
                soniox_files.remember(task, getattr(job, "file_id", None))
                return job
    raise AssertionError("unreachable")  # pragma: no cover


async def _process_single_job(task: TranscribeTask, *, sync: bool) -> TranscribeTask:
    soniox = get_soniox_client()
    config = _build_transcription_config(task, chunk_id=None, use_webhook=True)
    is_gdrive = is_gdrive_url(task.file_url)
    is_stored = is_media_reference(task.file_url)
    if task.file_url.startswith("data:") or is_gdrive or is_stored:
        # Soniox fetches file_url itself in the URL branch below; it has no
        # way to get past Drive's "too large to scan" HTML interstitial the
        # way download_bytes() does, so gdrive links must be downloaded here
        # and handed to Soniox as bytes instead of as a URL for it to fetch.
        file_content = await task.file_content()
        sniff_type = is_gdrive or is_stored
        suffix = None
        if audio_extract.needs_extraction(
            file_content.getbuffer().nbytes, check_file_type(file_content)
        ):
            file_content = await audio_extract.extract_speech_audio(file_content)
            sniff_type, suffix = False, ".mp3"
        job = await submit_bytes(
            task, file_content, sniff_type=sniff_type, suffix=suffix
        )
    else:
        # Source: 2026-10-16 logs, Soniox 400 "Invalid url" for http://media:8000/...
        # (X/Instagram audio re-hosted on Media). Only the configured internal
        # Media base is rewritten to its public URL; no server-side fetch of
        # user-supplied hosts is added (SSRF).
        file_url = public_media_url(task.file_url) or task.file_url
        if "getmirza.ir" in file_url and Settings.root_url:
            file_url = file_url.replace("getmirza.ir", Settings.root_url)
        # Only our own uploads can race Media's storage write; a third-party
        # URL is fetched by the provider as is. The probe goes to the internal
        # Media base, never through the caching edge, while Soniox still gets
        # the public URL.
        probe_url = internal_media_url(task.file_url)
        if probe_url:
            try:
                await wait_until_readable(
                    probe_url,
                    attempts=SOURCE_READY_ATTEMPTS,
                    delay=SOURCE_READY_DELAY_S,
                )
            except MediaNotReadableError as exc:
                logging.exception("Transcription source unreadable for %s", task.uid)
                return await save_error(
                    task,
                    "media_unreadable",
                    failure_stage="media",
                    error_message=str(exc),
                )
        job = await soniox.transcribe_url_async(provider_safe_url(file_url), config)

    task.transcription_job_id = job.id
    task.task_status = TaskStatusEnum.processing
    task_metrics.mark_started(task, provider=_task_provider(task))
    await task.save()
    # Our diarizer works while Soniox does, so speakers rarely add waiting.
    diarizer.start(task)
    if not sync:
        from . import hedge

        hedge.schedule(task)
        return task

    await conditions.get_conditions().wait_condition(task.uid)

    try:
        finished_task = await TranscribeTask.get_item(
            task.uid,
            user_id=task.user_id,
            tenant_id=task.tenant_id,
        )
    except CollectionWasNotInitialized:
        finished_task = task
    if not finished_task or not finished_task.transcription_job_id:
        return await save_error(task, "transcription_failed")
    job_result = await soniox.get_transcription_job_async(
        finished_task.transcription_job_id
    )

    if job_result.status != TranscriptionJobStatus.COMPLETED:
        return await save_error(task, "transcription_failed")

    return await process_transcription_webhook(
        finished_task,
        TranscriptionWebhook(
            id=job_result.id,
            status=job_result.status,
        ),
    )


async def _process_chunked_transcribe(
    task: TranscribeTask, *, sync: bool
) -> TranscribeTask:
    chunk_plan = await chunker.create_chunk_plan(
        task_uid=task.uid,
        file_url=task.file_url,
        storage_root=CHUNK_STORAGE_ROOT,
        min_chunk_ms=Settings.transcribe_chunk_min_minutes * 60 * 1000,
        max_chunk_ms=Settings.transcribe_chunk_max_minutes * 60 * 1000,
        silence_len_ms=Settings.transcribe_chunk_min_silence_ms,
        silence_threshold_db=Settings.transcribe_chunk_silence_threshold,
        chunk_format=Settings.transcribe_chunk_format,
    )
    if sync:
        logging.debug("Running chunked transcription synchronously for %s", task.uid)
    logging.info(
        "Task %s chunked into %s segments",
        task.uid,
        len(chunk_plan.chunks),
    )
    task.chunks = [
        ChunkMetadata(
            chunk_id=chunk.chunk_id,
            start_ms=chunk.start_ms,
            end_ms=chunk.end_ms,
            file_path=str(chunk.file_path),
        )
        for chunk in chunk_plan.chunks
    ]
    task_metrics.mark_started(task, provider=_task_provider(task))
    await task.update_and_emit(
        task_report=f"Chunked into {len(chunk_plan.chunks)} segments",
    )
    await task.save()

    try:
        chunk_results = await _transcribe_chunks(task, chunk_plan)
    finally:
        chunk_plan.cleanup()

    ordered_results = sorted(
        chunk_results,
        key=lambda result: (result.chunk.start_ms, result.chunk.chunk_id),
    )
    task.transcription_job_id = (
        ordered_results[0].job_id if ordered_results else task.transcription_job_id
    )
    task.chunks = [
        ChunkMetadata(
            chunk_id=result.chunk.chunk_id,
            start_ms=result.chunk.start_ms,
            end_ms=result.chunk.end_ms,
            file_path=str(result.chunk.file_path),
            job_id=result.job_id,
            text=result.text,
        )
        for result in ordered_results
    ]
    await task.update_and_emit(
        task_report=f"Transcribed {len(ordered_results)} chunks",
    )
    await task.save()

    combined_text = _combine_chunk_texts(ordered_results)
    total_cost = batch_price.transcription_cost(
        task, sum(result.transcription_cost for result in ordered_results)
    )
    usage = None
    try:
        usage = await finance.meter_cost(
            task.user_id,
            total_cost,
            meta_data={
                "service": "transcribe",
                "provider": _task_provider(task),
                "chunks": len(ordered_results),
                "task_uid": task.uid,
                **batch_price.meter_meta(task),
                **attempt_meta(task),
            },
            workspace_id=task.workspace_id,
        )
    except Exception as exc:
        finance.log_metering_failure(task.uid, exc, kind="chunked")
    await conditions.get_conditions().release_condition(task.uid)
    return await save_result(
        task,
        combined_text,
        float(usage.amount) if usage else total_cost,
        usage.uid if usage else None,
        cues=[cue for result in ordered_results for cue in from_stored(result.cues)],
        # Each chunk numbers its speakers on its own, so "speaker 2" in one
        # chunk is not "speaker 2" in the next: keep the times, drop speakers.
        speaker_info=_safe_speaker_info(
            [segment for result in ordered_results for segment in result.segments],
            audio_seconds=task.audio_duration,
            skip_reason="chunked",
        ),
    )


def _safe_cues(transcript: object, offset_ms: int = 0) -> list[SubtitleCue]:
    """Subtitle cues from a Soniox result; a failure here never fails the task."""
    try:
        return cues_from_tokens(getattr(transcript, "tokens", None) or [], offset_ms)
    except Exception:
        logging.exception("transcribe.subtitle_cues_failed")
        return []


def _safe_segments(
    transcript: object,
    offset_ms: int = 0,
    turns: Sequence[speakers.Turn] | None = None,
) -> list[speakers.Segment]:
    """Speaker segments from a Soniox result; a failure here never fails the task."""
    try:
        tokens = getattr(transcript, "tokens", None) or []
        return speakers.segments_from_tokens(tokens, offset_ms, turns)
    except Exception:
        logging.exception("transcribe.speaker_segments_failed")
        return []


def _soniox_engine() -> str:
    return f"soniox:{Settings.soniox_async_model}"


def _safe_speaker_info(
    segments: Sequence[speakers.Segment],
    *,
    audio_seconds: float,
    engine: str | None = None,
    skip_reason: str | None = None,
    failed_reason: str | None = None,
    note: str | None = None,
    pending: bool = False,
) -> speakers.SpeakerInfo | None:
    """Speaker fields to save; a failure here never fails the task."""
    try:
        return speakers.build(
            segments,
            audio_seconds=audio_seconds,
            engine=engine or _soniox_engine(),
            skip_reason=skip_reason,
            failed_reason=failed_reason,
            note=note,
            pending=pending,
        )
    except Exception:
        logging.exception("transcribe.speaker_info_failed")
        return None


def _soniox_speaker_info(
    task: TranscribeTask, transcript: object
) -> tuple[speakers.SpeakerInfo | None, diarizer.Rebuild | None]:
    """
    Speakers to save with a finished Soniox text now, and how to finish later.

    Our diarizer started together with the Soniox job. If it is done, its
    speakers go out with the text. If not, the text goes out at once with
    Soniox's labels marked "pending", and the returned rebuild swaps in our
    speakers when they come (or keeps Soniox's, with a note, if they fail).
    """
    audio_seconds = task.audio_duration

    def rebuild(turns: list[speakers.Turn] | None) -> speakers.SpeakerInfo | None:
        if turns:
            return _safe_speaker_info(
                _safe_segments(transcript, turns=turns),
                audio_seconds=audio_seconds,
                engine=diarizer.ENGINE,
            )
        return _safe_speaker_info(
            _safe_segments(transcript),
            audio_seconds=audio_seconds,
            note="diarizer_unavailable",
        )

    if not diarizer.wanted(audio_seconds):
        return _safe_speaker_info(
            _safe_segments(transcript), audio_seconds=audio_seconds
        ), None
    turns = diarizer.finished_turns(task)
    if turns:
        return rebuild(turns), None
    pending = _safe_speaker_info(
        _safe_segments(transcript), audio_seconds=audio_seconds, pending=True
    )
    return pending, rebuild


def sidecar_speaker_info(
    words: Sequence[dict] | None,
    turns: Sequence[speakers.Turn] | None,
    *,
    audio_seconds: float,
    engine: str,
) -> speakers.SpeakerInfo | None:
    """
    Speakers for a Shenava transcription (economy, free tier, hedge).

    Shenava gives word times but no speakers, so speakers come only from our
    diarizer; without its turns a long audio is stored as "failed" (all
    speaker 1, times kept). Never raises.
    """
    try:
        timed = speakers.words_from_sidecar(words or [])
        if turns:
            timed = speakers.apply_turns(timed, turns)
        segments = speakers.segments_from_words(timed)
    except Exception:
        logging.exception("transcribe.sidecar_segments_failed")
        return None
    return _safe_speaker_info(
        segments,
        audio_seconds=audio_seconds,
        engine=diarizer.ENGINE if turns else engine,
        failed_reason=None if turns else "diarizer_unavailable",
    )


def sidecar_speakers(
    task: TranscribeTask,
    words: Sequence[dict] | None,
    *,
    audio_seconds: float,
    engine: str,
) -> tuple[speakers.SpeakerInfo | None, diarizer.Rebuild | None]:
    """
    Speakers to save with a finished Shenava text now, and how to finish later.

    Same rule as the Soniox path: our speakers if the diarizer is already
    done; otherwise everyone is speaker 1, marked "pending", until it is.
    """

    def rebuild(turns: list[speakers.Turn] | None) -> speakers.SpeakerInfo | None:
        return sidecar_speaker_info(
            words, turns, audio_seconds=audio_seconds, engine=engine
        )

    if not diarizer.wanted(audio_seconds):
        return rebuild(None), None
    turns = diarizer.finished_turns(task)
    if turns:
        return rebuild(turns), None
    try:
        timed = speakers.words_from_sidecar(words or [])
        segments = speakers.segments_from_words(timed)
    except Exception:
        logging.exception("transcribe.sidecar_segments_failed")
        return None, rebuild
    pending = _safe_speaker_info(
        segments, audio_seconds=audio_seconds, engine=engine, pending=True
    )
    return pending, rebuild


async def _transcribe_chunks(
    task: TranscribeTask,
    chunk_plan: chunker.ChunkPlan,
) -> list[chunker.ChunkTranscriptionResult]:
    if not chunk_plan.chunks:
        return []

    parallelism = max(1, Settings.transcribe_max_parallel_requests)
    semaphore = asyncio.Semaphore(parallelism)

    async def run_chunk(
        audio_chunk: chunker.AudioChunk,
    ) -> chunker.ChunkTranscriptionResult:
        async with semaphore:
            soniox = get_soniox_client()
            job = await soniox.transcribe_file_async(
                str(audio_chunk.file_path),
                _build_transcription_config(task, chunk_id=audio_chunk.chunk_id),
            )
            try:
                job_result = await _wait_for_job_completion(job.id)
                if job_result.status != TranscriptionJobStatus.COMPLETED:
                    error = TranscriptionJobError(
                        f"Chunk {audio_chunk.chunk_id} "
                        f"failed with status {job_result.status}"
                    )
                    raise error
                transcript = await soniox.get_transcription_result_async(job.id)
            finally:
                # The chunk's job is settled either way; its upload can go.
                await soniox_files.delete_job_file(job)
            transcription_cost = math.ceil(
                ((job_result.audio_duration_ms or audio_chunk.duration_ms) / 60000)
                * Settings.minutes_price
            )
            return chunker.ChunkTranscriptionResult(
                chunk=audio_chunk,
                job_id=job.id,
                text=transcript.text,
                audio_duration_ms=(
                    job_result.audio_duration_ms or audio_chunk.duration_ms
                ),
                transcription_cost=transcription_cost,
                cues=to_stored(_safe_cues(transcript, audio_chunk.start_ms)),
                segments=_safe_segments(transcript, audio_chunk.start_ms),
            )

    tasks = [asyncio.create_task(run_chunk(chunk)) for chunk in chunk_plan.chunks]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    errors = [result for result in results if isinstance(result, Exception)]
    if errors:
        for error in errors:
            logging.exception("Chunk transcription error: %s", error)
        raise errors[0]

    return [
        result
        for result in results
        if isinstance(result, chunker.ChunkTranscriptionResult)
    ]


async def _wait_for_job_completion(job_id: str) -> TranscriptionJob:
    soniox = get_soniox_client()
    while True:
        job = await soniox.get_transcription_job_async(job_id)
        if job.status == TranscriptionJobStatus.COMPLETED:
            return job
        if job.status == TranscriptionJobStatus.ERROR:
            error = TranscriptionJobError(f"Job {job_id} failed: {job.error_message}")
            raise error
        await asyncio.sleep(Settings.transcribe_poll_interval_seconds)


def _combine_chunk_texts(results: Sequence[chunker.ChunkTranscriptionResult]) -> str:
    ordered = sorted(
        results, key=lambda result: (result.chunk.start_ms, result.chunk.chunk_id)
    )
    parts = []
    for result in ordered:
        text = (result.text or "").strip()
        if text:
            parts.append(text)
    if not parts:
        return ""
    combined = "\n\n".join(parts)
    return texttools.normalize_text(combined)


def _build_transcription_config(
    task: TranscribeTask,
    *,
    chunk_id: int | None,
    use_webhook: bool = False,
) -> TranscriptionConfig:
    client_reference = f"{task.uid}:{chunk_id}" if chunk_id is not None else task.uid
    webhook_url = None
    if use_webhook:
        suffix = f"transcribes/{task.uid}/webhook"
        if chunk_id is not None:
            suffix = f"{suffix}/{chunk_id}"
        webhook_url = f"https://{Settings.root_url}{Settings.base_path}/{suffix}"
        from .webhook_auth import append_webhook_auth

        webhook_url = append_webhook_auth(webhook_url, task.uid)
    return TranscriptionConfig(
        model=Settings.soniox_async_model,
        context=None,
        language_hints=[Language.PERSIAN, Language.ENGLISH],
        enable_language_identification=True,
        enable_speaker_diarization=True,
        client_reference_id=client_reference,
        webhook_url=webhook_url,
        webhook_auth_header_name=None,
        webhook_auth_header_value=None,
    )


async def save_error(
    task: TranscribeTask, message: str, **kwargs: object
) -> TranscribeTask:
    """Persist a terminal error with structured provider diagnostics."""
    task.task_status = TaskStatusEnum.error
    try:
        attempt = int(getattr(task, "attempt_count", 0) or 0)
    except (TypeError, ValueError):
        attempt = 0
    if attempt <= 0:
        try:
            attempt = int(
                (getattr(task, "meta_data", None) or {}).get("task_attempt") or 1
            )
        except (TypeError, ValueError):
            attempt = 1
    task.attempt_count = attempt
    task.failure_stage = str(kwargs.get("failure_stage") or "transcription")
    task.failure_code = str(kwargs.get("failure_code") or message)
    detail = kwargs.get("error_message")
    task.failure_detail = str(detail) if detail else None
    task.provider_meta = {
        **(task.provider_meta or {}),
        "failure": {
            "stage": task.failure_stage,
            "code": task.failure_code,
            "detail": task.failure_detail,
            "attempt": task.attempt_count or 1,
            "provider": task.provider,
            "job_id": task.transcription_job_id,
            "recorded_at": datetime.now(UTC).isoformat(),
        },
    }
    await task.update_and_emit(
        task_report=message, log_type=kwargs.get("log_type", "error")
    )
    await conditions.get_conditions().release_condition(task.uid)
    logging.warning(
        "Transcription terminal failure uid=%s stage=%s code=%s attempt=%s",
        task.uid,
        task.failure_stage,
        task.failure_code,
        task.attempt_count or 1,
    )
    await soniox_files.delete_for_task(task)
    await library_hooks.settle_task(
        "transcribe", task, ok=False, reason=task.failure_code
    )
    return task


async def save_result(
    task: TranscribeTask,
    result: str,
    usage_amount: float | None = None,
    usage_id: str | None = None,
    *,
    cues: Sequence[SubtitleCue] | None = None,
    speaker_info: speakers.SpeakerInfo | None = None,
) -> TranscribeTask:
    """Save successful result for a transcription task."""
    transcript = texttools.normalize_text(result)
    task.result = transcript
    task.usage_amount = usage_amount
    task.usage_id = usage_id
    if cues:
        task.subtitle_cues = to_stored(cues)
    # Always written together with ``result`` so the two never disagree; an
    # engine without word times (economy, X posts) leaves all three empty.
    task.segments = speaker_info.segments if speaker_info else None
    task.speakers = speaker_info.speakers if speaker_info else None
    task.diarization = speaker_info.diarization if speaker_info else None
    provider_meta: dict[str, object] = {
        "provider": task.provider,
        "model": task.model,
        "usage": {"audio_duration_seconds": task.audio_duration},
    }
    from .auto_structure import should_auto_structure

    if should_auto_structure(task, transcript):
        task.processing_phase = "structuring"
        await task.update_and_emit(processing_phase=task.processing_phase)
    extras = await maybe_structure_long_transcript(task, transcript)
    if extras:
        provider_meta.update(extras)
    task.provider_meta = provider_meta
    task.processing_phase = "completed"
    task.task_status = TaskStatusEnum.completed
    await task.update_and_emit(task_report="Task processed successfully")
    eta.log_accuracy(task)
    # The result is stored: the audio we uploaded to Soniox is not needed.
    await soniox_files.delete_for_task(task)
    await library_hooks.settle_task("transcribe", task, ok=True)
    return task


async def process_transcription_webhook(
    task: TranscribeTask,
    data: TranscriptionWebhook,
) -> TranscribeTask:
    """Process transcription completion webhook and save results."""
    translation_cost = 0

    if task.task_status == TaskStatusEnum.completed:
        # Source: 2026-10 task logs. Soniox retries / stale jobs delivered
        # webhooks after completion, which re-billed or flipped results to error.
        logging.info("Ignoring webhook for completed task %s", task.uid)
        # E.g. Shenava won the hedge: the Soniox job is over now, so its
        # upload can go.
        await soniox_files.delete_for_task(task)
        return task
    if data.id and data.id == download_retry.replaced_job(task):
        # The job that could not download the file; its bytes retry runs on.
        logging.info("Ignoring webhook for replaced job %s (%s)", data.id, task.uid)
        return task
    if not task.transcription_job_id or task.transcription_job_id != data.id:
        return await process_error_webhook(task, "Transcription job ID does not match")
    if data.status != TranscriptionJobStatus.COMPLETED:
        return await process_error_webhook(task, "Transcription job status is error")
    if data.status == TranscriptionJobStatus.ERROR:
        return await process_error_webhook(task, "Transcription job status is error")

    from . import hedge

    if not await hedge.claim(task.uid, hedge.SONIOX):
        # The Shenava hedge already delivered (or is saving) this task.
        logging.info("Soniox result dropped: hedge won task %s", task.uid)
        return task

    soniox = get_soniox_client()
    job_result = await soniox.get_transcription_job_async(task.transcription_job_id)
    # Fetch the transcript before metering: if this raises, the reconciler retries
    # the task and nothing has been billed yet (no double charge on retry).
    result = await soniox.get_transcription_result_async(task.transcription_job_id)

    transcription_cost = batch_price.transcription_cost(
        task,
        finance.estimate_transcribe_cost(
            minutes=(job_result.audio_duration_ms or 0) / 60 / 1000,
            provider=task.provider,
        ),
    )
    total_cost = transcription_cost + translation_cost
    # The transcription already happened (Soniox was already paid) by the
    # time this runs -- a billing-recording failure (transient outage, or
    # actual usage running slightly over the pre-flight estimate) must be
    # logged, not allowed to withhold a result that's already been produced.
    usage = None
    try:
        usage = await finance.meter_cost(
            task.user_id,
            total_cost,
            meta_data={
                "service": "transcribe",
                "provider": task.provider,
                "model": task.model,
                "job_id": task.transcription_job_id,
                "audio_duration_ms": job_result.audio_duration_ms,
                # The part of the charge that is for the audio (the rest is
                # translation): subscription seconds lower only this part.
                "transcription_cost": transcription_cost,
                "task_uid": task.uid,
                **batch_price.meter_meta(task),
                **attempt_meta(task),
            },
            workspace_id=task.workspace_id,
        )
    except Exception as exc:
        finance.log_metering_failure(task.uid, exc, kind="webhook")
    logging.info(
        "%s %s %s %s",
        task.uid,
        job_result.audio_duration_ms,
        total_cost,
        transcription_cost,
    )

    duration_ms = job_result.audio_duration_ms
    if isinstance(duration_ms, int | float) and duration_ms > 0:
        task.audio_duration_seconds = float(duration_ms) / 1000.0

    speaker_info, finish_speakers = _soniox_speaker_info(task, result)
    await conditions.get_conditions().release_condition(task.uid)
    saved = await save_result(
        task,
        result.text,
        float(usage.amount) if usage else transcription_cost,
        usage.uid if usage else None,
        cues=_safe_cues(result),
        speaker_info=speaker_info,
    )
    diarizer.follow_up(saved, finish_speakers)
    return saved


async def process_error_webhook(
    task: TranscribeTask, message: str = ""
) -> TranscribeTask:
    """Process error webhook for a failed transcription task."""
    from . import hedge

    if task.uid in hedge.running:
        # Shenava is working on it: its result wins; if it fails, it applies
        # this error itself.
        task.meta_data = {
            **(task.meta_data or {}),
            "held_soniox_error": message or "transcription_provider_failed",
        }
        await task.save()
        logging.info("Soniox error held while hedge runs task %s", task.uid)
        return task
    if task.completion_claim == hedge.SHENAVA:
        logging.info("Soniox error ignored: hedge delivered task %s", task.uid)
        await soniox_files.delete_for_task(task)
        return task
    if not task.transcription_job_id:
        return await save_error(
            task,
            "Transcription job ID is required",
            failure_stage="provider_webhook",
        )
    soniox = get_soniox_client()
    job = await soniox.get_transcription_job_async(task.transcription_job_id)
    if download_retry.replaced_job(task) and job.status in {
        TranscriptionJobStatus.QUEUED,
        TranscriptionJobStatus.PROCESSING,
    }:
        # A late error about the replaced job; the bytes retry is still running.
        logging.info("Soniox error ignored: bytes retry runs task %s", task.uid)
        return task
    if await download_retry.retry_as_bytes(task, job):
        return task

    return await save_error(
        task,
        message or "transcription_provider_failed",
        error_message=job.error_message,
        failure_stage="provider_download_or_transcription",
        failure_code=(
            download_retry.DOWNLOAD_FAILED
            if download_retry.is_download_failure(job.error_message)
            else "soniox_job_failed"
        ),
    )
