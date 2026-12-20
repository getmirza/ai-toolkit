"""
Subtitled video: a user's own video with its subtitles burned into the picture.

Source: product request 2026-12-20 (the bot offers, besides the SRT file, the
video itself with subtitles on it). The lines are the ones ``subtitle_export``
makes (original language free, a translation billed once per language and
kept on the task); this module only draws them onto the video with ffmpeg.
Only a video the user sent (the Media file of a transcribe task) is used:
links keep their sound only. Sizes, time and rate limits are the highlight
clip's, because both are one local re-encode; the price has its own entry
(``finance.estimate_subtitle_video_cost``).
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import httpx

from server.config import Settings
from utils.billing import finance
from utils.integrations.media import upload_file
from utils.redis_client import get_redis

from .audio_export import AudioExportError, _run, is_media_url, probe_duration_s
from .highlight_export import (
    _FFMPEG_SLOTS,
    RATE_WINDOW_SECONDS,
    _fetch_to_file,
    _has_video,
    choose_encoding,
)
from .services import MediaNotReadableError, wait_until_readable
from .subtitle_export import (
    LANGUAGES,
    ORIGINAL,
    SubtitleExportError,
    export_subtitles,
)

logger = logging.getLogger(__name__)

# Vazirmatn is installed in the image (Dockerfile, Persian fonts). libass
# shapes and orders right-to-left text itself. Sizes are in libass' own
# 384x288 script space, so one value fits every video height.
SUBTITLE_STYLE = (
    "FontName=Vazirmatn,FontSize=15,Bold=1,PrimaryColour=&H00FFFFFF,"
    "OutlineColour=&H00000000,BorderStyle=1,Outline=2,Shadow=0,"
    "Alignment=2,MarginV=14"
)


# A whole video is encoded in one ffmpeg call (measured 2026-12-20: about 9x
# real time on a busy uln, 720p, 2 threads). An hour takes about seven minutes,
# well inside the call's limit; longer sources would hold the single ffmpeg slot
# for a quarter of an hour or more and then be killed.
MAX_SOURCE_SECONDS = 3600


@dataclass(frozen=True, slots=True)
class SubtitleVideo:
    """A subtitled video stored in Media."""

    url: str
    size_bytes: int
    duration_s: float
    filename: str
    language: str
    usage_amount: float = 0.0

    def as_dict(self) -> dict[str, object]:
        """Return the JSON shape sent to clients."""
        return {
            "url": self.url,
            "size_bytes": self.size_bytes,
            "duration_s": self.duration_s,
            "filename": self.filename,
            "language": self.language,
            "usage_amount": self.usage_amount,
        }


def build_video_filter(height: int, srt_path: Path) -> str:
    """Scale to at most ``height`` lines, draw the SRT, give plain pixels."""
    return (
        f"scale=-2:'min({height},trunc(ih/2)*2)',"
        f"subtitles={srt_path}:force_style='{SUBTITLE_STYLE}',format=yuv420p"
    )


async def _burn(src: Path, srt: Path, dst: Path, duration: float) -> None:
    """Encode ``src`` with the subtitles drawn on it, to fit the size limit."""
    height, kbps = choose_encoding(duration)
    await _run(
        "ffmpeg", "-y", "-v", "error", "-i", str(src),
        "-vf", build_video_filter(height, srt),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
        "-maxrate", f"{kbps}k", "-bufsize", f"{2 * kbps}k", "-threads", "2",
        "-c:a", "aac", "-b:a", "64k", "-ar", "44100", "-ac", "2",
        "-movflags", "+faststart", str(dst),
        timeout=Settings.highlight_clip_timeout_seconds,
    )  # fmt: skip


async def _check_rate(user_id: str) -> None:
    """Allow ``Settings.highlight_clip_per_hour`` videos per user per hour."""
    redis = get_redis()
    if redis is None:
        return
    try:
        key = f"subtitle_video:rate:{user_id}"
        count = await redis.incr(key)
        if count == 1:
            await redis.expire(key, RATE_WINDOW_SECONDS)
    except Exception:
        logger.exception("subtitle_video.rate_limit_unavailable")
        return
    if count > Settings.highlight_clip_per_hour:
        raise AudioExportError("rate_limited")


def _idempotency_key(task_uid: str, language: str) -> str:
    """One video of one task in one language is charged once."""
    digest = hashlib.sha1(language.encode(), usedforsecurity=False).hexdigest()
    return f"subtitle_video:{task_uid}:{digest[:12]}"


async def export_subtitle_video(task: object, language: str | None) -> SubtitleVideo:
    """Burn the subtitles of a transcribe ``task`` into its video, bill it, store it."""
    url = str(getattr(task, "file_url", "") or "")
    if not is_media_url(url):
        raise AudioExportError("unsupported_source")
    key = language or ORIGINAL
    if language is not None and language not in LANGUAGES:
        raise AudioExportError("unsupported_language")
    workspace_id = getattr(task, "workspace_id", None)
    floor = finance.estimate_subtitle_video_cost(0)
    if (
        await finance.check_quota(
            str(task.user_id), floor, raise_exception=False, workspace_id=workspace_id
        )
        < floor
    ):
        raise AudioExportError("insufficient_quota")
    await _check_rate(str(task.user_id))
    logger.info("subtitle_video.start task=%s language=%s", task.uid, key)
    with tempfile.TemporaryDirectory(prefix="subtitle-video-") as directory:
        folder = Path(directory)
        dst = folder / "subtitled.mp4"
        try:
            async with asyncio.timeout(Settings.highlight_clip_timeout_seconds):
                # A translation is billed by ``export_subtitles`` itself, once
                # per language; the original lines are free. It runs inside the
                # deadline, so the whole request ends before the bot gives up.
                try:
                    subtitles = await export_subtitles(task, language)
                except SubtitleExportError as exc:
                    raise AudioExportError(exc.code) from exc
                duration, amount = await _make_under_slot(
                    task, url, subtitles.content, workspace_id, folder, dst
                )
                if dst.stat().st_size > Settings.highlight_clip_max_bytes:
                    raise AudioExportError("too_large")
                return await _store_and_bill(
                    task, dst, key, duration, amount, workspace_id
                )
        except TimeoutError:
            raise AudioExportError("transcode_timeout") from None
        except httpx.HTTPError as exc:
            logger.warning("subtitle_video.storage_failed %s", exc)
            raise AudioExportError("media_unreadable") from exc


async def _make_under_slot(
    task: object,
    url: str,
    srt: str,
    workspace_id: str | None,
    folder: Path,
    dst: Path,
) -> tuple[float, float]:
    """Fetch, price-check and encode while owning the single ffmpeg slot."""
    async with _FFMPEG_SLOTS:
        src = folder / "source"
        await _fetch_to_file(url, src)
        if not await _has_video(src):
            raise AudioExportError("not_video")
        duration = await probe_duration_s(src)
        limit = min(MAX_SOURCE_SECONDS, Settings.highlight_clip_max_source_seconds)
        if duration > limit:
            raise AudioExportError("source_too_long")
        amount = finance.estimate_subtitle_video_cost(duration / 60)
        quota = await finance.check_quota(
            str(task.user_id), amount, raise_exception=False,
            workspace_id=workspace_id,
        )  # fmt: skip
        if quota < amount:
            raise AudioExportError("insufficient_quota")
        srt_path = folder / "subtitles.srt"
        srt_path.write_text(srt, encoding="utf-8")
        await _burn(src, srt_path, dst, duration)
        src.unlink(missing_ok=True)
        return duration, amount


async def _store_and_bill(
    task: object,
    path: Path,
    language: str,
    duration: float,
    amount: float,
    workspace_id: str | None,
) -> SubtitleVideo:
    """Store the video, wait until it can be read, then charge for it."""
    size = path.stat().st_size
    name = re.sub(r"[^A-Za-z0-9_-]", "", str(task.uid))[:12] or "video"
    filename = f"subtitled_{name}.{language}.mp4"
    with path.open("rb") as video_file:
        stored = await upload_file(
            video_file,
            user_id=str(task.user_id),
            workspace_id=workspace_id,
            filename=filename,
            content_type="video/mp4",
        )
    try:
        await wait_until_readable(stored)
    except MediaNotReadableError as exc:
        logger.warning("subtitle_video.media_unreadable task=%s %s", task.uid, exc)
        raise AudioExportError("media_unreadable") from exc
    charged = 0.0
    try:
        usage = await finance.meter_cost(
            str(task.user_id),
            amount,
            meta_data={
                "service": "subtitle_video",
                "task_uid": task.uid,
                "language": language,
            },
            workspace_id=workspace_id,
            idempotency_key=_idempotency_key(str(task.uid), language),
        )
        charged = float(usage.amount) if usage else 0.0
    except Exception:
        logger.exception("subtitle_video.metering_failed task=%s", task.uid)
    logger.info(
        "subtitle_video.done task=%s language=%s bytes=%s amount=%s",
        task.uid, language, size, charged,
    )  # fmt: skip
    return SubtitleVideo(
        url=stored,
        size_bytes=size,
        duration_s=round(duration, 1),
        filename=filename,
        language=language,
        usage_amount=round(charged, 2),
    )
