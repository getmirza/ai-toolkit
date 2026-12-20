"""Resolve public social-media videos to audio for transcription."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
from anyio.to_thread import run_sync
from yt_dlp.utils import DownloadError

from .recovery import RecoveryPlan, create_recovery_plan
from .x_url import is_social_video_url

logger = logging.getLogger(__name__)


class XMediaDownloadError(RuntimeError):
    """Raised when a public social video cannot be resolved to audio."""

    def __init__(self, message: str, *, plan: RecoveryPlan | None = None) -> None:
        """Keep the executed recovery plan available to the task boundary."""
        super().__init__(message)
        self.plan = plan


@dataclass(frozen=True, slots=True)
class XAudio:
    """Downloaded audio and its safe filename."""

    content: bytes
    filename: str


def _extract_media_url(payload: dict[str, object]) -> str | None:
    status = payload.get("status")
    if status in {"tunnel", "redirect"}:
        value = payload.get("url")
        return value if isinstance(value, str) and value else None
    if status == "picker":
        picker = payload.get("picker")
        if isinstance(picker, list):
            for item in picker:
                if isinstance(item, dict) and item.get("type") in {"video", "gif"}:
                    value = item.get("url")
                    if isinstance(value, str) and value:
                        return value
    return None


def _download_with_yt_dlp(url: str) -> bytes:
    from yt_dlp import YoutubeDL

    with TemporaryDirectory(prefix="toolkit-x-") as directory:
        options = {
            "format": "bestaudio/best",
            "outtmpl": str(Path(directory) / "audio.%(ext)s"),
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "postprocessors": [
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "mp3",
                    "preferredquality": "128",
                }
            ],
        }
        with YoutubeDL(options) as downloader:
            downloader.download([url])
        return (Path(directory) / "audio.mp3").read_bytes()


async def _download_from_cobalt(url: str, cobalt_url: str) -> XAudio:
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(connect=10, read=300, write=30, pool=10),
        follow_redirects=True,
    ) as client:
        response = await client.post(
            cobalt_url.rstrip("/"),
            headers={"Accept": "application/json"},
            json={
                "url": url,
                "downloadMode": "audio",
                "audioFormat": "mp3",
                "disableMetadata": True,
            },
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise XMediaDownloadError("invalid_resolver_response")
        media_url = _extract_media_url(payload)
        if media_url is None:
            error = payload.get("error")
            code = error.get("code") if isinstance(error, dict) else None
            raise XMediaDownloadError(str(code or "media_not_found"))
        media_response = await client.get(media_url)
        media_response.raise_for_status()
        return XAudio(content=media_response.content, filename="social_video.mp3")


_YOUTUBE_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")


async def download_youtube_audio(video_id: str, *, cobalt_url: str) -> XAudio:
    """Download the audio of one YouTube video through Cobalt, then yt-dlp."""
    if not _YOUTUBE_ID.match(video_id):
        raise XMediaDownloadError("invalid_video_id")
    url = f"https://www.youtube.com/watch?v={video_id}"
    if cobalt_url:
        try:
            return await _download_from_cobalt(url, cobalt_url)
        except (httpx.HTTPError, XMediaDownloadError) as exc:
            logger.warning("Cobalt could not resolve YouTube audio: %s", exc)
    try:
        content = await run_sync(_download_with_yt_dlp, url)
    except (DownloadError, OSError, RuntimeError) as exc:
        raise XMediaDownloadError("youtube_unavailable") from exc
    return XAudio(content=content, filename="youtube_audio.mp3")


async def download_x_audio(url: str, *, cobalt_url: str) -> XAudio:
    """Download public social audio through Cobalt or yt-dlp."""
    if not is_social_video_url(url):
        raise XMediaDownloadError("unsupported_url")

    cobalt_error = "cobalt_disabled"
    if cobalt_url:
        try:
            return await _download_from_cobalt(url, cobalt_url)
        except (httpx.HTTPError, XMediaDownloadError) as exc:
            cobalt_error = str(exc)
            logger.warning("Cobalt could not resolve social video: %s", exc)

    plan = await create_recovery_plan(url, cobalt_error)
    logger.info("Social media recovery plan created: providers=%s", plan.providers)
    for provider in plan.providers:
        if provider != "yt-dlp":
            continue
        try:
            content = await run_sync(_download_with_yt_dlp, url)
        except (DownloadError, OSError, RuntimeError) as exc:
            logger.warning("yt-dlp recovery provider failed: %s", exc)
            continue
        return XAudio(content=content, filename="social_video.mp3")
    raise XMediaDownloadError("recovery_exhausted", plan=plan)


async def _cobalt_video_to_file(
    url: str, cobalt_url: str, dst: Path, max_bytes: int
) -> None:
    """Stream the picture of a public social video to ``dst`` through Cobalt."""
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(connect=10, read=300, write=30, pool=10),
        follow_redirects=True,
    ) as client:
        response = await client.post(
            cobalt_url.rstrip("/"),
            headers={"Accept": "application/json"},
            json={
                "url": url,
                "downloadMode": "auto",
                "videoQuality": "720",
                "disableMetadata": True,
            },
        )
        response.raise_for_status()
        payload = response.json()
        media_url = _extract_media_url(payload) if isinstance(payload, dict) else None
        if media_url is None:
            raise XMediaDownloadError("media_not_found")
        async with client.stream("GET", media_url) as media:
            media.raise_for_status()
            if int(media.headers.get("content-length") or 0) > max_bytes:
                raise XMediaDownloadError("source_too_large")
            total = 0
            with dst.open("wb") as handle:
                async for chunk in media.aiter_bytes():
                    total += len(chunk)
                    if total > max_bytes:
                        raise XMediaDownloadError("source_too_large")
                    handle.write(chunk)


def _yt_dlp_video_to_file(
    url: str, dst: Path, max_bytes: int, timeout_seconds: float
) -> None:
    from yt_dlp import YoutubeDL

    started = time.monotonic()

    def guard(status: dict[str, object]) -> None:
        # ``max_filesize`` only skips files whose size is known up front (HLS
        # streams do not tell it), and a thread cannot be cancelled: stop here.
        done = status.get("downloaded_bytes")
        if isinstance(done, int | float) and done > max_bytes:
            raise XMediaDownloadError("source_too_large")
        if time.monotonic() - started > timeout_seconds:
            raise XMediaDownloadError("social_video_unavailable")

    options = {
        "progress_hooks": [guard],
        "socket_timeout": 30,
        "format": "bv*[height<=720]+ba/b[height<=720]/b",
        "merge_output_format": "mp4",
        "outtmpl": str(dst.with_suffix("")) + ".%(ext)s",
        "max_filesize": max_bytes,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }
    with YoutubeDL(options) as downloader:
        downloader.download([url])
    produced = dst.with_suffix(".mp4")
    if produced != dst and produced.exists():
        produced.replace(dst)
    if dst.exists() and dst.stat().st_size > max_bytes:
        raise XMediaDownloadError("source_too_large")


async def download_social_video(
    url: str,
    dst: Path,
    *,
    cobalt_url: str,
    max_bytes: int,
    timeout_seconds: float = 2400,
) -> None:
    """
    Save the video (picture and sound) of a public X or Instagram post to ``dst``.

    Cobalt first, then yt-dlp, as ``download_x_audio`` does for the sound.
    Raises ``XMediaDownloadError`` (``source_too_large`` when over ``max_bytes``).
    """
    if not is_social_video_url(url):
        raise XMediaDownloadError("unsupported_url")
    if cobalt_url:
        try:
            await _cobalt_video_to_file(url, cobalt_url, dst, max_bytes)
        except XMediaDownloadError as exc:
            if str(exc) == "source_too_large":
                raise
            logger.warning("Cobalt could not give the social video: %s", exc)
        except httpx.HTTPError as exc:
            logger.warning("Cobalt could not give the social video: %s", exc)
        else:
            return
    try:
        await run_sync(_yt_dlp_video_to_file, url, dst, max_bytes, timeout_seconds)
    except XMediaDownloadError:
        raise
    except (DownloadError, OSError, RuntimeError) as exc:
        raise XMediaDownloadError("social_video_unavailable") from exc
    if not dst.exists() or dst.stat().st_size == 0:
        raise XMediaDownloadError("social_video_unavailable")
