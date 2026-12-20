"""
Export the audio of a video task as a small mp3 that fits a messenger upload.

Source: product request 2026-10-17. Users who send a video or a video link (YouTube,
X, Instagram) can ask for its audio. Telegram bots upload at most 50 MB, so the audio
is re-encoded as mono mp3 with a bitrate chosen from the duration to stay under
``Settings.audio_export_max_bytes`` (default 40 MB). Speech stays clear down to
24 kbps. The export is free, cached on the task, and limited per user per hour.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import tempfile
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import httpx

from server.config import Settings
from utils.integrations.media import is_media_file_url, upload_file
from utils.redis_client import get_redis

from .services import MediaNotReadableError, wait_until_readable
from .x_media import XMediaDownloadError, download_youtube_audio

logger = logging.getLogger(__name__)

MIN_BITRATE_KBPS = 24
MAX_BITRATE_KBPS = 96
SIZE_MARGIN = 0.92  # container overhead and rate-control drift
FFMPEG_TIMEOUT_SECONDS = 900
RATE_WINDOW_SECONDS = 3600
CACHE_KEY = "audio_export"
_FFMPEG_SLOTS = asyncio.Semaphore(2)


class AudioExportError(RuntimeError):
    """Raised with a stable ``code`` the client can map to a user message."""

    def __init__(self, code: str) -> None:
        """Keep the code as the message too, for logs."""
        super().__init__(code)
        self.code = code


@dataclass(frozen=True, slots=True)
class AudioExport:
    """An exported mp3 stored in Media."""

    url: str
    size_bytes: int
    duration_s: float
    bitrate_kbps: int
    filename: str

    def as_dict(self) -> dict[str, object]:
        """Return the JSON shape stored on the task and sent to clients."""
        return {
            "url": self.url,
            "size_bytes": self.size_bytes,
            "duration_s": self.duration_s,
            "bitrate_kbps": self.bitrate_kbps,
            "filename": self.filename,
        }


def choose_bitrate_kbps(duration_s: float, max_bytes: int) -> int:
    """Return the highest bitrate that keeps ``duration_s`` of audio under the cap."""
    if duration_s <= 0:
        raise AudioExportError("unknown_duration")
    budget = int(max_bytes * 8 * SIZE_MARGIN / duration_s / 1000)
    if budget < MIN_BITRATE_KBPS:
        raise AudioExportError("too_long")
    return min(budget, MAX_BITRATE_KBPS)


def is_media_url(url: str) -> bool:
    """Return whether ``url`` points at our own Media service."""
    return is_media_file_url(url)


async def _run(*command: str, timeout: float = FFMPEG_TIMEOUT_SECONDS) -> bytes:
    process = await asyncio.create_subprocess_exec(
        *command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(
            process.communicate(), timeout
        )
    except TimeoutError:
        process.kill()
        raise AudioExportError("transcode_timeout") from None
    except BaseException:
        # Cancelled (a deploy, a shutdown): do not leave ffmpeg running.
        process.kill()
        await process.wait()
        raise
    if process.returncode != 0:
        logger.warning("ffmpeg failed: %s", stderr.decode(errors="replace")[-300:])
        raise AudioExportError("transcode_failed")
    return stdout


async def probe_duration_s(path: Path) -> float:
    """Return the media duration in seconds."""
    out = await _run(
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "json", str(path),
    )  # fmt: skip
    try:
        return float(json.loads(out)["format"]["duration"])
    except (KeyError, ValueError, TypeError):
        raise AudioExportError("unknown_duration") from None


async def compress(source: bytes) -> tuple[bytes, float, int]:
    """Re-encode ``source`` (audio or video) to a capped mono mp3."""
    with tempfile.TemporaryDirectory(prefix="audio-export-") as directory:
        src = Path(directory) / "source"
        dst = Path(directory) / "audio.mp3"
        src.write_bytes(source)
        async with _FFMPEG_SLOTS:
            duration = await probe_duration_s(src)
            kbps = choose_bitrate_kbps(duration, Settings.audio_export_max_bytes)
            await _run(
                "ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "1",
                "-ar", "22050", "-c:a", "libmp3lame", "-b:a", f"{kbps}k", str(dst),
            )  # fmt: skip
        data = dst.read_bytes()
    if len(data) > Settings.audio_export_max_bytes:
        raise AudioExportError("too_large")
    return data, duration, kbps


async def _check_rate(user_id: str) -> None:
    """Allow ``Settings.audio_export_per_hour`` exports per user per hour."""
    redis = get_redis()
    if redis is None:
        return
    try:
        key = f"audio_export:rate:{user_id}"
        count = await redis.incr(key)
        if count == 1:
            await redis.expire(key, RATE_WINDOW_SECONDS)
    except Exception:
        logger.exception("audio_export.rate_limit_unavailable")
        return
    if count > Settings.audio_export_per_hour:
        raise AudioExportError("rate_limited")


async def _source_bytes(task_type: str, task: object) -> bytes:
    if task_type == "youtube":
        try:
            audio = await download_youtube_audio(
                str(task.video_id), cobalt_url=Settings.cobalt_api_url
            )
        except XMediaDownloadError as exc:
            raise AudioExportError("source_unavailable") from exc
        return audio.content
    url = str(getattr(task, "file_url", "") or "")
    if not is_media_url(url):
        raise AudioExportError("unsupported_source")
    return await _fetch_media_bytes(url)


async def _fetch_media_bytes(url: str, cap: int | None = None) -> bytes:
    """
    Read one of our own Media files, however large, within the source cap.

    The shared downloader refuses private addresses, which includes the internal
    ``http://media:8000`` (live check 2026-10-17: ``unsafe_url``). ``is_media_url``
    already limited ``url`` to our Media hosts, and redirects are not followed, so
    nothing outside Media can be reached from here.
    """
    cap = cap or Settings.audio_export_max_source_bytes
    timeout = httpx.Timeout(connect=10, read=300, write=30, pool=10)
    try:
        async with (
            httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client,
            client.stream("GET", url) as response,
        ):
            response.raise_for_status()
            if int(response.headers.get("content-length") or 0) > cap:
                raise AudioExportError("source_too_large")
            chunks: list[bytes] = []
            total = 0
            async for chunk in response.aiter_bytes():
                total += len(chunk)
                if total > cap:
                    raise AudioExportError("source_too_large")
                chunks.append(chunk)
    except httpx.HTTPError as exc:
        raise AudioExportError("source_unavailable") from exc
    return b"".join(chunks)


async def export_task_audio(task_type: str, task: object) -> AudioExport:
    """Return the cached export of ``task``, creating it on the first request."""
    meta = getattr(task, "meta_data", None)
    cached = meta.get(CACHE_KEY) if isinstance(meta, dict) else None
    if isinstance(cached, dict) and cached.get("url"):
        return AudioExport(**cached)

    await _check_rate(str(task.user_id))
    data, duration, kbps = await compress(await _source_bytes(task_type, task))
    name = re.sub(r"[^A-Za-z0-9_-]", "", str(task.uid))[:12] or "audio"
    filename = f"audio_{name}.mp3"
    url = await upload_file(
        BytesIO(data),
        user_id=str(task.user_id),
        workspace_id=getattr(task, "workspace_id", None),
        filename=filename,
        content_type="audio/mpeg",
    )
    # Source: live check 2026-10-17. Media answered 404 for the first seconds after
    # an upload, so the bot's immediate download failed. Return only a readable URL.
    try:
        await wait_until_readable(url)
    except MediaNotReadableError as exc:
        # The route answers 503 (recorded by Sentry with this cause).
        logger.warning("audio_export.media_unreadable task=%s %s", task.uid, exc)
        raise AudioExportError("media_unreadable") from exc
    export = AudioExport(
        url=url,
        size_bytes=len(data),
        duration_s=round(duration, 1),
        bitrate_kbps=kbps,
        filename=filename,
    )
    task.meta_data = {**(meta or {}), CACHE_KEY: export.as_dict()}
    await task.save()
    return export
