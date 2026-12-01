"""
Cut a video into its key moments: one short video made of the moments' clips.

Source: owner's request 2026-12-01 (highlight video; first for the owner and
the people he lists). The moments come from the key-moments result (times made
by code from the transcript), so the cut is deterministic: each moment starts
where the moment starts and runs a fixed time, never past the next moment or
the end of the video. Only a video the user sent themselves (Media file of a
transcribe task) is cut; YouTube links are not.
"""

from __future__ import annotations

import asyncio
import logging
import re
import tempfile
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from server.config import Settings
from utils.integrations.media import upload_file
from utils.redis_client import get_redis

from .audio_export import (
    AudioExportError,
    _fetch_media_bytes,
    _run,
    is_media_url,
    probe_duration_s,
)
from .services import MediaNotReadableError, wait_until_readable

logger = logging.getLogger(__name__)

CLIP_SECONDS = 18.0
LEAD_SECONDS = 0.5  # start a little before the moment so its first word is whole
MIN_CLIP_SECONDS = 2.0
MAX_MOMENTS = 8
MAX_HEIGHT = 720
RATE_WINDOW_SECONDS = 3600
_FFMPEG_SLOTS = asyncio.Semaphore(1)  # the cut is CPU-heavy: one at a time


@dataclass(frozen=True, slots=True)
class HighlightClip:
    """A cut video stored in Media."""

    url: str
    size_bytes: int
    duration_s: float
    clips: int
    filename: str

    def as_dict(self) -> dict[str, object]:
        """Return the JSON shape sent to clients."""
        return {
            "url": self.url,
            "size_bytes": self.size_bytes,
            "duration_s": self.duration_s,
            "clips": self.clips,
            "filename": self.filename,
        }


def is_allowed(user_id: str | None) -> bool:
    """True when ``HIGHLIGHT_CLIP_USERS`` is ``*`` or lists this user id."""
    allowed = {u.strip() for u in (Settings.highlight_clip_users or "").split(",")}
    allowed.discard("")
    return "*" in allowed or bool(user_id and str(user_id) in allowed)


def plan_clips(times: list[float], duration: float) -> list[tuple[float, float]]:
    """
    Return the (start, end) of each clip, in order, from the moments' start times.

    A clip runs ``CLIP_SECONDS`` from its moment, but not into the next moment
    or past the end of the video. Times outside the video are dropped; a clip
    shorter than ``MIN_CLIP_SECONDS`` is dropped.
    """
    starts = sorted({round(t, 2) for t in times if 0 <= t < duration})[:MAX_MOMENTS]
    clips: list[tuple[float, float]] = []
    for index, moment in enumerate(starts):
        following = starts[index + 1] if index + 1 < len(starts) else duration
        start = max(0.0, moment - LEAD_SECONDS)
        # The next clip starts LEAD_SECONDS before its moment: stop there, so the
        # joint between two clips replays nothing.
        stop = following - LEAD_SECONDS if index + 1 < len(starts) else duration
        end = min(moment + CLIP_SECONDS, stop, duration)
        if end - start >= MIN_CLIP_SECONDS:
            clips.append((round(start, 2), round(end, 2)))
    return clips


def filter_graph(clips: list[tuple[float, float]]) -> str:
    """Return the ffmpeg filter that cuts every clip and joins them in order."""
    parts: list[str] = []
    for i, (start, end) in enumerate(clips):
        parts.append(
            f"[0:v]trim=start={start}:end={end},setpts=PTS-STARTPTS,"
            f"scale=-2:'min({MAX_HEIGHT},trunc(ih/2)*2)',format=yuv420p[v{i}]"
        )
        parts.append(
            f"[0:a]atrim=start={start}:end={end},asetpts=PTS-STARTPTS[a{i}]"
        )
    joined = "".join(f"[v{i}][a{i}]" for i in range(len(clips)))
    parts.append(f"{joined}concat=n={len(clips)}:v=1:a=1[v][a]")
    return ";".join(parts)


async def _has_video(path: Path) -> bool:
    out = await _run(
        "ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
        "stream=codec_type", "-of", "csv=p=0", str(path),
    )  # fmt: skip
    return b"video" in out


def _cut(source: bytes, times: list[float]):
    """Return a coroutine that cuts; the caller holds the single ffmpeg slot."""

    async def run() -> tuple[bytes, float, int]:
        with tempfile.TemporaryDirectory(prefix="highlight-clip-") as directory:
            src = Path(directory) / "source"
            dst = Path(directory) / "highlights.mp4"
            src.write_bytes(source)
            if not await _has_video(src):
                raise AudioExportError("not_video")
            duration = await probe_duration_s(src)
            if duration > Settings.highlight_clip_max_source_seconds:
                raise AudioExportError("source_too_long")
            clips = plan_clips(times, duration)
            if not clips:
                raise AudioExportError("no_moments")
            await _run(
                "ffmpeg", "-y", "-v", "error", "-i", str(src),
                "-filter_complex", filter_graph(clips), "-map", "[v]", "-map", "[a]",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "27",
                "-maxrate", "2M", "-bufsize", "4M", "-threads", "2",
                "-c:a", "aac", "-b:a", "64k", "-movflags", "+faststart", str(dst),
            )  # fmt: skip
            data = dst.read_bytes()
            length = sum(end - start for start, end in clips)
        if len(data) > Settings.audio_export_max_bytes:
            raise AudioExportError("too_large")
        return data, length, len(clips)

    return run()


async def cut(source: bytes, times: list[float]) -> tuple[bytes, float, int]:
    """Cut ``source`` at the moments; return (mp4 bytes, duration, clip count)."""
    async with _FFMPEG_SLOTS:
        return await _cut(source, times)


async def _check_rate(user_id: str) -> None:
    """Allow ``Settings.highlight_clip_per_hour`` cuts per user per hour."""
    redis = get_redis()
    if redis is None:
        return
    try:
        key = f"highlight_clip:rate:{user_id}"
        count = await redis.incr(key)
        if count == 1:
            await redis.expire(key, RATE_WINDOW_SECONDS)
    except Exception:
        logger.exception("highlight_clip.rate_limit_unavailable")
        return
    if count > Settings.highlight_clip_per_hour:
        raise AudioExportError("rate_limited")


async def export_highlight_clip(task: object, times: list[float]) -> HighlightClip:
    """Cut the video of a transcribe ``task`` at ``times`` and store the result."""
    if not is_allowed(str(task.user_id)):
        raise AudioExportError("not_allowed")
    url = str(getattr(task, "file_url", "") or "")
    if not is_media_url(url):
        raise AudioExportError("unsupported_source")
    await _check_rate(str(task.user_id))
    logger.info(
        "highlight_clip.start task=%s moments=%s user=%s",
        task.uid, len(times), task.user_id,
    )  # fmt: skip
    # The source is held in memory only while this request owns the single slot,
    # so queued requests cost no memory.
    async with _FFMPEG_SLOTS:
        source = await _fetch_media_bytes(
            url, cap=Settings.highlight_clip_max_source_bytes
        )
        data, duration, clips = await _cut(source, times)
    name = re.sub(r"[^A-Za-z0-9_-]", "", str(task.uid))[:12] or "video"
    filename = f"highlights_{name}.mp4"
    stored = await upload_file(
        BytesIO(data),
        user_id=str(task.user_id),
        workspace_id=getattr(task, "workspace_id", None),
        filename=filename,
        content_type="video/mp4",
    )
    try:
        await wait_until_readable(stored)
    except MediaNotReadableError as exc:
        logger.warning("highlight_clip.media_unreadable task=%s %s", task.uid, exc)
        raise AudioExportError("media_unreadable") from exc
    logger.info(
        "highlight_clip.done task=%s clips=%s bytes=%s", task.uid, clips, len(data)
    )
    return HighlightClip(
        url=stored,
        size_bytes=len(data),
        duration_s=round(duration, 1),
        clips=clips,
        filename=filename,
    )
