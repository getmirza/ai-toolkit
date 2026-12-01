"""
Cut a video into its key moments: one short video made of the moments' clips.

Source: owner's request 2026-12-01 (highlight video; first for the owner and
the people he lists). The moments come from the key-moments result: the model
picks, for each moment, the line where it starts and the line where it ends,
and code turns those into times. Nothing here decides how long a moment is;
the numbers below only protect the server and the messenger's upload limit.
Only a video the user sent themselves (Media file of a transcribe task) is cut;
YouTube links are not. The cut is priced like other local work (see
``finance.estimate_highlight_clip_cost``).
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import re
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import httpx

from server.config import Settings
from utils.billing import finance
from utils.integrations.media import upload_file
from utils.redis_client import get_redis

from .audio_export import AudioExportError, _run, is_media_url, probe_duration_s
from .services import MediaNotReadableError, wait_until_readable

logger = logging.getLogger(__name__)

LEAD_SECONDS = 0.4  # a little before a moment so its first word is whole
TAIL_SECONDS = 0.4
JOIN_GAP_SECONDS = 0.3  # clips this close are one clip
MIN_CLIP_SECONDS = 2.0
# Used only for a moment that arrives without an end (a result made before
# moments had ends). Not a rule about how long a moment is.
FALLBACK_SPAN_SECONDS = 20.0
# Safety limits, not editorial ones:
MAX_MOMENTS = 60
MAX_CLIP_SECONDS = 180.0
MAX_JOINED_CLIP_SECONDS = 300.0  # touching moments joined into one clip
# The reel has to fit ``Settings.highlight_clip_max_bytes``. The video bit rate
# is chosen from the reel's length (see ``choose_encoding``); 250 kbit/s is the
# lowest that still looks like a lecture, which fixes the longest possible reel
# (``max_reel_seconds``). There is no other length rule: the model decides what
# is a key moment and how long it is.
MIN_VIDEO_KBPS = 250
MAX_VIDEO_KBPS = 1500
AUDIO_KBPS = 64
SIZE_MARGIN = 0.92
MAX_HEIGHT = 720
LOW_BITRATE_HEIGHT = 480  # below this bit rate 720 lines would be blocky
LOW_BITRATE_KBPS = 600
RATE_WINDOW_SECONDS = 3600
_FFMPEG_SLOTS = asyncio.Semaphore(1)  # the cut is CPU-heavy: one at a time

Moment = tuple[float, float | None]


@dataclass(frozen=True, slots=True)
class HighlightClip:
    """A cut video stored in Media."""

    url: str
    size_bytes: int
    duration_s: float
    clips: int
    filename: str
    usage_amount: float = 0.0
    # Where each requested moment starts in the reel (seconds), in request
    # order; None for a moment that was dropped.
    offsets: tuple[float | None, ...] = ()

    def as_dict(self) -> dict[str, object]:
        """Return the JSON shape sent to clients."""
        return {
            "url": self.url,
            "size_bytes": self.size_bytes,
            "duration_s": self.duration_s,
            "clips": self.clips,
            "filename": self.filename,
            "usage_amount": self.usage_amount,
            "offsets": list(self.offsets),
        }


def is_allowed(user_id: str | None) -> bool:
    """True when ``HIGHLIGHT_CLIP_USERS`` is ``*`` or lists this user id."""
    allowed = {u.strip() for u in (Settings.highlight_clip_users or "").split(",")}
    allowed.discard("")
    return "*" in allowed or bool(user_id and str(user_id) in allowed)


def plan_clips(moments: list[Moment], duration: float) -> list[tuple[float, float]]:
    """
    Return the (start, end) of each clip, in order, from the moments.

    A moment runs from its start to its end, with a little room on both sides.
    Moments outside the video are dropped, clips that touch are joined, a clip
    too short to watch is dropped, and the reel stops before it passes
    ``max_reel_seconds()``.
    """
    raw: list[tuple[float, float]] = []
    for start, end in moments[:MAX_MOMENTS]:
        if not 0 <= start < duration:
            continue
        stop = end if end is not None and end > start else start + FALLBACK_SPAN_SECONDS
        stop = min(stop + TAIL_SECONDS, start + MAX_CLIP_SECONDS, duration)
        raw.append((max(0.0, start - LEAD_SECONDS), stop))
    raw.sort()
    joined: list[tuple[float, float]] = []
    for start, end in raw:
        if joined and start <= joined[-1][1] + JOIN_GAP_SECONDS:
            joined[-1] = (joined[-1][0], max(joined[-1][1], end))
        else:
            joined.append((start, end))
    clips = [
        (round(s, 2), round(min(e, s + MAX_JOINED_CLIP_SECONDS), 2))
        for s, e in joined
        if e - s >= MIN_CLIP_SECONDS
    ]
    # Over the limit: drop the longest clips first, so the reel still covers the
    # whole video instead of stopping where the limit falls.
    while len(clips) > 1 and sum(e - s for s, e in clips) > max_reel_seconds():
        clips.remove(max(clips, key=lambda c: c[1] - c[0]))
    return clips


def max_reel_seconds() -> float:
    """Return the longest reel that fits the size limit at the lowest bit rate."""
    bits = Settings.highlight_clip_max_bytes * 8 * SIZE_MARGIN
    return bits / ((MIN_VIDEO_KBPS + AUDIO_KBPS) * 1000)


def reel_offsets(
    moments: list[Moment], clips: list[tuple[float, float]]
) -> tuple[float | None, ...]:
    """Return where each moment starts in the finished reel, None if it was dropped."""
    starts: list[float] = []
    total = 0.0
    for start, end in clips:
        starts.append(total)
        total += end - start
    found: list[float | None] = []
    for moment_start, _ in moments:
        for (start, end), at in zip(clips, starts, strict=True):
            if start <= moment_start <= end:
                found.append(round(at + moment_start - start, 1))
                break
        else:
            found.append(None)
    return tuple(found)


def choose_encoding(reel_seconds: float) -> tuple[int, int]:
    """Return (max height, video kbit/s) so a reel of this length fits the limit."""
    bits = Settings.highlight_clip_max_bytes * 8 * SIZE_MARGIN
    budget = int(bits / max(reel_seconds, 1) / 1000)
    kbps = max(MIN_VIDEO_KBPS, min(MAX_VIDEO_KBPS, budget - AUDIO_KBPS))
    return (LOW_BITRATE_HEIGHT if kbps < LOW_BITRATE_KBPS else MAX_HEIGHT), kbps


def _video_filter(height: int) -> str:
    """Even sizes, at most ``height`` high, plain pixels every player takes."""
    return f"scale=-2:'min({height},trunc(ih/2)*2)',format=yuv420p"


async def _has_video(path: Path) -> bool:
    out = await _run(
        "ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
        "stream=codec_type", "-of", "csv=p=0", str(path),
    )  # fmt: skip
    return b"video" in out


async def _cut_file(src: Path, clips: list[tuple[float, float]], dst: Path) -> None:
    """
    Cut each clip from ``src`` by seeking (a long source is not decoded in full),
    encode them alike, and join them without re-encoding.
    """
    parts: list[Path] = []
    height, kbps = choose_encoding(sum(end - start for start, end in clips))
    for index, (start, end) in enumerate(clips):
        part = dst.parent / f"part{index}.mp4"
        await _run(
            "ffmpeg", "-y", "-v", "error", "-ss", str(start), "-t", str(end - start),
            "-i", str(src), "-vf", _video_filter(height), "-r", "30",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
            "-maxrate", f"{kbps}k", "-bufsize", f"{2 * kbps}k", "-threads", "2",
            "-c:a", "aac", "-b:a", "64k", "-ar", "44100", "-ac", "2", str(part),
        )  # fmt: skip
        parts.append(part)
    listing = dst.parent / "parts.txt"
    listing.write_text("".join(f"file '{p.name}'\n" for p in parts))
    await _run(
        "ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
        "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(dst),
    )  # fmt: skip
    for part in [*parts, listing]:
        part.unlink(missing_ok=True)


async def _fetch_to_file(url: str, path: Path) -> None:
    """
    Stream one of our own Media files to ``path``, within the source size cap.

    Same safety as ``audio_export._fetch_media_bytes``: ``is_media_url`` already
    limited ``url`` to our Media hosts and redirects are not followed.
    """
    cap = Settings.highlight_clip_max_source_bytes
    timeout = httpx.Timeout(connect=10, read=300, write=30, pool=10)
    try:
        async with (
            httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client,
            client.stream("GET", url, headers={"Range": "bytes=0-"}) as response,
        ):
            response.raise_for_status()
            if int(response.headers.get("content-length") or 0) > cap:
                raise AudioExportError("source_too_large")
            total = 0
            with path.open("wb") as handle:
                async for chunk in response.aiter_bytes():
                    total += len(chunk)
                    if total > cap:
                        raise AudioExportError("source_too_large")
                    handle.write(chunk)
    except httpx.HTTPError as exc:
        raise AudioExportError("source_unavailable") from exc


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


def _idempotency_key(task_uid: str, clips: list[tuple[float, float]]) -> str:
    """One cut of one video at one set of clips is charged once."""
    digest = hashlib.sha1(repr(clips).encode(), usedforsecurity=False).hexdigest()
    return f"highlight_clip:{task_uid}:{digest[:16]}"


async def export_highlight_clip(task: object, moments: list[Moment]) -> HighlightClip:
    """Cut the video of a transcribe ``task`` at ``moments``, bill it, store it."""
    if not is_allowed(str(task.user_id)):
        raise AudioExportError("not_allowed")
    url = str(getattr(task, "file_url", "") or "")
    if not is_media_url(url):
        raise AudioExportError("unsupported_source")
    workspace_id = getattr(task, "workspace_id", None)
    # No credit for even the cheapest cut: refuse before any download.
    floor = finance.estimate_highlight_clip_cost(0)
    if (
        await finance.check_quota(
            str(task.user_id), floor, raise_exception=False, workspace_id=workspace_id
        )
        < floor
    ):
        raise AudioExportError("insufficient_quota")
    await _check_rate(str(task.user_id))
    logger.info(
        "highlight_clip.start task=%s moments=%s user=%s",
        task.uid, len(moments), task.user_id,
    )  # fmt: skip
    # The source and the reel stay on disk, never in memory; the source is
    # removed as soon as the cut is made.
    with tempfile.TemporaryDirectory(prefix="highlight-clip-") as directory:
        dst = Path(directory) / "highlights.mp4"
        try:
            # One deadline for the whole export (cut, upload, charge), shorter
            # than the bot's wait, so a reel is never charged after the bot gave up.
            async with asyncio.timeout(Settings.highlight_clip_timeout_seconds):
                clips, amount = await _cut_under_slot(
                    task, url, moments, workspace_id, Path(directory), dst
                )
                if dst.stat().st_size > Settings.highlight_clip_max_bytes:
                    raise AudioExportError("too_large")
                stored = await _store_and_bill(task, dst, clips, amount, workspace_id)
        except TimeoutError:
            raise AudioExportError("transcode_timeout") from None
        except httpx.HTTPError as exc:
            logger.warning("highlight_clip.storage_failed %s", exc)
            raise AudioExportError("media_unreadable") from exc
    return replace(stored, offsets=reel_offsets(moments, clips))


async def _cut_under_slot(
    task: object,
    url: str,
    moments: list[Moment],
    workspace_id: str | None,
    directory: Path,
    dst: Path,
) -> tuple[list[tuple[float, float]], float]:
    """Fetch, price-check and cut while owning the single ffmpeg slot."""
    async with _FFMPEG_SLOTS:
        src = directory / "source"
        await _fetch_to_file(url, src)
        if not await _has_video(src):
            raise AudioExportError("not_video")
        duration = await probe_duration_s(src)
        if duration > Settings.highlight_clip_max_source_seconds:
            raise AudioExportError("source_too_long")
        clips = plan_clips(moments, duration)
        if not clips:
            raise AudioExportError("no_moments")
        amount = finance.estimate_highlight_clip_cost(duration / 60)
        quota = await finance.check_quota(
            str(task.user_id), amount, raise_exception=False,
            workspace_id=workspace_id,
        )  # fmt: skip
        if quota < amount:
            raise AudioExportError("insufficient_quota")
        await _cut_file(src, clips, dst)
        src.unlink(missing_ok=True)
        return clips, amount


async def _store_and_bill(
    task: object,
    reel_path: Path,
    clips: list[tuple[float, float]],
    amount: float,
    workspace_id: str | None,
) -> HighlightClip:
    """Store the reel, wait until it can be read, then charge for it."""
    size = reel_path.stat().st_size
    reel = sum(end - start for start, end in clips)
    name = re.sub(r"[^A-Za-z0-9_-]", "", str(task.uid))[:12] or "video"
    filename = f"highlights_{name}.mp4"
    with reel_path.open("rb") as reel_file:
        stored = await upload_file(
            reel_file,
            user_id=str(task.user_id),
            workspace_id=workspace_id,
            filename=filename,
            content_type="video/mp4",
        )
    try:
        await wait_until_readable(stored)
    except MediaNotReadableError as exc:
        logger.warning("highlight_clip.media_unreadable task=%s %s", task.uid, exc)
        raise AudioExportError("media_unreadable") from exc
    # Billed only for a cut that is stored and readable. When billing is off or
    # fails, nothing was charged and the user is told no cost.
    charged = 0.0
    try:
        usage = await finance.meter_cost(
            str(task.user_id),
            amount,
            meta_data={
                "service": "highlight_clip",
                "task_uid": task.uid,
                "clips": len(clips),
            },
            workspace_id=workspace_id,
            idempotency_key=_idempotency_key(str(task.uid), clips),
        )
        charged = float(usage.amount) if usage else 0.0
    except Exception:
        logger.exception("highlight_clip.metering_failed task=%s", task.uid)
    logger.info(
        "highlight_clip.done task=%s clips=%s reel_s=%s bytes=%s amount=%s",
        task.uid, len(clips), round(reel, 1), size, charged,
    )  # fmt: skip
    return HighlightClip(
        url=stored,
        size_bytes=size,
        duration_s=round(reel, 1),
        clips=len(clips),
        filename=filename,
        usage_amount=round(charged, 2),
    )


def moments_from_request(items: list[dict]) -> list[Moment]:
    """Turn the request's moments into (start, end) pairs; bad numbers are dropped."""
    moments: list[Moment] = []
    for item in items:
        start = item.get("start")
        end = item.get("end")
        if not isinstance(start, int | float) or not math.isfinite(start):
            continue
        valid_end = end if isinstance(end, int | float) and math.isfinite(end) else None
        moments.append((float(start), float(valid_end) if valid_end is not None else None))
    return moments
