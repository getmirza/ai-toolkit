"""YouTube transcription services using youtube-transcript.io API."""

import logging
from typing import Any

import httpx
from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.transcribe.subtitles import cues_from_youtube_tracks, to_stored
from server.config import Settings
from utils.billing import finance
from utils.billing.saas import UsageSchema

from .models import YoutubeTranscriptTask
from .tracks import LANGUAGE_MISMATCH, select_track, track_language
from .video_id import parse_youtube_video_id

logger = logging.getLogger(__name__)


def _video_title(item: dict) -> str | None:
    """Read a title from known youtube-transcript.io response shapes."""
    candidates = [
        item.get("title"),
        item.get("video_title"),
        item.get("videoTitle"),
    ]
    for container_key in ("metadata", "video"):
        container = item.get(container_key)
        if isinstance(container, dict):
            candidates.extend([
                container.get("title"),
                container.get("video_title"),
                container.get("videoTitle"),
            ])
    return next(
        (str(value).strip() for value in candidates if str(value or "").strip()),
        None,
    )


def _video_description(item: dict) -> str | None:
    """Read the public description from the microformat block."""
    micro = item.get("microformat")
    if not isinstance(micro, dict):
        return None
    renderer = micro.get("playerMicroformatRenderer")
    if not isinstance(renderer, dict):
        return None
    description = renderer.get("description")
    if isinstance(description, dict):
        description = description.get("simpleText")
    return str(description or "").strip() or None


def _numeric_seconds(value: object) -> float:
    """Parse a duration-like value; reject bools and non-numbers."""
    if isinstance(value, bool):
        return 0.0
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return 0.0
    return 0.0


def _duration_from_microformat(item: dict[str, Any]) -> float:
    """Prefer YouTube lengthSeconds from microformat when present."""
    micro = item.get("microformat")
    if not isinstance(micro, dict):
        return 0.0
    renderer = micro.get("playerMicroformatRenderer")
    if not isinstance(renderer, dict):
        return 0.0
    return _numeric_seconds(renderer.get("lengthSeconds"))


def _duration_from_transcript_cues(tracks: list[Any]) -> float:
    """Fallback: last cue end time (start + dur/duration) across tracks."""
    max_end = 0.0
    for track in tracks:
        if not isinstance(track, dict):
            continue
        cues = track.get("transcript")
        if not isinstance(cues, list):
            continue
        for cue in cues:
            if not isinstance(cue, dict):
                continue
            start = _numeric_seconds(cue.get("start"))
            dur = _numeric_seconds(cue.get("dur"))
            if dur <= 0:
                dur = _numeric_seconds(cue.get("duration"))
            end = start + dur
            if end > max_end:
                max_end = end
    return max_end


def video_duration_seconds(
    item: dict[str, Any], tracks: list[Any] | None = None
) -> float:
    """Best-known video length in seconds from provider payload."""
    seconds = _duration_from_microformat(item)
    if seconds > 0:
        return seconds
    return _duration_from_transcript_cues(tracks if tracks is not None else [])


async def _youtube_oembed_title(video_id: str) -> str | None:
    """Fetch the public YouTube title when the transcript provider omits it."""
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            response = await client.get(
                "https://www.youtube.com/oembed",
                params={
                    "url": f"https://www.youtube.com/watch?v={video_id}",
                    "format": "json",
                },
            )
            response.raise_for_status()
            title = str(response.json().get("title") or "").strip()
            return title or None
    except (httpx.HTTPError, ValueError, TypeError):
        logger.warning("Could not resolve YouTube title for video %s", video_id)
        return None


async def _reject_tracks(
    task: YoutubeTranscriptTask, error: str | None, tracks: list[Any]
) -> None:
    """Fail the task with a code the bot can turn into a clear message."""
    logger.warning(
        "YouTube transcript rejected video=%s reason=%s languages=%s",
        task.video_id,
        error,
        [track_language(t) for t in tracks if isinstance(t, dict)],
    )
    result = (
        LANGUAGE_MISMATCH
        if error == LANGUAGE_MISMATCH
        else f"No transcript found for video ID: {task.video_id}"
    )
    await task.update_and_emit(task_status=TaskStatusEnum.error, result=result)


async def _fetch_transcripts(video_id: str, api_key: str) -> tuple[Any, str | None]:
    """Call the provider; return (payload, None) or (None, failure text)."""
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                "https://www.youtube-transcript.io/api/transcripts",
                headers={
                    "Authorization": f"Basic {api_key}",
                    "Content-Type": "application/json",
                },
                json={"ids": [video_id]},
            )
            response.raise_for_status()
            return response.json(), None
    except httpx.HTTPStatusError as e:
        return None, (
            f"YouTube Transcript API error: {e.response.status_code} {e.response.text}"
        )
    except httpx.RequestError as e:
        return None, f"Request failed: {e}"


async def _meter_usage(
    task: YoutubeTranscriptTask, amount: float
) -> UsageSchema | None:
    """Charge the task; a billing failure is logged and never blocks delivery."""
    try:
        return await finance.meter_cost(
            task.user_id,
            amount,
            meta_data={
                "service": "youtube",
                "provider": "youtube-transcript.io",
                "video_id": task.video_id,
                "task_uid": task.uid,
            },
            workspace_id=task.workspace_id,
        )
    except Exception:
        logger.exception("Failed to meter youtube usage for task %s", task.uid)
        return None


async def process_youtube(task: YoutubeTranscriptTask) -> YoutubeTranscriptTask:
    """Fetch transcript from youtube-transcript.io and save the result."""
    api_key = Settings.youtube_transcript_api_key
    if not api_key:
        await task.update_and_emit(
            task_status=TaskStatusEnum.error,
            result="YouTube Transcript API key is not configured",
        )
        return task

    amount = finance.estimate_youtube_cost()
    quota = await finance.check_quota(
        task.user_id, amount, raise_exception=False, workspace_id=task.workspace_id
    )
    if quota < amount:
        await task.update_and_emit(
            task_status=TaskStatusEnum.error,
            result="insufficient_quota",
        )
        return task

    task.video_id = parse_youtube_video_id(task.video_id)

    data, failure = await _fetch_transcripts(task.video_id, api_key)
    if failure is not None:
        await task.update_and_emit(task_status=TaskStatusEnum.error, result=failure)
        return task

    if not isinstance(data, list) or not data:
        await task.update_and_emit(
            task_status=TaskStatusEnum.error,
            result=f"No transcript found for video ID: {task.video_id}",
        )
        return task

    video_data = data[0]
    tracks = video_data.get("tracks", [])
    if not tracks:
        await task.update_and_emit(
            task_status=TaskStatusEnum.error,
            result=f"No transcript found for video ID: {task.video_id}",
        )
        return task

    title = _video_title(video_data) or await _youtube_oembed_title(task.video_id)
    choice = select_track(
        tracks, title=title, description=_video_description(video_data)
    )
    if choice.track is None:
        await _reject_tracks(task, choice.error, tracks)
        return task
    chosen = [choice.track]
    text_parts = [item.get("text", "") for item in choice.track.get("transcript", [])]

    usage = await _meter_usage(task, amount)

    provider_meta: dict[str, Any] = {
        "provider": "youtube-transcript.io",
        "video_id": task.video_id,
    }
    if title:
        provider_meta["title"] = title
    if choice.language:
        provider_meta["transcript_language"] = choice.language
    duration = video_duration_seconds(video_data, chosen)
    if duration > 0:
        # Same key mirza-bot auto-structure reads for voice/YouTube جزوه.
        provider_meta["usage"] = {"audio_duration_seconds": duration}

    await task.update_and_emit(
        task_status=TaskStatusEnum.completed,
        result=" ".join(text_parts),
        subtitle_cues=to_stored(cues_from_youtube_tracks(chosen)) or None,
        provider_meta=provider_meta,
        usage_amount=float(usage.amount) if usage else amount,
        usage_id=usage.uid if usage else None,
    )
    return task
