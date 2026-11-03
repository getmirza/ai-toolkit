"""
Time estimates for transcription tasks, shown to the user when a task is accepted.

Source: 391 completed tasks from 2026-09 to 2026-10 (wall time from task creation
to completion, by audio length) and four X videos of 68-83 minutes run on
2026-10-16. Measured medians / p90: 60 s audio 8 / 11 s, 5 min 13 / 22 s,
20 min 81 / 131 s, 50 min 167 / 277 s. The 68-83 minute X videos took 11-13 min
because the audio is downloaded and stored first. The line below follows those
points, a little above the median so the promise is rarely broken.

Every finished task logs its estimate against the real time (see ``log_accuracy``),
so the constants can be re-fitted from production data.
"""

import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from server.config import Settings
from utils.redis_client import get_redis

from . import job_queue, queue_worker
from .x_url import is_social_video_url

logger = logging.getLogger(__name__)

TYPICAL_DURATION_S = 120.0  # median of the 30-120 s bucket; used when unknown
MAX_DURATION_S = 24 * 3600.0

BASE_SECONDS = 5.0
PER_AUDIO_SECOND = 0.065
SOCIAL_BASE_SECONDS = 30.0
SOCIAL_PER_AUDIO_SECOND = 0.09

LOW_FACTOR = 0.5
HIGH_FACTOR = 1.7
UNKNOWN_LOW_FACTOR = 0.4
UNKNOWN_HIGH_FACTOR = 10.0


@dataclass(frozen=True)
class Estimate:
    """Expected seconds until the result, with a likely range."""

    seconds: int
    low: int
    high: int
    basis: str


def estimate(
    *, duration_s: float = 0.0, social: bool = False, queue_wait_s: float = 0.0
) -> Estimate:
    """Estimate seconds from now until the transcript is ready."""
    known = duration_s > 0
    audio = min(duration_s, MAX_DURATION_S) if known else TYPICAL_DURATION_S
    work = BASE_SECONDS + PER_AUDIO_SECOND * audio
    basis = "duration" if known else "typical_duration"
    if social:
        work += SOCIAL_BASE_SECONDS + SOCIAL_PER_AUDIO_SECOND * audio
        basis += "+social"
    wait = round(max(queue_wait_s, 0.0))
    low_factor = LOW_FACTOR if known else UNKNOWN_LOW_FACTOR
    high_factor = HIGH_FACTOR if known else UNKNOWN_HIGH_FACTOR
    return Estimate(
        seconds=round(work) + wait,
        low=round(work * low_factor) + wait,
        high=round(work * high_factor) + wait,
        basis=basis,
    )


async def _queue_wait_seconds() -> float:
    """Return the expected wait before submission, from queue depth and run times."""
    if not Settings.transcribe_queue_enabled:
        return 0.0
    redis = get_redis()
    if redis is None:
        return 0.0
    position = await job_queue.depth(redis) + 1
    wait = queue_worker.get_worker().estimate_wait_seconds(position)
    return wait or 0.0


async def estimate_now(
    duration_s: float = 0.0, source_url: str | None = None
) -> Estimate:
    """Estimate for a request with the current queue; never raises."""
    try:
        wait = await _queue_wait_seconds()
    except Exception:
        logger.exception("transcribe.eta_queue_wait_failed")
        wait = 0.0
    return estimate(
        duration_s=duration_s,
        social=isinstance(source_url, str) and is_social_video_url(source_url),
        queue_wait_s=wait,
    )


async def attach(task: object, *, now: datetime | None = None) -> None:
    """Set the estimate fields on a new task; never fails task creation."""
    if getattr(task, "lane", "fast") == "batch":
        # No time promise: a batch task starts when capacity is free.
        task.estimated_seconds = None
        task.estimated_range_seconds = None
        task.estimated_completion_at = None
        task.estimate_basis = "batch_lane"
        return
    duration = getattr(task, "audio_duration", 0)
    if (
        not isinstance(duration, int | float)
        or isinstance(duration, bool)
        or duration <= 0
    ):
        task.estimated_seconds = None
        task.estimated_range_seconds = None
        task.estimated_completion_at = None
        task.estimate_basis = "unknown_duration"
        return
    value = await estimate_now(
        float(duration), getattr(task, "file_url", None)
    )
    now = now or datetime.now(UTC)
    task.estimated_seconds = value.seconds
    task.estimated_range_seconds = [value.low, value.high]
    task.estimated_completion_at = now + timedelta(seconds=value.seconds)
    task.estimate_basis = value.basis


def log_accuracy(task: object, *, now: datetime | None = None) -> None:
    """Log the estimate next to the real time, for re-fitting the constants."""
    estimated = getattr(task, "estimated_seconds", None)
    created = getattr(task, "created_at", None)
    if not isinstance(estimated, int | float) or not isinstance(created, datetime):
        return
    now = now or datetime.now(UTC)
    actual = (now - created.replace(tzinfo=created.tzinfo or UTC)).total_seconds()
    logger.info(
        "transcribe.eta_accuracy task=%s basis=%s estimated_s=%s actual_s=%.0f",
        getattr(task, "uid", None),
        getattr(task, "estimate_basis", None),
        estimated,
        actual,
    )
