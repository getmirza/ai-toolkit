"""
Our own speaker diarization: who spoke when, from the stt-diarizer sidecar.

Soniox labels speakers too, but merges similar voices when three or more
people talk (docs/DIARIZATION_RESEARCH_2026-10.md). So for every audio of two
minutes or more we ask our sidecar for speaker turns and give each word the
speaker of the turn it falls in (speakers.apply_turns).

Text first, speakers after. The sidecar starts together with the
transcription (``start``). When the text is ready it is saved and sent at once:
with our speakers if the sidecar already finished (``finished_turns``),
otherwise with a first guess marked "pending". ``follow_up`` then waits for
the sidecar in the background and stores the speakers without a new webhook
(the user already has the text). If the early run is lost (a restart),
``turns_for`` runs the sidecar again. On failure or timeout the first guess is
stored as final. Speakers never delay, block or fail a transcription.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import httpx

from server.config import Settings

from .models import TranscribeTask
from .speakers import SHORT_AUDIO_SECONDS, SpeakerInfo, Turn

logger = logging.getLogger(__name__)

ENGINE = "mirza-diarizer:nemotron-3"
# Why speakers are only a first guess when our diarizer gave nothing.
UNAVAILABLE = "diarizer_unavailable"

# Early runs started by ``start``, by task uid. Process-local on purpose: if it
# is lost, ``turns_for`` simply runs the diarizer again.
_running: dict[str, asyncio.Task[list[Turn] | None]] = {}

# Files sent to the sidecar and not answered yet, by task uid: their audio
# seconds. The sidecar works on one file at a time, so a new file also waits
# for all of these. On 2026-11-01 three long files came together and the
# third lost its speakers: it finished 2 s after a limit that ignored the line.
_in_line: dict[str, float] = {}

# The time limit each run got, by task uid, so ``turns_for`` waits as long.
_limits: dict[str, float] = {}


def enabled() -> bool:
    """Return True when the sidecar is configured."""
    return bool(Settings.diarizer_base_url)


def wanted(audio_seconds: float) -> bool:
    """Short clips are all speaker 1 anyway; unknown length counts as long."""
    return enabled() and (audio_seconds <= 0 or audio_seconds >= SHORT_AUDIO_SECONDS)


def wait_seconds(audio_seconds: float) -> float:
    """How long the background speaker job for this audio may take."""
    return (
        Settings.diarizer_wait_base_seconds
        + Settings.diarizer_wait_per_audio_second * max(audio_seconds, 0.0)
    )


def _audio_seconds(task: TranscribeTask) -> float:
    """Return the audio length, counting an unknown length as an hour."""
    return task.audio_duration or 3600


def _limit_for(task: TranscribeTask) -> float:
    """
    Return the task's own limit plus the time the files in line may take.

    Capped below ``ABANDONED_AFTER_SECONDS``, so a run always ends before its
    "pending" row could be settled as abandoned.
    """
    ahead = sum(s for uid, s in _in_line.items() if uid != task.uid)
    limit = (
        wait_seconds(_audio_seconds(task))
        + Settings.diarizer_wait_per_audio_second * ahead
    )
    return min(limit, ABANDONED_AFTER_SECONDS - 600)


async def diarize(audio: bytes, *, limit_seconds: float) -> list[Turn] | None:
    """Ask the sidecar for speaker turns; None on any error."""
    base_url = (Settings.diarizer_base_url or "").rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=limit_seconds) as client:
            response = await client.post(
                f"{base_url}/diarize", files={"file": ("audio", audio)}
            )
            response.raise_for_status()
            body = response.json()
        return [
            Turn(
                start_ms=round(float(turn["start"]) * 1000),
                end_ms=round(float(turn["end"]) * 1000),
                speaker=int(turn["speaker"]),
            )
            for turn in body.get("turns") or []
        ]
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 400:
            # The sidecar cannot read this file (empty or undecodable): a fact
            # about the audio, not a fault. The task goes on without speakers.
            logger.warning("diarizer.rejected_audio detail=%s", exc.response.text[:200])
        else:
            logger.exception("diarizer.failed")
        return None
    except Exception:
        logger.exception("diarizer.failed")
        return None


async def _diarize_task(
    task: TranscribeTask, limit_seconds: float, audio: bytes | None = None
) -> list[Turn] | None:
    if audio is None:
        try:
            audio = (await task.file_content()).getvalue()
        except Exception:
            logger.exception("diarizer.audio_unavailable task=%s", task.uid)
            return None
    return await diarize(audio, limit_seconds=limit_seconds)


def _launch(
    task: TranscribeTask, audio: bytes | None
) -> asyncio.Task[list[Turn] | None]:
    """Send ``task`` to the sidecar in the background, behind the files in line."""
    limit = _limit_for(task)
    _in_line[task.uid] = _audio_seconds(task)
    _limits[task.uid] = limit
    job = asyncio.create_task(_diarize_task(task, limit, audio))
    job.add_done_callback(lambda _: _in_line.pop(task.uid, None))
    return job


def start(task: TranscribeTask, audio: bytes | None = None) -> None:
    """
    Begin diarizing ``task`` in the background, if it is wanted.

    Pass ``audio`` when it is already in memory, to skip a second download.

    Called on the main transcription path, so it never raises: if starting
    fails, ``turns_for`` will simply run the diarizer later.
    """
    if not enabled():
        return
    try:
        _start(task, audio)
    except Exception:
        logger.exception("diarizer.start_failed task=%s", task.uid)


def _start(task: TranscribeTask, audio: bytes | None) -> None:
    if not wanted(task.audio_duration) or task.uid in _running:
        return
    job = _launch(task, audio)
    _running[task.uid] = job
    # Forget the run an hour after it ends if no result ever came to collect it
    # (the transcription failed): the dict must not grow forever.
    job.add_done_callback(
        lambda _: asyncio.get_running_loop().call_later(
            _FORGET_AFTER_SECONDS, _forget, task.uid, job
        )
    )


_FORGET_AFTER_SECONDS = 3600


def _forget(uid: str, job: asyncio.Task[list[Turn] | None]) -> None:
    if _running.get(uid) is job:
        del _running[uid]
        _limits.pop(uid, None)


async def turns_for(task: TranscribeTask) -> list[Turn] | None:
    """
    Speaker turns for a finished transcription, or None.

    Waits for the early run when there is one; otherwise runs now. Either way
    it waits as long as the run's limit: the audio's own ``wait_seconds`` plus
    the time the files ahead of it in the sidecar's line may take.
    """
    if not wanted(task.audio_duration):
        _running.pop(task.uid, None)
        _limits.pop(task.uid, None)
        return None
    job = _running.pop(task.uid, None)
    if job is None:
        job = _launch(task, None)
    timeout = _limits.pop(task.uid, None) or _limit_for(task)
    try:
        return await asyncio.wait_for(asyncio.shield(job), timeout)
    except TimeoutError:
        logger.warning("diarizer.timeout task=%s after_s=%.0f", task.uid, timeout)
        job.cancel()
        return None


def finished_turns(task: TranscribeTask) -> list[Turn] | None:
    """Return the turns of an early run that has already ended, else None."""
    job = _running.get(task.uid)
    if job is None or not job.done() or job.cancelled():
        return None
    _running.pop(task.uid, None)
    _limits.pop(task.uid, None)
    return job.result()


# A speaker rebuild: given our turns (or None when the sidecar failed), the
# speaker fields to store for good.
Rebuild = Callable[[list[Turn] | None], SpeakerInfo | None]

# Running follow-ups, kept so they are not garbage-collected mid-way.
_follow_ups: set[asyncio.Task[None]] = set()


def follow_up(task: TranscribeTask, rebuild: Rebuild | None) -> None:
    """
    After the text was saved as "pending": store the real speakers later.

    Call it only after save_result, so the "pending" row exists. Never raises.
    """
    if rebuild is None:
        return
    try:
        job = asyncio.create_task(_follow_up(task, rebuild))
        _follow_ups.add(job)
        job.add_done_callback(_follow_ups.discard)
    except Exception:
        logger.exception("diarizer.follow_up_failed task=%s", task.uid)


async def _follow_up(task: TranscribeTask, rebuild: Rebuild) -> None:
    try:
        info = rebuild(await turns_for(task))
        if info is not None:
            await store(task.uid, info)
    except Exception:
        logger.exception("diarizer.follow_up_failed task=%s", task.uid)


async def store(uid: str, info: SpeakerInfo) -> None:
    """
    Write final speakers to a "pending" task and to its cache waiters.

    A direct database write: no webhook, because the user already has the
    text. Waiters (content_cache) copied the pending speakers and get the
    final ones too. Rows that are no longer "pending" are left alone.
    """
    await TranscribeTask.get_pymongo_collection().update_many(
        {
            "$or": [{"uid": uid}, {"cache_source_uid": uid}],
            "diarization.status": "pending",
        },
        {
            "$set": {
                "segments": [segment.model_dump() for segment in info.segments],
                "speakers": [speaker.model_dump() for speaker in info.speakers],
                "diarization": info.diarization.model_dump(),
            }
        },
    )


# Longer than any follow-up can run: the wait limit for a 5-hour file (Soniox's
# maximum) is 900 s + 0.2 s/s = 75 minutes. A row still "pending" after this
# lost its follow-up, because the app restarted in between.
ABANDONED_AFTER_SECONDS = 2 * 3600


async def settle_abandoned(now: datetime | None = None) -> int:
    """
    Finish "pending" speakers whose follow-up was lost; return how many.

    The first guess becomes final, as if the diarizer had failed: Soniox's
    labels stay "done" with a note; Shenava's everyone-is-speaker-1 is "failed".
    """
    before = (now or datetime.now(UTC)) - timedelta(seconds=ABANDONED_AFTER_SECONDS)
    abandoned = {"diarization.status": "pending", "updated_at": {"$lt": before}}
    collection = TranscribeTask.get_pymongo_collection()
    soniox = await collection.update_many(
        {**abandoned, "diarization.engine": {"$regex": "^soniox:"}},
        {"$set": {"diarization.status": "done", "diarization.reason": UNAVAILABLE}},
    )
    others = await collection.update_many(
        abandoned,
        {"$set": {"diarization.status": "failed", "diarization.reason": UNAVAILABLE}},
    )
    return soniox.modified_count + others.modified_count
