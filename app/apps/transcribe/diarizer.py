"""
Our own speaker diarization: who spoke when, from the stt-diarizer sidecar.

Soniox labels speakers too, but merges similar voices when three or more
people talk (docs/DIARIZATION_RESEARCH_2026-10.md). So for every audio of two
minutes or more we ask our sidecar for speaker turns and give each word the
speaker of the turn it falls in (speakers.apply_turns).

For Soniox jobs the sidecar starts as soon as the job is sent (``start``), so
both run at the same time and the result usually waits for nothing. When the
Soniox result arrives, ``turns_for`` takes the early run, or runs it now if
this process has none (e.g. after a restart). Any failure or timeout returns
None, and the caller falls back to Soniox's own speakers: speakers never
block or fail a transcription.
"""

from __future__ import annotations

import asyncio
import logging

import httpx

from server.config import Settings

from .models import TranscribeTask
from .speakers import SHORT_AUDIO_SECONDS, Turn

logger = logging.getLogger(__name__)

ENGINE = "mirza-diarizer:nemotron-3"

# Early runs started by ``start``, by task uid. Process-local on purpose: if it
# is lost, ``turns_for`` simply runs the diarizer again.
_running: dict[str, asyncio.Task[list[Turn] | None]] = {}


def enabled() -> bool:
    """Return True when the sidecar is configured."""
    return bool(Settings.diarizer_base_url)


def wanted(audio_seconds: float) -> bool:
    """Short clips are all speaker 1 anyway; unknown length counts as long."""
    return enabled() and (audio_seconds <= 0 or audio_seconds >= SHORT_AUDIO_SECONDS)


def wait_seconds(audio_seconds: float) -> float:
    """How long a finished transcription may wait for its speakers."""
    return (
        Settings.diarizer_wait_base_seconds
        + Settings.diarizer_wait_per_audio_second * max(audio_seconds, 0.0)
    )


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
    except Exception:
        logger.exception("diarizer.failed")
        return None


async def _diarize_task(
    task: TranscribeTask, limit_seconds: float
) -> list[Turn] | None:
    try:
        audio = await task.file_content()
    except Exception:
        logger.exception("diarizer.audio_unavailable task=%s", task.uid)
        return None
    return await diarize(audio.getvalue(), limit_seconds=limit_seconds)


def start(task: TranscribeTask) -> None:
    """
    Begin diarizing ``task`` in the background, if it is wanted.

    Called on the main transcription path, so it never raises: if starting
    fails, ``turns_for`` will simply run the diarizer later.
    """
    if not enabled():
        return
    try:
        _start(task)
    except Exception:
        logger.exception("diarizer.start_failed task=%s", task.uid)


def _start(task: TranscribeTask) -> None:
    if not wanted(task.audio_duration) or task.uid in _running:
        return
    timeout = wait_seconds(task.audio_duration or 3600)
    job = asyncio.create_task(_diarize_task(task, timeout))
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


async def turns_for(task: TranscribeTask) -> list[Turn] | None:
    """
    Speaker turns for a finished Soniox transcription, or None.

    Waits for the early run when there is one; otherwise runs now. Either way
    it waits at most ``wait_seconds`` for the audio's length.
    """
    if not wanted(task.audio_duration):
        _running.pop(task.uid, None)
        return None
    timeout = wait_seconds(task.audio_duration)
    job = _running.pop(task.uid, None)
    try:
        if job is not None:
            return await asyncio.wait_for(asyncio.shield(job), timeout)
        return await asyncio.wait_for(_diarize_task(task, timeout), timeout)
    except TimeoutError:
        logger.warning("diarizer.timeout task=%s after_s=%.0f", task.uid, timeout)
        if job is not None:
            job.cancel()
        return None
