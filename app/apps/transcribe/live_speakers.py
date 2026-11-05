"""
Speakers for live (realtime) transcriptions.

A live session sends text while people speak. Soniox's live service gives the
time of every word but no speakers we trust. So, like a file transcription:
when the session ends and its audio is saved, the task gets sentence times at
once (everyone speaker 1, marked "pending"), and our diarizer runs on the
saved audio in the background (``diarizer.follow_up``) to fill in speakers.

Only sessions served by Soniox from start to end get this: the word times of
another provider do not line up with the saved audio in the same way.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

from . import diarizer, speakers
from .models import TranscribeTask

logger = logging.getLogger(__name__)

# Running background jobs, kept so they are not garbage-collected mid-way.
_jobs: set[asyncio.Task[None]] = set()

# Engine name of the first guess (times from Soniox live, no speakers).
ENGINE = "soniox-rt"


def timed_words(tokens: Sequence[dict[str, Any]], offset_ms: float) -> list[Any]:
    """Return the final Soniox live words, timed from the session start."""
    words = []
    for token in tokens:
        start, end = token.get("start_ms"), token.get("end_ms")
        if not isinstance(start, int | float) or not isinstance(end, int | float):
            continue
        words.append(
            SimpleNamespace(
                text=str(token.get("text") or ""),
                start_ms=round(offset_ms + start),
                end_ms=round(offset_ms + end),
                speaker=None,
            )
        )
    return words


def _info(
    words: Sequence[Any],
    turns: Sequence[speakers.Turn] | None,
    *,
    audio_seconds: float,
    engine: str,
    pending: bool = False,
) -> speakers.SpeakerInfo | None:
    segments = speakers.segments_from_tokens(words, turns=turns)
    if turns:
        return speakers.build(
            segments, audio_seconds=audio_seconds, engine=diarizer.ENGINE
        )
    return speakers.build(
        segments,
        audio_seconds=audio_seconds,
        engine=engine,
        pending=pending,
        failed_reason=None if pending else diarizer.UNAVAILABLE,
    )


async def add(task: TranscribeTask, words: Sequence[Any], *, model: str | None) -> None:
    """
    Store sentence times on a finished live task and start our diarizer.

    Called after the task is saved. Never raises: speakers must not fail a
    live session.
    """
    try:
        audio_seconds = task.audio_duration
        engine = f"{ENGINE}:{model or ''}"

        def rebuild(turns: list[speakers.Turn] | None) -> speakers.SpeakerInfo | None:
            return _info(words, turns, audio_seconds=audio_seconds, engine=engine)

        later = rebuild if diarizer.wanted(audio_seconds) else None
        first = _info(
            words,
            None,
            audio_seconds=audio_seconds,
            engine=engine,
            pending=later is not None,
        )
        if first is None:
            return
        task.segments, task.speakers = first.segments, first.speakers
        task.diarization = first.diarization
        await task.save()  # no webhook: the user already has the live text
        diarizer.follow_up(task, later)
    except Exception:
        logger.exception("live_speakers.failed task=%s", getattr(task, "uid", None))


def start(task: TranscribeTask, words: Sequence[Any], *, model: str | None) -> None:
    """Run ``add`` in the background, so the live session ends without waiting."""
    try:
        job = asyncio.create_task(add(task, list(words), model=model))
        _jobs.add(job)
        job.add_done_callback(_jobs.discard)
    except Exception:
        logger.exception("live_speakers.start_failed task=%s", task.uid)
