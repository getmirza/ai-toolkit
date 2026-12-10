"""
Run a meeting's file task from its live text (rules: ``compose.py``).

``run`` is called by ``services.process_transcribe`` for a task that asks for
compose and whose user has it on. It returns the finished task, or None: then
the caller transcribes the whole file as before. None is the answer to every
doubt and every error, so a compose task can never end worse than a normal
one.

The user pays what the whole recording costs, once per attempt, as before
(owner, 2026-11-16); the transcription of the gaps is not charged.

One log line per task says what happened (``transcribe.compose``), and the
same facts go to ``meta_data.compose_report``. Transcript text is never
logged.
"""

from __future__ import annotations

import asyncio
import logging
import tempfile
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fastapi_mongo_base.tasks import TaskStatusEnum

from server.config import Settings
from utils import conditions, task_metrics
from utils.billing import finance
from utils.billing.attempts import attempt_meta, clean_attempt_id

from . import (
    audio_export,
    batch_price,
    compose,
    diarizer,
    live_speakers,
    live_timeline,
    services,
    soniox_files,
    speakers,
)
from .models import TranscribeTask

logger = logging.getLogger(__name__)

PHASE = "compose"
REPORT_KEY = "compose_report"
# Engine name of the speaker first guess (live words, no speakers yet).
ENGINE = "compose"
# A compose that takes longer than this is given up for the full file. The
# reconciler's limit for a compose cut off by a restart is above it.
LIMIT_SECONDS = 20 * 60
LINK_POLL_SECONDS = 2.0
# The gap recording: 16 kHz mono 16-bit, the cuts joined with silence.
_RATE = 16000
_BYTES_PER_MS = _RATE * 2 // 1000
_SILENCE = bytes(1000 * _BYTES_PER_MS)


class _FullPassError(Exception):
    """A doubt: transcribe the whole file instead."""


async def run(task: TranscribeTask) -> TranscribeTask | None:
    """Finish ``task`` from its live links; None: transcribe the whole file."""
    report: dict[str, Any] = {"mode": "full", "reason": None}
    try:
        async with asyncio.timeout(LIMIT_SECONDS):
            await _compose(task, report)
    except _FullPassError as doubt:
        report["reason"] = str(doubt)
    except TimeoutError:
        report["reason"] = "timeout"
    except Exception:
        logger.exception("transcribe.compose_failed task=%s", task.uid)
        report["reason"] = "error"
    composed = task.task_status == TaskStatusEnum.completed
    if not composed:
        report["mode"] = "full"
        # Saved by the full pass with its first write.
        task.meta_data = {**(task.meta_data or {}), REPORT_KEY: report}
    _log(task, report)
    return task if composed else None


def _log(task: TranscribeTask, report: dict[str, Any]) -> None:
    logger.info(
        "transcribe.compose task=%s user=%s attempt=%s outcome=%s reason=%s "
        "coverage_pct=%s gap_seconds=%s gaps=%s links=%s links_named=%s "
        "audio_seconds=%s",
        task.uid,
        task.user_id,
        (task.meta_data or {}).get("attempt_id"),
        "composed" if report["mode"] == "composed" else "full_pass",
        report["reason"] or "-",
        report.get("coverage_pct", "-"),
        report.get("gap_seconds", "-"),
        report.get("gaps", "-"),
        report.get("links", "-"),
        report.get("links_named", "-"),
        report.get("audio_seconds", "-"),
    )


def _number(value: object) -> float | None:
    if isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    return None


def _request(task: TranscribeTask) -> tuple[str, float, dict[str, int]]:
    """Return (attempt id, file length the app reports, link id -> start ms)."""
    meta = task.meta_data or {}
    asked = meta.get("compose")
    attempt_id = clean_attempt_id(meta.get("attempt_id"))
    if not isinstance(asked, dict) or attempt_id is None:
        raise _FullPassError("bad_request")
    duration_ms, links = _number(asked.get("duration_ms")), asked.get("links")
    if duration_ms is None or not isinstance(links, list):
        raise _FullPassError("bad_request")
    journal: dict[str, int] = {}
    for link in links:
        named = link if isinstance(link, dict) else {}
        link_id = live_timeline.clean_link_id(named.get("id"))
        start_ms = _number(named.get("start_ms"))
        if link_id is None or start_ms is None or start_ms < 0:
            raise _FullPassError("bad_request")
        if link_id in journal:
            raise _FullPassError("duplicate_link")
        journal[link_id] = round(start_ms)
    if not journal:
        raise _FullPassError("no_journal")
    return attempt_id, duration_ms, journal


async def _stored_links(
    task: TranscribeTask, attempt_id: str, journal: dict[str, int]
) -> list[compose.Link]:
    """
    Return the stored links the app named; wait a while for the missing ones.

    A dropped link is stored only when its provider has finished, which may be
    after the app sent the file. The set is read once and then fixed: a link
    stored later does not change the result.
    """
    deadline = asyncio.get_running_loop().time() + Settings.compose_link_wait_seconds
    while True:
        found = await live_timeline.find(task.user_id, attempt_id)
        if journal.keys() <= {row.get("link_id") for row in found}:
            break
        if asyncio.get_running_loop().time() >= deadline:
            break
        await asyncio.sleep(LINK_POLL_SECONDS)
    # A link Soniox never served has no word times: its audio is a gap.
    rows = [
        row
        for row in found
        if row.get("link_id") in journal and row.get("to_ms") is not None
    ]
    if len({row["link_id"] for row in rows}) < len(rows):
        raise _FullPassError("duplicate_link")
    return [
        compose.Link(
            link_id=row["link_id"],
            start_ms=journal[row["link_id"]],
            from_ms=float(row["from_ms"]),
            to_ms=float(row["to_ms"]),
            clean=row.get("clean") is True,
            pieces=[
                (str(w["t"]), float(w["s"]), float(w["e"]))
                for w in row.get("words") or []
                if w.get("p") == "soniox"
            ],
        )
        for row in rows
    ]


async def _gap_words(
    task: TranscribeTask, source: Path, cuts: list[compose.Cut]
) -> list[compose.Word]:
    """Transcribe the cuts of the file as one Soniox job; words in file time."""
    reel = bytearray()
    placed: list[tuple[compose.Cut, float]] = []
    for cut in cuts:
        # Decoded, not copied: a stream copy cuts at page edges (0.5 s in Ogg).
        pcm = await audio_export._run(
            "ffmpeg", "-v", "error",
            "-ss", f"{cut.start_ms / 1000:.3f}",
            "-t", f"{(cut.end_ms - cut.start_ms) / 1000:.3f}",
            "-i", str(source),
            "-vn", "-ac", "1", "-ar", str(_RATE), "-f", "s16le", "pipe:1",
        )  # fmt: skip
        if reel:
            reel += _SILENCE
        placed.append((cut, len(reel) / _BYTES_PER_MS))
        reel += pcm
    path = source.with_name("gaps.wav")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(_RATE)
        wav.writeframes(bytes(reel))
    soniox = services.get_soniox_client()
    job = await soniox.transcribe_file_async(
        str(path), services._build_transcription_config(task, chunk_id=None)
    )
    try:
        await services._wait_for_job_completion(job.id)
        result = await soniox.get_transcription_result_async(job.id)
    finally:
        await soniox_files.delete_job_file(job)
    pieces = [
        (str(token.text or ""), float(token.start_ms or 0), float(token.end_ms or 0))
        for token in result.tokens or []
        if getattr(token, "translation_status", None) != "translation"
    ]
    return compose.gap_words(pieces, placed)


def _speaker_info(
    task: TranscribeTask, words: list[compose.Word]
) -> tuple[speakers.SpeakerInfo | None, diarizer.Rebuild | None]:
    """
    Speakers to save now, and how to finish them later.

    The words carry no speakers; they come from our diarizer on the whole
    file (started before the gaps), as for every live text.
    """
    audio_seconds = task.audio_duration

    def rebuild(turns: list[speakers.Turn] | None) -> speakers.SpeakerInfo | None:
        try:
            return live_speakers._info(
                words, turns, audio_seconds=audio_seconds, engine=ENGINE
            )
        except Exception:
            # Speakers never fail a transcription.
            logger.exception("transcribe.compose_speakers_failed task=%s", task.uid)
            return None

    if not diarizer.wanted(audio_seconds):
        return rebuild(None), None
    turns = diarizer.finished_turns(task)
    if turns:
        return rebuild(turns), None
    try:
        pending = live_speakers._info(
            words, None, audio_seconds=audio_seconds, engine=ENGINE, pending=True
        )
    except Exception:
        logger.exception("transcribe.compose_speakers_failed task=%s", task.uid)
        return None, rebuild
    return pending, rebuild


async def _charge(task: TranscribeTask, duration_ms: int) -> tuple[float, str | None]:
    """Charge the whole recording, as its full transcription is charged."""
    cost = batch_price.transcription_cost(
        task,
        finance.estimate_transcribe_cost(
            minutes=duration_ms / 60 / 1000, provider=task.provider
        ),
    )
    usage = None
    try:
        usage = await finance.meter_cost(
            task.user_id,
            cost,
            meta_data={
                "service": "transcribe",
                "provider": task.provider,
                "model": task.model,
                "audio_duration_ms": duration_ms,
                "transcription_cost": cost,
                "task_uid": task.uid,
                **batch_price.meter_meta(task),
                **attempt_meta(task),
            },
            workspace_id=task.workspace_id,
        )
    except Exception as exc:
        # As for a full transcription: the text exists, so it is delivered.
        finance.log_metering_failure(task.uid, exc, kind="compose")
    return (float(usage.amount) if usage else cost), (usage.uid if usage else None)


async def _compose(task: TranscribeTask, report: dict[str, Any]) -> None:
    attempt_id, reported_ms, journal = _request(task)
    report["links_named"] = len(journal)
    task.processing_phase = PHASE
    task_metrics.mark_started(task, provider=task.provider)
    await task.update_and_emit(processing_phase=task.processing_phase)
    links = await _stored_links(task, attempt_id, journal)
    report["links"] = len(links)
    audio = (await task.file_content()).getvalue()
    with tempfile.TemporaryDirectory(prefix="mirza-compose-") as directory:
        source = Path(directory) / "source"
        await asyncio.to_thread(source.write_bytes, audio)
        duration_ms = round(await audio_export.probe_duration_s(source) * 1000)
        planned = compose.plan(links, duration_ms, reported_ms=reported_ms)
        report.update({
            "audio_seconds": round(duration_ms / 1000, 1),
            "coverage_pct": planned.coverage_pct,
            "gap_seconds": round(planned.uncovered_ms / 1000, 1),
            "gaps": planned.gaps,
        })
        if planned.reason:
            raise _FullPassError(planned.reason)
        task.audio_duration_seconds = duration_ms / 1000
        # Our diarizer works on the whole file while the gaps are transcribed.
        diarizer.start(task, audio)
        from_file = await _gap_words(task, source, planned.cuts) if planned.cuts else []
    words = compose.merge(planned, from_file)
    text = compose.text_of(words)
    if not text:
        raise _FullPassError("empty_text")
    report["mode"] = "composed"
    task.meta_data = {**(task.meta_data or {}), REPORT_KEY: report}
    speaker_info, finish_speakers = _speaker_info(task, words)
    amount, usage_id = await _charge(task, duration_ms)
    await conditions.get_conditions().release_condition(task.uid)
    saved = await services.save_result(
        task,
        text,
        amount,
        usage_id,
        cues=services._safe_cues(SimpleNamespace(tokens=words)),
        speaker_info=speaker_info,
    )
    diarizer.follow_up(saved, finish_speakers)
