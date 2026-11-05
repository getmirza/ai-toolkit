"""
Who said what, and when: speaker segments from Soniox word tokens.

Soniox already sends, for every word, its start/end time and a speaker label
("1", "2", ...). This module turns those words into sentence-sized segments,
each with exactly one speaker, plus a short per-speaker summary. It is used
for the ``segments``, ``speakers`` and ``diarization`` fields of a finished
transcription (see docs/DIARIZATION_RESEARCH_2026-10.md, section 6).
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel

# Product rule: below two minutes (voice notes, dictation) we only give
# sentence times; everybody is "speaker 1". Short clips rarely have a second
# speaker, and a wrong label there is worse than none.
SHORT_AUDIO_SECONDS = 120

# A segment ends at a speaker change, at the end of a sentence, after a pause
# longer than _PAUSE_MS, or before it grows longer than _MAX_SEGMENT_MS.
_SENTENCE_END = re.compile(r"[.!?؟؛…]$")
_PAUSE_MS = 1000
_MAX_SEGMENT_MS = 20_000
# How many earlier turns may still overlap a word (people talking over each
# other); more than this many at once does not happen in practice.
_OVERLAP_LOOKBACK = 8

_PERSIAN_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")


class Segment(BaseModel):
    """One sentence-sized piece of the transcript, spoken by one speaker."""

    start: float  # seconds from the start of the file, two decimals
    end: float
    speaker: int  # 1, 2, ... in order of first appearance
    text: str


class SpeakerSummary(BaseModel):
    """How much one speaker talked."""

    id: int
    label: str  # always "گویندهٔ n"; real names come later, from the LLM
    seconds: float


class Diarization(BaseModel):
    """How the speaker labels were made, so clients know how far to trust them."""

    # "pending": the text is out and our diarizer is still working; the labels
    # are a first guess (Soniox's, or everyone speaker 1) until it ends.
    status: Literal["done", "pending", "skipped", "failed"]
    engine: str  # e.g. "soniox:stt-async-v5"; for debugging only
    num_speakers: int
    # Why it was skipped or failed ("short_audio", "chunked",
    # "diarizer_unavailable"), or why a second-best source was used.
    reason: str | None = None


@dataclass(frozen=True)
class SpeakerInfo:
    """Everything save_result stores about speakers."""

    segments: list[Segment]
    speakers: list[SpeakerSummary]
    diarization: Diarization


@dataclass(frozen=True)
class Turn:
    """One stretch of time spoken by one speaker, from our diarizer."""

    start_ms: int
    end_ms: int
    speaker: int


@dataclass(frozen=True)
class _Word:
    text: str  # Soniox pieces carry their own leading space
    start_ms: int
    end_ms: int
    speaker: str | None


def words_from_sidecar(words: Sequence[dict[str, Any]]) -> list[_Word]:
    """Read Shenava's ``words`` ([{"word", "start", "end"}] in seconds)."""
    out = []
    for word in words:
        text = str(word.get("word") or "").strip()
        if not text:
            continue
        start = round(float(word.get("start") or 0) * 1000)
        end = max(round(float(word.get("end") or 0) * 1000), start)
        out.append(_Word(" " + text, start, end, None))
    return out


def apply_turns(words: Sequence[_Word], turns: Sequence[Turn]) -> list[_Word]:
    """
    Give every word the speaker of the turn it overlaps most.

    A word in a gap between turns takes the nearest turn. A piece that does
    not start with a space continues the word before it and keeps its
    speaker, so a word is never split between two speakers.
    """
    ordered = sorted(turns, key=lambda turn: turn.start_ms)
    starts = [turn.start_ms for turn in ordered]
    out: list[_Word] = []
    for word in words:
        if out and not word.text[:1].isspace():
            speaker = out[-1].speaker
        else:
            speaker = _speaker_at(ordered, starts, word.start_ms, word.end_ms)
        out.append(_Word(word.text, word.start_ms, word.end_ms, speaker))
    return out


def _speaker_at(
    turns: Sequence[Turn], starts: Sequence[int], start_ms: int, end_ms: int
) -> str | None:
    """Speaker of the turn overlapping [start_ms, end_ms] most, else the nearest."""
    if not turns:
        return None
    index = bisect_right(starts, end_ms)
    # Turns that start before the word ends; a few may still overlap it.
    nearby = turns[max(0, index - _OVERLAP_LOOKBACK) : index + 1]
    best_overlap, best_gap = 0, None
    speaker = None
    for turn in nearby:
        overlap = min(end_ms, turn.end_ms) - max(start_ms, turn.start_ms)
        gap = max(turn.start_ms - end_ms, start_ms - turn.end_ms, 0)
        if overlap > best_overlap or (
            best_overlap == 0 and (best_gap is None or gap < best_gap)
        ):
            speaker = str(turn.speaker)
            best_overlap = max(overlap, 0)
            best_gap = gap
    return speaker


def _words(tokens: Sequence[Any]) -> Iterator[_Word]:
    """Real spoken words only: skip ``<end>``-style markers and translations."""
    for token in tokens:
        text = str(getattr(token, "text", "") or "")
        bare = text.strip()
        if not bare or (bare.startswith("<") and bare.endswith(">")):
            continue
        if getattr(token, "translation_status", None) == "translation":
            continue
        start = int(getattr(token, "start_ms", 0) or 0)
        end = max(int(getattr(token, "end_ms", 0) or 0), start)
        speaker = getattr(token, "speaker", None)
        yield _Word(text, start, end, str(speaker) if speaker else None)


def _is_punctuation(text: str) -> bool:
    """Return True when the piece has no letters or digits at all."""
    return not any(char.isalnum() for char in text)


class _SegmentBuilder:
    """Collects words, one at a time, into finished segments."""

    def __init__(self, offset_ms: int) -> None:
        self.offset_ms = offset_ms
        self.segments: list[Segment] = []
        self.parts: list[str] = []  # text pieces of the segment being built
        self.speaker = 1
        self.start = self.end = 0

    def add_word(self, word: _Word, speaker: int) -> None:
        """Add a word; close the current segment first if the word starts one."""
        if self.parts and self._starts_new_segment(word, speaker):
            self.flush()
        if not self.parts:
            self.start = self.end = word.start_ms
            self.speaker = speaker
        self.parts.append(word.text)
        self.end = max(self.end, word.end_ms)
        self._flush_at_sentence_end()

    def add_punctuation(self, text: str) -> None:
        """
        Attach punctuation to the text before it; it never starts a segment.

        Real Soniox output sometimes has a lone "." after a pause.
        """
        if self.parts:
            self.parts.append(text)
            self._flush_at_sentence_end()
        elif self.segments:
            last = self.segments[-1]
            self.segments[-1] = last.model_copy(
                update={"text": last.text + text.strip()}
            )

    def flush(self) -> None:
        """Close the segment being built, if it has any text."""
        text = " ".join("".join(self.parts).split())
        if text:
            self.segments.append(
                Segment(
                    start=round((self.start + self.offset_ms) / 1000, 2),
                    end=round((max(self.end, self.start) + self.offset_ms) / 1000, 2),
                    speaker=self.speaker,
                    text=text,
                )
            )
        self.parts.clear()

    def _starts_new_segment(self, word: _Word, speaker: int) -> bool:
        new_speaker = speaker != self.speaker
        long_pause = word.start_ms - self.end > _PAUSE_MS
        # Only split a long segment between words, never inside one.
        too_long = (
            word.end_ms - self.start > _MAX_SEGMENT_MS and word.text[:1].isspace()
        )
        return new_speaker or long_pause or too_long

    def _flush_at_sentence_end(self) -> None:
        if _SENTENCE_END.search("".join(self.parts).strip()):
            self.flush()


def segments_from_tokens(
    tokens: Sequence[Any],
    offset_ms: int = 0,
    turns: Sequence[Turn] | None = None,
) -> list[Segment]:
    """
    Group Soniox word tokens into segments.

    With ``turns`` (from our diarizer) each word takes the speaker of its
    turn; without, Soniox's own speaker labels are used. ``offset_ms`` shifts
    a chunk's words to their place in the whole file.
    """
    words = list(_words(tokens))
    if turns:
        words = apply_turns(words, turns)
    return segments_from_words(words, offset_ms)


def segments_from_words(words: Sequence[_Word], offset_ms: int = 0) -> list[Segment]:
    """
    Group timed words into segments.

    Speaker labels are renumbered 1, 2, ... in order of first appearance. A
    word without a label keeps the current speaker.
    """
    numbers: dict[str, int] = {}  # engine's label -> our speaker number
    builder = _SegmentBuilder(offset_ms)
    for word in words:
        if _is_punctuation(word.text):
            builder.add_punctuation(word.text)
            continue
        speaker = builder.speaker
        if word.speaker is not None:
            speaker = numbers.setdefault(word.speaker, len(numbers) + 1)
        builder.add_word(word, speaker)
    builder.flush()
    return builder.segments


def summarize(segments: Sequence[Segment]) -> list[SpeakerSummary]:
    """Speaking time per speaker, in speaker order."""
    seconds: dict[int, float] = {}
    for segment in segments:
        talked = max(segment.end - segment.start, 0.0)
        seconds[segment.speaker] = seconds.get(segment.speaker, 0.0) + talked
    return [
        SpeakerSummary(
            id=number,
            label="گویندهٔ " + str(number).translate(_PERSIAN_DIGITS),
            seconds=round(total, 1),
        )
        for number, total in sorted(seconds.items())
    ]


def as_one_speaker(segments: Sequence[Segment]) -> list[Segment]:
    """Return the same segments, all labelled speaker 1."""
    return [segment.model_copy(update={"speaker": 1}) for segment in segments]


def build(
    segments: Sequence[Segment],
    *,
    audio_seconds: float,
    engine: str,
    skip_reason: str | None = None,
    failed_reason: str | None = None,
    note: str | None = None,
    pending: bool = False,
) -> SpeakerInfo | None:
    """
    Decide what to store for a finished transcription.

    | case                                   | status  | speakers   | reason        |
    |----------------------------------------|---------|------------|---------------|
    | audio under two minutes                | skipped | all 1      | short_audio   |
    | ``skip_reason`` given (e.g. chunked)   | skipped | all 1      | skip_reason   |
    | ``failed_reason``: no speaker source   | failed  | all 1      | failed_reason |
    | ``pending``: our diarizer still runs   | pending | as labelled| ``note``      |
    | otherwise                              | done    | as labelled| ``note``      |

    ``note`` says why a second-best source was used (e.g. Soniox's speakers
    because our diarizer was unavailable). Returns None without segments.
    """
    if not segments:
        return None
    if skip_reason is None and audio_seconds < SHORT_AUDIO_SECONDS:
        skip_reason = "short_audio"
    status: Literal["done", "pending", "skipped", "failed"] = "done"
    reason = note
    if skip_reason is not None:
        status, reason = "skipped", skip_reason
    elif failed_reason is not None:
        status, reason = "failed", failed_reason
    elif pending:
        status = "pending"
    if status in ("skipped", "failed"):
        segments = as_one_speaker(segments)

    speakers = summarize(segments)
    return SpeakerInfo(
        segments=list(segments),
        speakers=speakers,
        diarization=Diarization(
            status=status,
            engine=engine,
            num_speakers=len(speakers),
            reason=reason,
        ),
    )
