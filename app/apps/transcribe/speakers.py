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

    status: Literal["done", "skipped", "failed"]
    engine: str  # e.g. "soniox:stt-async-v5"; for debugging only
    num_speakers: int
    reason: str | None = None  # why it was skipped, e.g. "short_audio"


@dataclass(frozen=True)
class SpeakerInfo:
    """Everything save_result stores about speakers."""

    segments: list[Segment]
    speakers: list[SpeakerSummary]
    diarization: Diarization


@dataclass(frozen=True)
class _Word:
    text: str  # Soniox pieces carry their own leading space
    start_ms: int
    end_ms: int
    speaker: str | None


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


def segments_from_tokens(tokens: Sequence[Any], offset_ms: int = 0) -> list[Segment]:
    """
    Group word tokens into segments.

    Soniox speaker labels are renumbered 1, 2, ... in order of first
    appearance. A word without a label keeps the current speaker.
    ``offset_ms`` shifts a chunk's words to their place in the whole file.
    """
    numbers: dict[str, int] = {}  # Soniox label -> our speaker number
    builder = _SegmentBuilder(offset_ms)
    for word in _words(tokens):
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
) -> SpeakerInfo | None:
    """
    Decide what to store for a finished transcription.

    Speakers are kept only when the audio is at least two minutes long and no
    ``skip_reason`` is given; otherwise every segment becomes speaker 1 and
    the reason is recorded. Returns None when there are no segments at all.
    """
    if not segments:
        return None
    if skip_reason is None and audio_seconds < SHORT_AUDIO_SECONDS:
        skip_reason = "short_audio"
    if skip_reason is not None:
        segments = as_one_speaker(segments)

    speakers = summarize(segments)
    return SpeakerInfo(
        segments=list(segments),
        speakers=speakers,
        diarization=Diarization(
            status="skipped" if skip_reason else "done",
            engine=engine,
            num_speakers=len(speakers),
            reason=skip_reason,
        ),
    )
