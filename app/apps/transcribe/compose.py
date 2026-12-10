"""
A meeting's live text becomes its final text (owner, 2026-11-15).

The Qalam app streams a meeting live and, after Stop, sends the whole file.
Before, the whole file was transcribed again. Now the file task may say what
the live links covered (``meta_data.compose``); the words the live links
already gave are kept, and only the stretches they missed (the gaps) are
transcribed from the file.

This module only calculates (no network, no files); ``compose_run`` does the
work. Rules (docs/LIVE_TEXT_AS_FINAL_PLAN_2026-11.md, simplified version):

- One link is one unbroken stretch of the file: it starts at the file time the
  app wrote down for it (``start_ms``) and covers the audio Soniox made final.
  Audio served by the backup provider has no word times and is not covered.
- A link that did not end cleanly loses its last second: a word cut by the
  disconnect comes from the file instead.
- Gaps shorter than 300 ms are ignored. Each gap is cut from the file with
  1.5 s more on both sides, so no word is cut at its edge; cuts that then
  touch are one cut.
- Words are placed by time, never by matching text. A live word is kept when
  its middle is in its link's stretch. A file word is dropped when its middle
  is inside the live words kept for a stretch (first word start to last word
  end), so a word at a seam is neither lost nor said twice.
- Any doubt means the full file is transcribed as before (``Plan.reason``):
  too much of the file uncovered, too many gaps, links that claim the same
  audio or audio past the end, a file length the app did not report.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from server.config import Settings

MIN_GAP_MS = 300
PAD_MS = 1500
END_TRIM_MS = 1000
# A word this close to where a link's audio starts or stops, next to a gap, may
# be half a word: the file decides it.
EDGE_MS = 300
# At a link's start a half word begins at once, so the window is tighter.
START_EDGE_MS = 100
# The app's file length and the links may differ from the real file by this
# much; more means the app's times do not describe this file.
MAX_DRIFT_MS = 2000
# The gaps-per-hour limit would refuse a short recording for one gap; this
# many gaps are accepted at any length.
FEW_GAPS = 5

# One timed piece of text as (text, start_ms, end_ms).
Piece = tuple[str, float, float]


@dataclass(frozen=True)
class Word:
    """One whole word in file time; ``text`` starts with a space, like Soniox's."""

    text: str
    start_ms: int
    end_ms: int

    @property
    def middle(self) -> float:
        """The time the word is placed by."""
        return (self.start_ms + self.end_ms) / 2


@dataclass(frozen=True)
class Link:
    """What one live link covered: ``from_ms``..``to_ms`` are link time."""

    link_id: str
    start_ms: int  # file time of the link's first audio (the app's journal)
    from_ms: float
    to_ms: float
    clean: bool
    pieces: Sequence[Piece]  # link time


@dataclass(frozen=True)
class Cut:
    """A stretch of the file to transcribe (a gap plus its padding)."""

    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class Plan:
    """What to keep, what to transcribe, and why not (``reason``)."""

    duration_ms: int
    words: list[Word]  # live words kept, in file time
    kept: list[tuple[int, int]]  # per stretch: first word start, last word end
    cuts: list[Cut]
    gaps: int
    uncovered_ms: int
    reason: str | None  # set: transcribe the full file instead

    @property
    def coverage_pct(self) -> float:
        """Share of the file the live text covers, in percent."""
        if self.duration_ms <= 0:
            return 0.0
        return round(100.0 * (1 - self.uncovered_ms / self.duration_ms), 1)


def requested(task: object) -> bool:
    """Tell whether the client asked for compose (``meta_data.compose``)."""
    meta = getattr(task, "meta_data", None)
    return isinstance(meta, dict) and isinstance(meta.get("compose"), dict)


def enabled_for(task: object) -> bool:
    """Tell whether this task is composed: asked for, and on for its user."""
    if not requested(task):
        return False
    return Settings.compose_mode == "on" or (
        str(getattr(task, "user_id", "")) in Settings.compose_user_ids
    )


def whole_words(pieces: Iterable[Piece], shift_ms: float = 0) -> list[Word]:
    """
    Join sub-word pieces into whole words and move them by ``shift_ms``.

    A piece that does not start with a space continues the word before it
    (also punctuation). Markers such as ``<end>`` are skipped.
    """
    words: list[Word] = []
    open_word = False  # the piece before did not end with a space
    for text, start, end in pieces:
        bare = text.strip()
        if not bare or (bare.startswith("<") and bare.endswith(">")):
            continue
        start_ms = round(start + shift_ms)
        end_ms = max(round(end + shift_ms), start_ms)
        if words and open_word and not text[:1].isspace():
            last = words[-1]
            words[-1] = Word(last.text + bare, last.start_ms, max(last.end_ms, end_ms))
        else:
            words.append(Word(" " + bare, start_ms, end_ms))
        open_word = not text[-1:].isspace()
    return words


def _stretches(
    links: Sequence[Link], duration_ms: int
) -> tuple[list[tuple[int, int, Link]], str | None]:
    """Return each link's stretch of the file, in order, or why they are in doubt."""
    stretches: list[tuple[int, int, Link]] = []
    covered_to = 0
    for link in sorted(links, key=lambda item: item.start_ms):
        start = round(link.start_ms + link.from_ms)
        end = round(link.start_ms + link.to_ms)
        if start < covered_to - MAX_DRIFT_MS:
            return [], "links_overlap"
        if end > duration_ms + MAX_DRIFT_MS:
            return [], "link_past_end"
        if not link.clean:
            end -= END_TRIM_MS
        start, end = max(start, covered_to, 0), min(end, duration_ms)
        if end > start:
            stretches.append((start, end, link))
            covered_to = end
    return stretches, None


def _gaps(stretches: Sequence[tuple[int, int, Link]], duration_ms: int) -> list[Cut]:
    gaps: list[Cut] = []
    at = 0
    for start, end in [*((s, e) for s, e, _ in stretches), (duration_ms, duration_ms)]:
        if start - at >= MIN_GAP_MS:
            gaps.append(Cut(at, start))
        at = max(at, end)
    return gaps


def _cuts(gaps: Sequence[Cut], duration_ms: int) -> list[Cut]:
    cuts: list[Cut] = []
    for gap in gaps:
        start = max(0, gap.start_ms - PAD_MS)
        end = min(duration_ms, gap.end_ms + PAD_MS)
        if cuts and start <= cuts[-1].end_ms:
            cuts[-1] = Cut(cuts[-1].start_ms, end)
        else:
            cuts.append(Cut(start, end))
    return cuts


def plan(
    links: Sequence[Link], duration_ms: int, *, reported_ms: float | None = None
) -> Plan:
    """Decide what the live links cover of a file ``duration_ms`` long."""
    stretches, reason = _stretches(links, duration_ms)
    gaps = _gaps(stretches, duration_ms)
    words: list[Word] = []
    kept: list[tuple[int, int]] = []
    for start, end, link in stretches:
        inside = [
            word
            for word in whole_words(link.pieces, link.start_ms)
            if start <= word.middle < end
        ]
        inside = _whole_at_the_edges(inside, start, end, link, gaps)
        if inside:
            words.extend(inside)
            kept.append((inside[0].start_ms, inside[-1].end_ms))
    uncovered_ms = sum(gap.end_ms - gap.start_ms for gap in gaps)
    if reason is None:
        reason = _doubt(duration_ms, reported_ms, bool(words), uncovered_ms, len(gaps))
    return Plan(
        duration_ms=duration_ms,
        words=words,
        kept=kept,
        cuts=_cuts(gaps, duration_ms),
        gaps=len(gaps),
        uncovered_ms=uncovered_ms,
        reason=reason,
    )


def _whole_at_the_edges(
    words: list[Word], start: int, end: int, link: Link, gaps: Sequence[Cut]
) -> list[Word]:
    """
    Leave out a word cut where the link's audio starts or stops mid-recording.

    That also happens to a link that ended cleanly (a slow link the app gave up
    on). Only next to a gap, whose padded file audio then supplies the word.
    """
    audio_start = link.start_ms + link.from_ms
    audio_end = link.start_ms + link.to_ms
    if words and any(gap.end_ms == start for gap in gaps):
        if words[0].start_ms < audio_start + START_EDGE_MS:
            words = words[1:]
    if words and any(gap.start_ms == end for gap in gaps):
        if words[-1].end_ms > audio_end - EDGE_MS:
            words = words[:-1]
    return words


def _doubt(
    duration_ms: int,
    reported_ms: float | None,
    has_words: bool,
    uncovered_ms: int,
    gaps: int,
) -> str | None:
    if duration_ms <= 0:
        return "no_audio"
    if reported_ms is None or abs(reported_ms - duration_ms) > MAX_DRIFT_MS:
        return "length_mismatch"
    if not has_words:
        return "no_link"
    if uncovered_ms > Settings.compose_max_uncovered_ratio * duration_ms:
        return "uncovered"
    per_hour = Settings.compose_max_gaps_per_hour * duration_ms / 3_600_000
    if gaps > max(per_hour, FEW_GAPS):
        return "too_many_gaps"
    return None


def gap_words(
    pieces: Sequence[Piece], placed: Sequence[tuple[Cut, float]]
) -> list[Word]:
    """
    Move the words of the gap recording to file time.

    ``placed`` gives, for each cut, where it starts in the gap recording (the
    cuts are joined with silence between them). A piece outside every cut (in
    the silence) is dropped.
    """
    words: list[Word] = []
    for cut, reel_ms in placed:
        reel_end = reel_ms + cut.end_ms - cut.start_ms
        inside = [p for p in pieces if reel_ms <= (p[1] + p[2]) / 2 < reel_end]
        words.extend(whole_words(inside, cut.start_ms - reel_ms))
    return words


def merge(planned: Plan, from_file: Sequence[Word]) -> list[Word]:
    """Return the live words plus the file words of the gaps, in time order."""
    extra = [
        word
        for word in from_file
        if not any(start <= word.middle < end for start, end in planned.kept)
    ]
    return sorted([*planned.words, *extra], key=lambda word: word.start_ms)


def text_of(words: Sequence[Any]) -> str:
    """Join words (each starts with its own space) into the transcript."""
    return "".join(word.text for word in words).strip()
