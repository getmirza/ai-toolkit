"""Mirza Qalam dictation services: vocabulary, cleanup, and feedback."""

from __future__ import annotations

import asyncio
import contextlib
import difflib
import hashlib
import itertools
import logging
import math
import re
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

from beanie import UpdateResponse
from fastapi_mongo_base.errors import NotFoundError
from fastapi_mongo_base.tasks import TaskStatusEnum
from pymongo.errors import DuplicateKeyError

from apps.language.promptic import services as promptic_services
from apps.language.promptic.models import PrompticTask
from apps.openai_compat.web_search import run_search
from apps.transcribe import dictation_sub
from utils.billing import finance

from . import fast_cleanup, quotes
from .models import DictationKeyboardSync, DictationVocabulary, KeyboardDevice
from .schemas import (
    MAX_DEVICE_INSTALLS,
    MAX_DEVICE_VERSIONS,
    MAX_TITLE_INPUT_CHARS,
    TARGET_LANGUAGES,
    WRITE_KINDS,
    DeviceReport,
    normalize_terms,
)

logger = logging.getLogger(__name__)

CLEANUP_PROMPT = "cleanup"
REWRITE_PROMPT = "keyboard_rewrite"
REWRITE_FAILED = "rewrite_failed"
CLEANUP_CUT = "cleanup_cut"
CLEANUP_SHORT = "cleanup_short"
CLEANUP_TIMEOUT = "cleanup_timeout"
CLEANUP_DROPPED = "cleanup_dropped"
CLEANUP_ADDED = "cleanup_added"
# Apps without ``cleanup: true`` (0.1.183 path): past this the person gets
# their raw text back at once (owner 2026-12-01: «خیلی خیلی سریع»).
CLEANUP_WAIT_S = 10.0
# The keyboard's AI edits of written text are included in the keyboard plan (owner,
# 20 Dec 2026). A person with plan time left pays no coins for them, up to this many
# a day per person; past it the coin check decides as before. Counted per process, so
# it is a guard against abuse, not an exact meter.
PLAN_DAILY_EDITS = 300
PLAN_CACHE_S = 60.0
PLAN_NO_CACHE_S = 15.0
_PLAN_SEEN: dict[str, float] = {}
_PLAN_NONE: dict[str, float] = {}
_PLAN_USED: dict[str, tuple[str, int]] = {}


async def plan_covers(user_id: str, workspace_id: str | None) -> bool:
    """
    Whether this AI edit is paid by the keyboard plan.

    True only when saas says the plan has time left (a failed question is False, so
    nothing becomes free) and the person is under today's cap.
    """
    now = time.monotonic()
    key = f"{user_id}:{workspace_id}"
    if _PLAN_NONE.get(key, 0.0) > now:
        return False
    if _PLAN_SEEN.get(key, 0.0) < now:
        if not await dictation_sub.plan_active(user_id, workspace_id):
            _PLAN_NONE[key] = now + PLAN_NO_CACHE_S
            return False
        _PLAN_SEEN[key] = now + PLAN_CACHE_S
    today = datetime.now(UTC).date().isoformat()
    day, used = _PLAN_USED.get(user_id, (today, 0))
    if day != today:
        _PLAN_USED.clear()
        used = 0
    if used >= PLAN_DAILY_EDITS:
        logger.warning("dictation.plan_cap user=%s edits=%d", user_id, used)
        return False
    _PLAN_USED[user_id] = (today, used + 1)
    logger.info("dictation.plan_covered user=%s edits_today=%d", user_id, used + 1)
    return True


TIDY_PROMPT = "keyboard_tidy"
# A keyboard cleanup that ended with one of these gives the raw text back
# (200, cleaned=false), never an error.
RAW_TEXT_ERRORS = frozenset({
    CLEANUP_TIMEOUT,
    CLEANUP_CUT,
    CLEANUP_SHORT,
    CLEANUP_DROPPED,
    CLEANUP_ADDED,
})
# A stream marker the recogniser left at the end of the text. «<end>» and
# «[end]» have no word edge after them, so each form is matched on its own.
END_MARKER = re.compile(r"(?i)(?:<end>|\[end\]|\bend\b)[.\s]*$")
# What a model reports when its answer hit max_tokens (OpenAI-compatible
# "length"; "max_tokens" as Gemini and Anthropic name it).
LENGTH_STOPS = frozenset({"length", "max_tokens"})
# A plain cleanup keeps the words: under MIN_KEPT_WORDS of a text of
# MIN_CHECKED_WORDS or more is a cut or a summary (same rule as the keyboard's
# KeptWords.enough).
MIN_CHECKED_WORDS = 20
MIN_KEPT_WORDS = 0.6

# «مثل خودم» (spec ص۹): the server's own sentence for each descriptor key the
# phone may send (schemas.TONE_DESCRIPTORS). Only these sentences reach the
# prompt, so a tone profile can describe a style and can never give an order.
TONE_SENTENCES = {
    "formal": "They write in formal, written (کتابی) Persian.",
    "colloquial": (
        "They write in spoken, colloquial (محاوره‌ای) Persian: «می‌خوام»، «نداره»."
    ),
    "short_sentences": "Their sentences are short.",
    "long_sentences": "Their sentences are long and complete.",
    "emoji": "They use emoji; keep the emoji the text has.",
    "no_emoji": "They do not use emoji.",
    "end_mark": "They end sentences with a full stop or a question mark.",
    "no_end_mark": "They leave the last sentence without a full stop.",
    "exclaims": "They often use «!».",
    "greet_salam": "When they greet, they say «سلام».",
    "greet_dorood": "When they greet, they say «درود».",
    "greet_salam_aleykom": "When they greet, they say «سلام علیکم».",
    "greet_vaght_bekheyr": "When they greet, they say «وقت بخیر».",
    "greet_sobh_bekheyr": "When they greet, they say «صبح بخیر».",
    "thanks_mamnoon": "When they thank, they say «ممنون».",
    "thanks_merci": "When they thank, they say «مرسی».",
    "thanks_moteshakeram": "When they thank, they say «متشکرم».",
    "thanks_sepas": "When they thank, they say «سپاس».",
    "thanks_tashakor": "When they thank, they say «تشکر».",
    "thanks_damet_garm": "When they thank, they say «دمت گرم».",
}


def tone_lines(tone_profile: str) -> str:
    """Turn a validated tone profile (keys joined by commas) into prompt lines."""
    return "\n".join(f"- {TONE_SENTENCES[key]}" for key in tone_profile.split(","))


def rewrite_output_ok(style: str | None, text: str, result: str) -> bool:
    """
    Check that a rewrite is of the kind that was asked for.

    English must have a Latin letter when the text had any letter; a
    bulleted list must have a bullet. Other styles are not checked.
    """
    if style == "english":
        has_letters = any(char.isalpha() for char in text)
        return not has_letters or re.search(r"[A-Za-z]", result) is not None
    if style == "bullets":
        return "•" in result
    return True


def _word_count(text: str) -> int:
    # A half-space separates like a space: «می خوام» → «می‌خوام» loses no word.
    return len(text.replace("\u200c", " ").split())


def kept_enough_words(text: str, result: str) -> bool:  # ruff: ignore[complex-structure] -- mirrors KeptWords.enough
    """
    Check that a plain cleanup kept the person's text, matching client KeptWords.enough.

    Strips spoken layout/structure commands, exempts bounded stretches removed by spoken
    delete commands, and checks
    remaining share (< 20 words: >= ceil(0.5*n) matched & written; >= 20 words: >= 60%
    written, >= 40% in each fifth,
    and >= 3 of the last 6 non-filler words near the end).
    """
    if not result.strip():
        return not text.strip()
    if _word_count(text) < MIN_CHECKED_WORDS:
        return True
    spoken, joined_spoken = _norm_words_with_zwnj(text, normalize_digits=True)
    places: list[int] = []
    said, joined_said = _without_structure_commands(spoken, joined_spoken, places)
    if not said and spoken:
        return False
    out_spans = _norm_word_spans(result, normalize_digits=True)
    output = [w for w, _, _ in out_spans]
    dropped, _, del_indices, opcodes = _analyze_cleanup_diff(
        said, output, result, out_spans, joined_said
    )
    # A phrase said twice and a statement taken back are edits, not lost text.
    del_indices = (
        del_indices
        | _taken_back_indices(spoken, places, dropped)
        | _repeated_indices(said, dropped)
    )
    rem = [i for i in range(len(said)) if i not in del_indices]
    if not rem:
        return False
    match_out = {
        i: j1 + (i - i1)
        for tag, i1, i2, j1, _ in opcodes
        if tag == "equal"
        for i in range(i1, i2)
    }
    if len(rem) < MIN_CHECKED_WORDS:
        rem_kept = sum(1 for i in rem if i in match_out)
        return rem_kept >= math.ceil(0.5 * len(rem)) and len(output) >= 0.5 * len(rem)
    if len(output) < MIN_KEPT_WORDS * len(rem):
        return False
    # Windows of about 12 words, so a lost sentence shows in a long part too.
    windows = max(5, len(rem) // 12)
    for part in range(windows):
        start = len(rem) * part // windows
        stop = len(rem) * (part + 1) // windows
        if sum(
            1 for k in rem[start:stop] if k in match_out
        ) < 0.4 * (stop - start) and not _written_nearby(
            said, rem, start, stop, match_out, output
        ):
            return False
    tail_candidates: list[int] = []
    seen_tail: set[str] = set()
    for idx in reversed(rem[-12:]):
        word = said[idx]
        if word in _TAIL_FILLERS or word in seen_tail:
            continue
        seen_tail.add(word)
        tail_candidates.append(idx)
        if len(tail_candidates) == 6:
            break
    end_cut = len(output) - max(12, int(0.15 * len(output)))
    return sum(
        1 for idx in tail_candidates if match_out.get(idx, -1) >= end_cut
    ) >= min(3, len(tail_candidates))


# A window the word-by-word comparison lost may only be reordered: this share
# of its words must then stand in the answer between the window's neighbours.
_NEARBY_SHARE = 0.6
_NEARBY_REACH = 12


def _written_nearby(
    said: list[str],
    rem: list[int],
    start: int,
    stop: int,
    match_out: dict[int, int],
    output: list[str],
) -> bool:
    """Return True when the words of rem[start:stop] stand in the answer there."""
    lead = rem[max(0, start - _NEARBY_REACH) : start]
    before = [match_out[k] for k in lead if k in match_out]
    after = [match_out[k] for k in rem[stop : stop + _NEARBY_REACH] if k in match_out]
    low = max(0, (before[-1] if before else 0) - _NEARBY_REACH)
    high = (after[0] if after else len(output)) + _NEARBY_REACH
    there = set(output[low:high])
    window = [said[k] for k in rem[start:stop]]
    return sum(1 for word in window if word in there) >= _NEARBY_SHARE * len(window)


# Words a cleanup may drop anywhere (normalised: no diacritics, no ZWNJ).
_FILLERS = frozenset({"ام", "آآ", "اوم", "اه", "خب", "ببین", "یعنی", "um", "uh"})  # ruff: ignore[ambiguous-unicode-character-string] -- Persian words
_FILLERS |= {"so", "well"}
# A hesitation sound however long it was drawn out: «اممم»، «آآآ»، «هممم»، "umm".
_DRAWN_FILLER = re.compile(
    r"(?:ا+م+|ا+ه+|آ+|ا+و+م+|ه+و+م+|هم{2,}|u+m+|u+h+|h+m+|er+m*)"  # ruff: ignore[ambiguous-unicode-character-string] -- Persian sounds
)


def _is_filler(word: str) -> bool:
    """Return True for a word a cleanup may drop anywhere."""
    return word in _FILLERS or _DRAWN_FILLER.fullmatch(word) is not None


_TAIL_FILLERS = _FILLERS | frozenset({"ا", "چیز"})  # ruff: ignore[ambiguous-unicode-character-string] -- Persian words
# Words that say nothing about the slot «X نه، Y» replaces (review 2).
_FUNCTION = frozenset({
    "من",
    "تو",
    "او",
    "ما",
    "شما",
    "اونا",
    "اون",
    "این",
    "رو",
    "را",
    "به",
    "از",
    "که",
    "و",
    "با",
    "هم",
    "یه",
    "the",
    "a",
    "to",
})
# Persian names of Latin letters, as ASR writes spelled acronyms.
_LETTER_NAMES = frozenset({
    "ای",
    "بی",
    "سی",
    "دی",
    "ایی",
    "اف",
    "جی",
    "اچ",
    "آی",
    "جِی",
    "کی",
    "کِی",
    "ال",
    "ام",
    "ان",
    "او",
    "پی",
    "کیو",
    "آر",
    "اس",
    "تی",
    "یو",
    "وی",
    "دبلیو",
    "اکس",
    "ایکس",
    "وای",
    "زد",
    "زی",
})
_NUMBER_WORDS = {
    "صفر": 0,
    "یک": 1,
    "یه": 1,
    "دو": 2,
    "سه": 3,
    "چهار": 4,
    "پنج": 5,
    "شش": 6,
    "شیش": 6,
    "هفت": 7,
    "هشت": 8,
    "نه": 9,
    "ده": 10,
    "یازده": 11,
    "دوازده": 12,
    "سیزده": 13,
    "چهارده": 14,
    "پانزده": 15,
    "پونزده": 15,
    "شانزده": 16,
    "شونزده": 16,
    "هفده": 17,
    "هیفده": 17,
    "هجده": 18,
    "هیجده": 18,
    "نوزده": 19,
    "بیست": 20,
    "سی": 30,
    "چهل": 40,
    "پنجاه": 50,
    "شصت": 60,
    "هفتاد": 70,
    "هشتاد": 80,
    "نود": 90,
    "صد": 100,
    "یکصد": 100,
    "دویست": 200,
    "سیصد": 300,
    "چهارصد": 400,
    "پانصد": 500,
    "پونصد": 500,
    "ششصد": 600,
    "هفتصد": 700,
    "هشتصد": 800,
    "نهصد": 900,
}
_SCALES = {"هزار": 1000, "میلیون": 1_000_000, "میلیارد": 1_000_000_000}
_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


def _spoken_number(words: list[str]) -> int | None:
    """Return the value of spoken Persian number words («بیست و پنج»), or None."""
    total = current = 0
    seen = False
    joined = True  # a number word must follow «و» or a scale word, or start
    for word in words:
        if word == "و":
            joined = True
            continue
        if seen and not joined and word not in _SCALES and word != "صد":
            return None  # «سه چهار»: two choices, not one number
        joined = word in _SCALES
        if word == "صد" and 0 < current % 100 < 10:
            current = current - current % 100 + (current % 100) * 100  # «سه صد»
        elif word in _NUMBER_WORDS:
            current += _NUMBER_WORDS[word]
        elif word in _SCALES:
            total += max(current, 1) * _SCALES[word]
            current = 0
        else:
            return None
        seen = True
    return total + current if seen else None


def _same_in_other_script(source: list[str], output: list[str]) -> bool:
    """
    Return True when ``output`` writes ``source`` in Latin letters or digits.

    Only spelled letters («ای پی آی» → «API») or one number of the same value
    («بیست و پنج» → «۲۵»); anything else that went is a drop (review 2).
    """
    source = [w for w in source if w not in _FILLERS]  # «اوم ای پی آی»
    joined = "".join(output)
    if source and all(w in _LETTER_NAMES for w in source):
        # One letter per spelled name: «ای پی آی اس دی کی» is not «API».
        return joined.isascii() and joined.isalpha() and len(joined) == len(source)
    value = _spoken_number(source)
    digits = joined.translate(_DIGITS).replace(",", "").replace("٬", "")
    return value is not None and digits.isdigit() and int(digits) == value


# Letters of both scripts by how they sound; vowels are not written alike.
_SOUNDS = str.maketrans({
    **dict.fromkeys("سصثزذظضz", "s"),
    **dict.fromkeys("گقغکcqg", "k"),
    **dict.fromkeys("طت", "t"),
    **dict(zip("بپجدرفلمنهحشخ", "bpjdrflmnhh$@", strict=True)),
    "x": "ks",
    **dict.fromkeys("اآیوعئءؤأaeiouyw", ""),
})
_LATIN = re.compile(r"[a-z]")
_SPLIT_MIN_SOUNDS = 5


def _split_foreign_word_joined(source: list[str], output: list[str]) -> bool:
    """
    Return True when ``output`` is ``source`` as one foreign word, whole again.

    The recogniser cuts a rare foreign word across scripts («exist. آنسیالیست»);
    «اگزیستانسیالیست» or "existentialist" loses nothing. Every piece must be
    heard in the answer, so a real word beside it («exist نه») is still a drop.
    """
    if len(output) != 1 or len(source) < 2:
        return False
    if not any(_LATIN.search(w) for w in source) or not any(
        _PERSIAN_LETTER.search(w) for w in source
    ):
        return False
    pieces = [w.translate(_SOUNDS) for w in source]
    whole, heard = "".join(pieces), output[0].translate(_SOUNDS)
    # A one-sound word («دو», «از») would pass for a suffix: "download دو" → "downloaded".
    if min(map(len, pieces)) < 2 or min(len(whole), len(heard)) < _SPLIT_MIN_SOUNDS:
        return False
    if any(w in _NUMBER_WORDS or w in _SCALES for w in source):
        return False
    matcher = difflib.SequenceMatcher(None, whole, heard, autojunk=False)
    if matcher.ratio() < 0.85:
        return False
    found = {i for a, _, size in matcher.get_matching_blocks() for i in range(a, a + size)}
    start = 0
    for piece in pieces:
        end = start + len(piece)
        if len(found.intersection(range(start, end))) < 0.75 * len(piece):
            return False
        start = end
    return True


# A dropped stretch is a self-correction only next to one of these, or when
# the same slot is said again right after it (review 2026-12-01).
_CUES = frozenset({"ببخشید", "منظورم", "اشتباه", "sorry", "mean", "scratch"})

# Multi-word spoken self-correction cues (normalized; ZWNJ splits «می‌گم» → «می», «گم»).
_CORRECTION_PHRASES: tuple[tuple[str, ...], ...] = (
    ("دوباره", "میگم"),
    ("دوباره", "بگم"),
    ("دوباره", "می", "گم"),
    ("از", "اول", "میگم"),
    ("از", "اول", "بگم"),
    ("از", "اول", "می", "گم"),
    ("اصلاح", "میکنم"),
    ("اصلاح", "کنم"),
    ("اصلاح", "می", "کنم"),
)

# Spoken structure / layout command phrases that cleanup may execute and drop
# ONLY when a newline actually appears at that exact gap in the cleaned output.
_FORMAT_COMMAND_PHRASES: tuple[tuple[str, ...], ...] = (
    ("برو", "پاراگراف", "بعدی", "هم", "بنویس", "که"),
    ("برو", "پاراگراف", "بعدی", "هم", "بنویس"),
    ("پاراگراف", "بعدی", "هم", "بنویس", "که"),
    ("پاراگراف", "بعدی", "هم", "بنویس"),
    ("پاراگراف", "بعدی", "بنویس", "که"),
    ("پاراگراف", "بعدی", "بنویس"),
    ("برو", "پاراگراف", "بعدی"),
    ("برو", "پاراگراف", "جدید"),
    ("پاراگراف", "بعدی"),
    ("پاراگراف", "جدید"),
    ("برو", "خط", "بعدی"),
    ("برو", "خط", "بعد"),
    ("خط", "بعدی"),
    ("خط", "بعد"),
    ("اینتر",),
    ("new", "paragraph"),
    ("new", "line"),
    ("نقطه", "سر", "خط"),
    ("برو", "سر", "خط"),
    ("سر", "خط"),
    # "Number one …" is written as a numbered item.
    *(("شماره", n) for n in ("یک", "دو", "سه", "چهار", "پنج", "شش")),
)
# A spoken bullet starts a «• » line (2026-12-17). Not in the client's
# KeptWords list, so only the short-text check knows them.
_BULLET_COMMAND_PHRASES: tuple[tuple[str, ...], ...] = (
    ("بولت", "پوینت"),
    ("بولت",),
    ("مورد", "بعدی"),
    ("آیتم", "بعدی"),
    ("bullet", "point"),
    ("bullet",),
    ("next", "item"),
)
# The speaker drops what they just said: «نه اصلاً علی رو ول کن»، «هیچی
# بیخیال»، "actually never mind". These words are also ordinary talk («گفتم
# بیخیال»), so they count only after a turn word and never as reported speech.
_ABANDON_PHRASES: tuple[tuple[str, ...], ...] = (
    ("ولش", "کن"),
    ("ول", "کن"),
    ("بیخیال",),
    ("بی", "خیال"),
    ("صبر", "کن"),
    ("never", "mind"),
    ("forget", "that"),
    ("forget", "it"),
    ("scratch", "that"),
)
_TURN_WORDS = frozenset({"نه", "اصلا", "هیچی", "actually", "no", "oh", "wait"})
_TURN_REACH = 4
_SAYING_WORDS = frozenset({
    "گفتم",
    "گفت",
    "گفتن",
    "گفته",
    "گفتی",
    "بگو",
    "بگم",
    "میگه",
    "میگم",
    "said",
    "say",
    "says",
    "told",
})
# A stretch dropped next to an explicit cue is not judged as lost text in a
# long dictation, up to this many words (a sentence or two taken back).
_CUE_REACH = 40
# Where in such a stretch the cue must stand, counted from its end: a
# correction cue is its last words; an abandoning phrase may be followed by
# a closing clause («… اصلاً ولش کن، اینو بعداً تو جلسه می‌گم»).
_CUE_ZONE = 4
_ABANDON_ZONE = 20


# Spoken delete commands: «این جمله رو پاک کن»، «حذفش کن»، «ولش کن». When cleanup
# executes one it drops the command AND
# the words it points at, so the dropped stretch that holds the command is allowed as a
# whole (owner, 7 Dec 2026:
# when the user asks us to delete, we must delete; the guard must not hand back the raw
# text). «پاک کن» as a noun
# (an eraser) is no command: «مداد پاک کن»، «یه پاک کن».
_DELETE_COMMAND_PHRASES: tuple[tuple[str, ...], ...] = (
    ("پاک", "کن"),
    ("پاک", "کنید"),
    ("پاکش", "کن"),
    ("پاکش", "کنید"),
    ("پاکشون", "کن"),
    ("حذف", "کن"),
    ("حذف", "کنید"),
    ("حذفش", "کن"),
    ("حذفش", "کنید"),
    ("حذفشون", "کن"),
    ("ولش", "کن"),
    ("بیخیال",),
    ("بی", "خیال"),
    ("delete", "that"),
    ("scratch", "that"),
)
_DELETE_REACH_BACK = 25
# "Delete" alone can be an order to the reader ("delete the files"): it is a
# command to the keyboard only when it points at what was just said.
_DELETE_POINTERS = frozenset({
    "این",
    "اینو",
    "اینم",
    "اینا",
    "اینارو",
    "اون",
    "اونو",
    "جمله",
    "قبلی",
    "آخری",
})
# These are also ordinary talk ("forget it"): a command only when the
# same thing is said again after them.
_DROP_IT = frozenset({("ولش", "کن"), ("بیخیال",), ("بی", "خیال")})
_POINTED = frozenset({("پاک", "کن"), ("پاک", "کنید"), ("حذف", "کن"), ("حذف", "کنید")})
_DELETE_REACH_FORWARD = 4
_POINTER_REACH = 6
_ERASER_BEFORE = frozenset({"مداد", "یه", "یک", "تخته", "شیشه", "تا"})
_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670]")
_NON_WORD_ZWNJ_RE = re.compile(r"[^\w\s\u200c]")
_SPAN_TOKEN_RE = re.compile(r"(?:[^\W\u200c]|[\u064b-\u065f\u0670])+")


def _points_back(words: list[str], i: int, phrase: tuple[str, ...]) -> bool:
    """Return True when the delete phrase at ``i`` is meant for the keyboard."""
    if phrase in _POINTED:
        # «این پیام فقط تست بود. پاک کن»: the pointer opens the sentence.
        reach = words[max(0, i - _POINTER_REACH) : i]
        return any(w in _DELETE_POINTERS for w in reach)
    if phrase in _DROP_IT:
        after = i + len(phrase)
        said_again = set(words[after : after + 4]) & set(words[max(0, i - 4) : i])
        return bool(said_again - _FUNCTION)
    return True


def _delete_commands_in_run(
    words: list[str], run: list[int], joined_before: list[bool] | None
) -> list[tuple[int, int]]:
    inside = set(run)
    found: list[tuple[int, int]] = []
    i = run[0]
    end = run[-1] + 1
    while i < end:
        matched: tuple[str, ...] | None = None
        for phrase in _DELETE_COMMAND_PHRASES:
            plen = len(phrase)
            if (
                i + plen <= end
                and tuple(words[i : i + plen]) == phrase
                and all((i + k) in inside for k in range(plen))
            ):
                before = words[i - 1] if i > 0 else ""
                is_compound_eraser = bool(
                    joined_before and plen > 1 and joined_before[i + 1]
                )
                if phrase[0] == "پاک" and (
                    before in _ERASER_BEFORE or is_compound_eraser
                ):
                    continue  # an eraser, not a command
                if matched is None or plen > len(matched):
                    matched = phrase
        if matched is not None and _points_back(words, i, matched):
            found.append((i, i + len(matched)))
            i += len(matched)
        else:
            i += 1
    return found


def _delete_command_indices(
    words: list[str], dropped: set[int], joined_before: list[bool] | None = None
) -> set[int]:
    """Return indices a spoken delete command lets a cleanup drop."""
    allowed: set[int] = set()
    ordered = sorted(dropped)
    run: list[int] = []
    for idx in [*ordered, None]:
        if idx is not None and (not run or idx == run[-1] + 1):
            run.append(idx)
            continue
        if run:
            for cmd_start, cmd_end in _delete_commands_in_run(
                words, run, joined_before
            ):
                lo = max(run[0], cmd_start - _DELETE_REACH_BACK)
                hi = min(run[-1] + 1, cmd_end + _DELETE_REACH_FORWARD)
                allowed.update(range(lo, hi))
        run = [idx] if idx is not None else []
    return allowed


_CLIENT_COMMAND_PHRASES: tuple[tuple[str, ...], ...] = (
    *_FORMAT_COMMAND_PHRASES,
    ("این", "پاراگراف", "بعدیه"),
    ("فهرست",),
    ("دوباره", "می", "گم"),
    ("دوباره", "میگم"),
    ("اینو", "دوباره"),
    ("از", "اول"),
    ("نه", "صبر", "کن"),
    ("ببخشید",),
    ("منظورم",),
)
_LIST_HEADS = frozenset({"تاپیک", "موضوع", "پاراگراف"})
_ORDINALS = frozenset({
    "اول",
    "دوم",
    "سوم",
    "چهارم",
    "پنجم",
    "ششم",
    "هفتم",
    "هشتم",
    "نهم",
    "دهم",
})
_ORDINAL_TAILS = frozenset({"بنویس", "که", "بذار", "هم"})
_BARE_ORDINALS = _ORDINALS | frozenset({"یک", "دو", "سه", "چهار", "پنج"})


def _without_structure_commands(
    words: list[str], joined_before: list[bool], places: list[int] | None = None
) -> tuple[list[str], list[bool]]:
    """
    Strip spoken structure and command phrases before the share checks.

    Same rule as the keyboard's KeptWords.withoutCommands. ``places`` gets
    the index in ``words`` of every word that stays.
    """
    out: list[str] = []
    joined_out: list[bool] = []
    i = 0
    n = len(words)
    while i < n:
        phrase = max(
            (
                p
                for p in _CLIENT_COMMAND_PHRASES
                if i + len(p) <= n and tuple(words[i : i + len(p)]) == p
            ),
            key=len,
            default=None,
        )
        if phrase is not None:
            i += len(phrase)
        elif words[i] in _LIST_HEADS and i + 1 < n and words[i + 1] in _ORDINALS:
            i += 2
            while i < n and words[i] in _ORDINAL_TAILS:
                i += 1
        elif words[i] in _BARE_ORDINALS and i + 1 < n and words[i + 1] in _LIST_HEADS:
            i += 1
        else:
            out.append(words[i])
            joined_out.append(joined_before[i])
            if places is not None:
                places.append(i)
            i += 1
    return out, joined_out


def _taken_back_indices(
    spoken: list[str], places: list[int], dropped: list[int]
) -> set[int]:
    """
    Return the dropped words (indices after the command strip) the speaker took back.

    A stretch of at most _CUE_REACH dropped words counts when the cue that
    takes it back stands at its end or right after it: the old words come
    first, then «نه ببخشید» (within the last _CUE_ZONE words), or «اصلاً ولش
    کن» / "never mind" and the few words that close it (_ABANDON_ZONE). A
    cue word earlier in the stretch explains nothing: «ببخشید که دیر جواب
    دادم» and the sentences after it are lost text. ``places`` maps each
    index to ``spoken``, where the cue words the strip removed still stand.
    """
    found: set[int] = set()
    for run in _runs(sorted(dropped), set()):
        if len(run) > _CUE_REACH:
            continue
        start = places[run[0] - 1] + 1 if run[0] > 0 else 0
        stop = places[run[-1] + 1] if run[-1] + 1 < len(places) else len(spoken)
        if stop <= start:
            continue
        if _cue_at_end(spoken, start, stop - 1):
            found.update(run)
    return found


def _norm_word_spans(
    text: str, *, normalize_digits: bool = False
) -> list[tuple[str, int, int]]:
    """Return normalized words of ``text`` with their (start, end) char offsets."""
    spans: list[tuple[str, int, int]] = []
    for m in _SPAN_TOKEN_RE.finditer(text):
        norm = _DIACRITICS_RE.sub("", m.group(0))
        norm = norm.replace("\u064a", "\u06cc").replace("\u0643", "\u06a9").lower()
        if normalize_digits:
            norm = norm.translate(_DIGITS)
        if norm:
            spans.append((norm, m.start(), m.end()))
    return spans


def _format_command_indices(
    words: list[str],
    dropped: set[int],
    phrases: tuple[tuple[str, ...], ...] | None = None,
) -> set[int]:
    """Return indices inside ``dropped`` covered by explicit spoken layout commands."""
    if phrases is None:
        phrases = (*_FORMAT_COMMAND_PHRASES, *_BULLET_COMMAND_PHRASES)
    allowed: set[int] = set()
    i = 0
    n = len(words)
    while i < n:
        if i not in dropped:
            i += 1
            continue
        matched = 0
        for phrase in phrases:
            plen = len(phrase)
            if (
                i + plen <= n
                and tuple(words[i : i + plen]) == phrase
                and all((i + k) in dropped for k in range(plen))
            ):
                matched = plen
                break
        if matched:
            allowed.update(range(i, i + matched))
            i += matched
        else:
            i += 1
    return allowed


def _norm_words_with_zwnj(
    text: str, *, normalize_digits: bool = False
) -> tuple[list[str], list[bool]]:
    text = _DIACRITICS_RE.sub("", text)
    text = text.replace("\u064a", "\u06cc").replace("\u0643", "\u06a9").lower()
    if normalize_digits:
        text = text.translate(_DIGITS)
    text = _NON_WORD_ZWNJ_RE.sub(" ", text)
    words: list[str] = []
    joined_before: list[bool] = []
    for token in text.split():
        first = True
        for sub in token.split("\u200c"):
            if sub:
                words.append(sub)
                joined_before.append(not first)
                first = False
    return words, joined_before


def _has_phrase(run: list[str], phrases: tuple[tuple[str, ...], ...]) -> bool:
    n = len(run)
    for phrase in phrases:
        plen = len(phrase)
        for i in range(n - plen + 1):
            if tuple(run[i : i + plen]) == phrase:
                return True
    return False


def _abandon_cue(words: list[str], first: int, last: int) -> bool:
    """Return True when words[first..last] holds a statement being dropped."""
    for i in range(first, last + 1):
        for phrase in _ABANDON_PHRASES:
            end = i + len(phrase)
            if tuple(words[i:end]) != phrase or end > last + 1:
                continue
            before = words[max(first, i - _TURN_REACH) : i]
            turned = any(w in _TURN_WORDS for w in before)
            reported = any(w in _SAYING_WORDS for w in words[max(0, i - 2) : i])
            if turned and not reported:
                return True
    return False


def _explicit_cue(
    words: list[str], first: int, last: int, *, abandon: bool = True
) -> bool:
    """Return True when words[first..last] holds words that take back what was said."""
    run = words[first : last + 1]
    if any(w in _CUES for w in run):
        return True
    if _has_phrase(run, _CORRECTION_PHRASES):
        return True
    if abandon and _abandon_cue(words, first, last):
        return True
    pairs = list(itertools.pairwise(run))
    if any(a == b == "نه" for a, b in pairs):
        return True  # «نه نه»
    return any(a == "یعنی" and b in {"نه", "منظورم"} for a, b in pairs)


def _cue_at_end(words: list[str], first: int, last: int) -> bool:
    """Return True when words[first..last] ends in the cue that takes it back."""
    return _explicit_cue(
        words, max(first, last + 1 - _CUE_ZONE), last, abandon=False
    ) or _abandon_cue(words, max(first, last + 1 - _ABANDON_ZONE), last)


def _correction_cue(words: list[str], first: int, last: int) -> bool:
    """Return True when words[first..last], dropped, reads as a self-correction."""
    run = words[first : last + 1]
    if _cue_at_end(words, first, last):
        return True
    after = words[last + 1 : last + 5]
    if (
        len(run) >= 2
        and run[-1] == "نه"
        and run[-2] in _NUMBER_WORDS
        and after
        and after[0] in _NUMBER_WORDS
    ):
        return True  # «ساعت سه نه چهار»: a number takes the place of a number
    if after and run[0] == after[0] and "نه" not in run:
        return True  # a restart: «من دارم، من فکر کنم»، «دو تا، دو تا»
    for i, word in enumerate(words):
        # «X نه Y» with the same slot on both sides: «دو کیلو … نه سه کیلو»
        if word == "نه" and first <= i + 1 and i - 1 <= last:
            left = set(words[max(0, i - 4) : i]) - _FILLERS - _FUNCTION - {"نه"}
            right = set(words[i + 1 : i + 5]) - _FILLERS - _FUNCTION - {"نه"}
            if left & right:
                return True
    return False


def _gap(result: str, out_spans: list[tuple[str, int, int]], j1: int, j2: int) -> str:
    """Return what ``result`` holds between its words at the gap [j1..j2)."""
    if not out_spans:
        return result
    start = out_spans[j1 - 1][2] if j1 > 0 else 0
    end = out_spans[j2][1] if j2 < len(out_spans) else len(result)
    return result[start:end]


# What parts the items of a list written on one line.
_ITEM_MARKS = frozenset(":،,؛;")


def _layout_command_indices(
    source: list[str], span: set[int], gap: str
) -> set[int]:
    """
    Return the dropped layout commands of ``span`` that the answer executed.

    A line or paragraph command needs a line break at its place. A spoken
    bullet may also become a list on one line («کارها: خرید، نظافت»).
    """
    if "\n" in gap:
        return _format_command_indices(source, span)
    if _ITEM_MARKS & set(gap):
        return _format_command_indices(source, span, _BULLET_COMMAND_PHRASES)
    return set()


_EMOJI_RE = re.compile("[\U0001f000-\U0001faff\u2600-\u27bf\u2b00-\u2bff\u2190-\u21ff\u2300-\u23ff]")
# The recogniser also writes «موجی» and «ایمجی» for «اموجی» (owner dictation, 14 Dec 2026).
_EMOJI_WORDS = frozenset({"اموجی", "ایموجی", "موجی", "امجی", "ایمجی", "emoji"})
_TITLE_WORDS = frozenset({"عنوان", "تیتر"})
_EMOJI_NAME_REACH = 3
_LIST_NUMBER_WORDS = frozenset({"یک", "دو", "سه", "چهار", "پنج", "شش", "هفت", "هشت", "نه", "ده"})


def _emoji_title_command_indices(
    source: list[str], dropped: set[int], result: str
) -> set[int]:
    """
    Spoken «اموجی X» and a leading «عنوان»/«تیتر» that the answer executed.

    «اموجی» plus the up to three dropped words that name it count as executed only
    when the answer holds an emoji. A first word «عنوان»/«تیتر» counts as executed
    when it was dropped and the answer has a line break (title line, then text).
    The client KeptWords does not judge such short texts, and longer ones have room
    for the two or three dropped words, so no client change is needed.
    """
    found: set[int] = set()
    has_emoji = _EMOJI_RE.search(result) is not None
    for i in sorted(dropped):
        if has_emoji and source[i] in _EMOJI_WORDS:
            found.add(i)
            # «سه اموجی خنده» in a list: the number turned into «۳.» in the same stretch.
            if i - 1 in dropped and source[i - 1] in _LIST_NUMBER_WORDS:
                found.add(i - 1)
            k = i + 1
            while k in dropped and k <= i + _EMOJI_NAME_REACH:
                found.add(k)
                k += 1
        elif i == 0 and source[i] in _TITLE_WORDS and "\n" in result.strip():
            found.add(i)
    return found


_NUMBERED_LINE = re.compile(r"^[ \t]*[0-9\u06f0-\u06f9]{1,2}[.)][ \t]+\S")


def _list_label_indices(source: list[str], dropped: list[int], result: str) -> set[int]:
    """
    Return the dropped spoken list labels the answer wrote as list numbers.

    In «اینتر اول شیر اینتر دوم نون», written as a numbered list of two
    lines, «اول» and «دوم» went into the numbers. A label counts only right
    before the first word of a numbered line, one label per line: a number
    said elsewhere («سه میلیون») that went is a lost word.
    """
    firsts: list[str] = []
    for line in result.split("\n"):
        mark = _NUMBERED_LINE.match(line)
        words = _norm_word_spans(line[mark.end() - 1 :]) if mark else []
        if words:
            firsts.append(words[0][0])
    if len(firsts) < 2:
        return set()
    gone = set(dropped)
    labels = _BARE_ORDINALS | _LIST_NUMBER_WORDS
    found: set[int] = set()
    for i in sorted(dropped):
        if source[i] not in labels:
            continue
        after = i + 1
        while after in gone:
            after += 1
        if after < len(source) and source[after] in firsts:
            firsts.remove(source[after])
            found.add(i)
    return found


def _analyze_cleanup_diff(
    source: list[str],
    output: list[str],
    result: str,
    out_spans: list[tuple[str, int, int]],
    joined_before: list[bool],
) -> tuple[list[int], set[int], set[int], list[tuple[str, int, int, int, int]]]:
    opcodes = difflib.SequenceMatcher(
        None, source, output, autojunk=False
    ).get_opcodes()
    has_equal = any(tag == "equal" for tag, *_ in opcodes)
    dropped: list[int] = []
    format_cmd_indices: set[int] = set()
    del_dropped: set[int] = set()
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "delete":
            span = list(range(i1, i2))
            dropped.extend(span)
            del_dropped.update(span)
            gap = _gap(result, out_spans, j1, j2)
            format_cmd_indices.update(_layout_command_indices(source, set(span), gap))
        elif (
            tag == "replace"
            and "".join(source[i1:i2]) != "".join(output[j1:j2])
            and i2 - i1 > j2 - j1
            # Spelled letters or a spoken number written as the prompt asks is
            # no drop: «ای پی آی» → «API», «بیست و پنج» → «۲۵» (same value).
            and not _same_in_other_script(source[i1:i2], output[j1:j2])
            and not _split_foreign_word_joined(source[i1:i2], output[j1:j2])
        ):
            # More words went than came: count the stretch as dropped.
            span = list(range(i1, i2))
            dropped.extend(span)
            if has_equal:
                del_dropped.update(span)
            gap = _gap(result, out_spans, j1, j2)
            format_cmd_indices.update(_layout_command_indices(source, set(span), gap))
    del_cmd_indices = _delete_command_indices(source, del_dropped, joined_before)
    et_indices = _emoji_title_command_indices(source, set(dropped), result)
    et_indices |= _list_label_indices(source, dropped, result)
    return (
        dropped,
        format_cmd_indices | del_cmd_indices | et_indices,
        del_cmd_indices | et_indices,
        opcodes,
    )


_REPEAT_MAX = 6


def _repeated_indices(source: list[str], dropped: list[int]) -> set[int]:
    """
    Return the dropped words that only repeat a neighbour.

    «من من» or «می‌خواستم بگم، می‌خواستم بگم».
    Removing a stutter or a restarted phrase is the plain cleanup the person
    asked for, not a lost word. A stretch of up to _REPEAT_MAX words counts
    when the same words stand right before or right after it; a hesitation
    sound between the two copies («we should uh we should») does not part them.
    """
    gone = set(dropped)
    kept = [i for i, word in enumerate(source) if not _is_filler(word)]
    words = [source[i] for i in kept]
    found: set[int] = set()
    n = len(words)
    for size in range(1, _REPEAT_MAX + 1):
        for start in range(n - 2 * size + 1):
            first = range(start, start + size)
            second = range(start + size, start + 2 * size)
            if words[first.start : first.stop] != words[second.start : second.stop]:
                continue
            for copy in (first, second):
                if all(kept[k] in gone for k in copy):
                    found.update(kept[k] for k in copy)
                    break
    return found


def _runs(indices: list[int], skip: set[int]) -> list[list[int]]:
    """Split sorted ``indices`` into stretches parted only by ``skip`` words."""
    runs: list[list[int]] = []
    for i in indices:
        last = runs[-1][-1] if runs else None
        if last is not None and all(k in skip for k in range(last + 1, i)):
            runs[-1].append(i)
        else:
            runs.append([i])
    return runs


def _mixed_order_changed(text: str, result: str) -> bool:
    """Reject a permutation of intact English words in mixed dictation."""
    if not _PERSIAN_LETTER.search(text):
        return False
    before = re.findall(r"[a-z]+", text.lower())
    if len(before) < 2:
        return False
    after = re.findall(r"[a-z]+", result.lower())
    return before != after and sorted(before) == sorted(after)


def short_cleanup_ok(text: str, result: str) -> bool:
    """
    Check that a cleanup of a short text dropped no real word without a cue.

    Under MIN_CHECKED_WORDS the word count cannot tell a dropped «آها» or a
    «شنبه نه، یکشنبه بیا» turned into «یکشنبه بیا». The only words that may
    go are fillers, repeated words, executed spoken layout commands (when a
    newline appears at that exact gap in the output), executed spoken delete
    commands, and stretches that each read as a self-correction or a statement
    taken back (a cue such as «ببخشید»/«منظورم»/«نه نه»/«دوباره میگم»/«ولش کن»,
    a restart, or the same slot said again). A long text is left to
    kept_enough_words.
    """
    if _mixed_order_changed(text, result):
        return False
    source, joined_before = _norm_words_with_zwnj(text)
    if len(source) >= MIN_CHECKED_WORDS:
        return True
    out_spans = _norm_word_spans(result)
    output = [w for w, _, _ in out_spans]
    dropped, cmd_indices, _, opcodes = _analyze_cleanup_diff(
        source, output, result, out_spans, joined_before
    )
    if dropped and output and not any(tag == "equal" for tag, *_ in opcodes):
        return False
    repeats = _repeated_indices(source, dropped)
    free = {
        i
        for i in range(len(source))
        if _is_filler(source[i]) or i in cmd_indices or i in repeats
    }
    real = sorted(i for i in dropped if i not in free)
    # Every dropped stretch must read as taken back by the speaker.
    return all(
        _correction_cue(source, run[0], run[-1]) for run in _runs(real, free)
    )


_LIST_LINE = re.compile(r"^([ \t]*)([0-9\u06f0-\u06f9]{1,2})([.)])(?=[ \t]+\S)")
_PERSIAN_LETTER = re.compile(r"[\u0621-\u064a\u067e-\u06cc]")
_TO_PERSIAN_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")


def tidy_layout(result: str) -> str:
    """
    Return a cleanup answer with its layout made regular; no word changes.

    Spaces at line ends go (a model's markdown line break). The numbers of
    list lines are written in the script of the text: Persian digits in a
    text with Persian letters, "1." in one without.
    """
    persian = _PERSIAN_LETTER.search(result) is not None
    lines = []
    for line in result.strip().split("\n"):
        line = line.rstrip()
        mark = _LIST_LINE.match(line)
        if mark:
            digits = mark.group(2).translate(_DIGITS)
            if persian:
                digits = digits.translate(_TO_PERSIAN_DIGITS)
            line = f"{mark.group(1)}{digits}{line[mark.end(2) :]}"
        lines.append(line)
    return "\n".join(lines)


# A cleanup writes the person's words: a few new ones are repairs of misheard
# words, many are the model talking (an answer, a note, its reasoning).
MAX_NEW_WORDS = 4
MAX_NEW_SHARE = 0.3
# Whatever the length: the correct answers to the lab's 149 cases write at
# most 3 new words (3% of a long text); the one with 15 had turned spoken
# Persian into formal Persian.
MAX_NEW_WORDS_LONG = 12
MAX_NEW_SHARE_LONG = 0.06


def _plain_tokens(text: str) -> list[list[str]]:
    """Return each written word of ``text`` as its half-space parts, normalised."""
    text = _DIACRITICS_RE.sub("", text)
    text = text.replace("\u064a", "\u06cc").replace("\u0643", "\u06a9").lower()
    text = _NON_WORD_ZWNJ_RE.sub(" ", text.translate(_DIGITS))
    tokens = (token.split("\u200c") for token in text.split())
    words = ([part for part in parts if part] for parts in tokens)
    return [parts for parts in words if parts]


# Endings the recogniser writes joined and a cleanup parts with a half-space.
_SUFFIXES = ("ها", "های", "هایی", "ی", "ه", "م", "ت", "ش", "مون", "تون", "شون")  # ruff: ignore[ambiguous-unicode-character-string] -- Persian endings


# The sound of a letter, for a word said in English and heard in Persian
# letters («ریکوئست» = "request"). Vowels, «و» and "v"/"w" carry no sound here:
# Persian writes them or not, and «و» is "o", "u" or "v".
_PERSIAN_SOUNDS = {
    "ب": "b", "پ": "p", "ت": "t", "ط": "t", "ث": "s", "س": "s", "ص": "s",
    "ز": "s", "ذ": "s", "ض": "s", "ظ": "s", "ج": "g", "گ": "g", "ژ": "g",
    "چ": "C", "ح": "h", "ه": "h", "خ": "X", "د": "d", "ر": "r", "ش": "S",  # ruff: ignore[ambiguous-unicode-character-string] -- Persian letters
    "ف": "f", "ک": "k", "ق": "k", "غ": "k", "ل": "l", "م": "m", "ن": "n",
}
_LATIN_PAIRS = (("ch", "C"), ("sh", "S"), ("kh", "X"), ("ph", "f"), ("ck", "k"))
_LATIN_PAIRS += (("qu", "k"), ("x", "ks"))
_LATIN_SOUNDS = {"c": "k", "q": "k", "j": "g", "z": "s"}
_SOFT_C = re.compile(r"c(?=[eiy])")
_MIN_SOUNDS = 2


def _collapsed(sounds: str) -> str:
    return "".join(a for a, b in itertools.zip_longest(sounds, sounds[1:]) if a != b)


def _persian_sounds(word: str) -> str:
    """Return the consonant sounds of a Persian-script word (a final heh is silent)."""
    word = word.removesuffix("ه")  # ruff: ignore[ambiguous-unicode-character-string]
    return _collapsed("".join(_PERSIAN_SOUNDS.get(char, "") for char in word))


def _latin_sounds(word: str) -> str:
    """Return the consonant sounds of a Latin-script word, in the same alphabet."""
    word = _SOFT_C.sub("s", word.lower())
    for pair, sound in _LATIN_PAIRS:
        word = word.replace(pair, sound)
    sounds = (_LATIN_SOUNDS.get(char, char) for char in word if char not in "aeiouyvw")
    return _collapsed("".join(sounds))


def _new_words(text: str, result: str) -> int:
    """
    Count the words of ``result`` that the dictation ``text`` does not hold.

    Not new: a word written apart, joined or with a half-space («می خوام» =
    «می‌خوام» = «میخوام»), a list number, and an English word the recogniser
    wrote in Persian letters, when the consonants agree («پول ریکوئست» →
    "pull request"; at least _MIN_SOUNDS of them, so «او» is no "a").
    """
    source = _plain_tokens(text)
    flat = [part for parts in source for part in parts]
    known = set(flat)
    known.update("".join(parts) for parts in source)
    known.update(a + b for a, b in itertools.pairwise(flat))
    heard = {_persian_sounds(word) for word in known if not word.isascii()}
    new = 0
    for parts in _plain_tokens(result):
        whole = "".join(parts)
        if whole.isdigit() or whole in known or all(part in known for part in parts):
            continue
        if any(
            whole.endswith(end) and whole[: -len(end)] in known for end in _SUFFIXES
        ):
            continue  # a joined plural written with a half-space
        if len(parts) > 1 and (parts[0] in {"می", "نمی"} or parts[-1] in _SUFFIXES):
            joined = [p for p in parts if p not in {"می", "نمی"} | set(_SUFFIXES)]
            if any("".join(joined) in word for word in known):
                continue  # a joined verb prefix written with a half-space
        if whole.isascii() and whole.isalpha():
            sounds = _latin_sounds(whole)
            if len(sounds) >= _MIN_SOUNDS and sounds in heard:
                continue  # the same word in its own script
        new += 1
    return new


def added_too_much(text: str, result: str) -> bool:
    """
    Check whether a plain cleanup wrote text the person did not say.

    More than MAX_NEW_WORDS new words (``_new_words``) and more than
    MAX_NEW_SHARE of the dictation's word count is not a cleanup; nor is
    more than MAX_NEW_WORDS_LONG of them in a text of any length (a text of
    hundreds of words has MAX_NEW_SHARE_LONG of its words instead).
    """
    new = _new_words(text, result)
    words = _word_count(text)
    if new > max(MAX_NEW_WORDS_LONG, MAX_NEW_SHARE_LONG * words):
        return True
    return new > MAX_NEW_WORDS and new > MAX_NEW_SHARE * words


# Number words that are also plain words («نه» no, «یه»/«یک» a): not judged.
_UNSURE_NUMBER_WORDS = frozenset({"نه", "یه", "یک"})
_ENGLISH_NUMBERS = {
    word: value
    for value, word in enumerate((
        *("zero", "one", "two", "three", "four", "five", "six", "seven"),
        *("eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen"),
        *("fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"),
    ))
} | {
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000,
}
_DIGIT_GROUP = re.compile(r"(?<=\d)[,\u066c](?=\d{3}(?!\d))")


def _number_tokens(text: str) -> list[list[str]]:
    """Return the words of ``text`` (see _plain_tokens), "3,000" as one number."""
    return _plain_tokens(_DIGIT_GROUP.sub("", text.translate(_DIGITS)))


def _run_values(run: list[str]) -> set[int]:
    """Return every value a stretch of number words can stand for, whole or in part."""
    values: set[int] = set()
    for i in range(len(run)):
        for j in range(i + 1, len(run) + 1):
            value = _spoken_number(run[i:j])
            if value is not None:
                values.add(value)
    return values


def _number_runs(words: list[str]) -> list[list[str]]:
    """Return the stretches of number words in ``words`` («بیست و پنج هزار»)."""
    runs: list[list[str]] = []
    run: list[str] = []
    for word in [*words, ""]:
        if word in _NUMBER_WORDS or word in _SCALES or (word == "و" and run):
            run.append(word)
            continue
        while run and run[-1] == "و":
            run.pop()
        if run:
            runs.append(run)
        run = []
    return runs


def _said_numbers(text: str) -> set[int]:
    """Return every number value the dictation holds, as digits or words."""
    tokens = _number_tokens(text)
    words = [part for parts in tokens for part in parts]
    values = {int(word) for word in words if word.isdigit()}
    values.update(_ENGLISH_NUMBERS[word] for word in words if word in _ENGLISH_NUMBERS)
    for run in _number_runs(words):
        values |= _run_values(run)
    for word in words:
        # «پنجشنبه»، «دوتا»: a cleanup may part them with a half-space.
        values.update(
            value
            for number, value in _NUMBER_WORDS.items()
            if len(word) > len(number) and word.startswith(number)
        )
    return values


def invented_number(text: str, result: str) -> bool:
    """
    Check whether a cleanup wrote a number the person did not say.

    A number in the answer, in digits or as a word of its own, must have its
    value in the dictation (digits or words, alone or as part of a longer
    number); the numbers of list lines are layout. A correction keeps a
    value that was said («سه، نه ببخشید چهار» → «چهار»), so it passes. A
    wrong time, price or count is the costliest mistake a cleanup can make.
    """
    said = _said_numbers(text)
    lines = (_LIST_LINE.sub(r"\1", line) for line in result.split("\n"))
    # A word joined to another by a half-space («پنج‌شنبه») is not a number.
    tokens = _number_tokens("\n".join(lines))
    words = [parts[0] if len(parts) == 1 else "" for parts in tokens]
    if any(word.isdigit() and int(word) not in said for word in words):
        return True
    for run in _number_runs(words):
        if _spoken_number(run) in said:
            continue
        for word in run:
            if word in _UNSURE_NUMBER_WORDS:
                continue
            value = _NUMBER_WORDS.get(word, _SCALES.get(word))
            if value is not None and value not in said:
                return True
    return False


def output_failure(style: str | None, text: str, task: PrompticTask) -> str | None:
    """
    Return why a finished answer must not reach the person, or None.

    A stop for length is a cut answer for cleanup and every rewrite. A plain
    cleanup must also keep the words; a rewrite must be of the asked kind.
    """
    result = task.result or ""
    meta = getattr(task, "provider_meta", None)
    finish = str(meta.get("finish_reason") or "") if isinstance(meta, dict) else ""
    if finish.lower() in LENGTH_STOPS:
        reason = CLEANUP_CUT
    elif style is None and not kept_enough_words(text, result):
        reason = CLEANUP_SHORT
    elif style is None and not short_cleanup_ok(text, result):
        reason = CLEANUP_DROPPED
    elif style is None and (
        added_too_much(text, result) or invented_number(text, result)
    ):
        reason = CLEANUP_ADDED
    elif not rewrite_output_ok(style, text, result):
        reason = REWRITE_FAILED
    else:
        return None
    logger.warning(
        "dictation.cleanup_rejected task=%s reason=%s style=%s finish=%s "
        "words_in=%d words_out=%d",
        task.uid,
        reason,
        style,
        finish,
        _word_count(text),
        _word_count(result),
    )
    return REWRITE_FAILED if style else reason


def part_failure(part: str, result: str, meta: dict[str, object]) -> str | None:
    """Return why one cleaned part of a keyboard cleanup must stay raw, or None."""
    finish = str(meta.get("finish_reason") or "").lower()
    if not result:
        return "empty"
    if finish in LENGTH_STOPS:
        return CLEANUP_CUT
    if not kept_enough_words(part, result):
        return CLEANUP_SHORT
    if not short_cleanup_ok(part, result):
        return CLEANUP_DROPPED
    if added_too_much(part, result) or invented_number(part, result):
        return CLEANUP_ADDED
    return None


async def get_vocabulary_terms(*, tenant_id: str, user_id: str) -> list[str]:
    """Return the user's personal terms, or an empty list."""
    doc = await DictationVocabulary.find_one({
        "tenant_id": tenant_id,
        "user_id": user_id,
        "is_deleted": False,
    })
    return list(doc.terms) if doc else []


async def set_vocabulary_terms(
    *, tenant_id: str, user_id: str, terms: list[str]
) -> DictationVocabulary:
    """Create or replace the user's personal vocabulary."""
    terms = normalize_terms(terms)
    doc = await DictationVocabulary.find_one({
        "tenant_id": tenant_id,
        "user_id": user_id,
        "is_deleted": False,
    })
    if doc is None:
        return await DictationVocabulary.create_item({
            "tenant_id": tenant_id,
            "user_id": user_id,
            "terms": terms,
        })
    return await DictationVocabulary.update_item(doc, {"terms": terms})


async def _keyboard_sync_doc(
    *, tenant_id: str, user_id: str
) -> DictationKeyboardSync | None:
    return await DictationKeyboardSync.find_one({
        "tenant_id": tenant_id,
        "user_id": user_id,
        "is_deleted": False,
    })


async def get_keyboard_sync(
    *, tenant_id: str, user_id: str
) -> DictationKeyboardSync | None:
    """Return the user's synced keyboard settings, if any were saved."""
    return await _keyboard_sync_doc(tenant_id=tenant_id, user_id=user_id)


class KeyboardSyncConflictError(Exception):
    """The account copy changed since the client read it (``base_version``)."""

    def __init__(self, version: int) -> None:
        """Keep the account's current version for the 409 answer."""
        super().__init__(version)
        self.version = version


async def set_keyboard_sync(
    *,
    tenant_id: str,
    user_id: str,
    changes: dict[str, object],
    base_version: int | None = None,
) -> DictationKeyboardSync:
    """
    Store the fields in ``changes``; the others keep their saved value.

    Every stored write adds one to ``version``, in one conditional update:
    with ``base_version`` the write happens only if the account is still at
    that version, so two writers cannot both pass the check. The write does
    not go through ``update_item``/``create_item``, so no audit row ever
    holds pin text.
    """
    if "voice_print" in changes and changes["voice_print"] is None:
        changes = {**changes, "voice_model": None}
    owner = {"tenant_id": tenant_id, "user_id": user_id, "is_deleted": False}
    doc = await DictationKeyboardSync.find_one(owner)
    if doc is None:
        if base_version not in (None, 0):
            raise KeyboardSyncConflictError(0)
        try:
            return await DictationKeyboardSync(
                tenant_id=tenant_id, user_id=user_id, **changes, version=1
            ).insert()
        except DuplicateKeyError as exc:
            # Another first write for this user landed in between.
            raise KeyboardSyncConflictError(1) from exc
    match = owner if base_version is None else {**owner, "version": base_version}
    updated = await DictationKeyboardSync.find_one(match).update(
        {
            "$set": {**changes, "updated_at": datetime.now(UTC)},
            "$inc": {"version": 1},
        },
        response_type=UpdateResponse.NEW_DOCUMENT,
    )
    if updated is None:
        current = await DictationKeyboardSync.find_one(owner)
        raise KeyboardSyncConflictError(current.version if current else 0)
    return updated


async def delete_keyboard_sync(*, tenant_id: str, user_id: str) -> None:
    """
    Remove the pins from the account; voice print and settings are left.

    The version goes back to 0, so a phone that synced before sees a lower
    version, forgets what it synced and offers its own pins again only if
    its switches are still on.
    """
    await DictationKeyboardSync.find_one({
        "tenant_id": tenant_id,
        "user_id": user_id,
        "is_deleted": False,
    }).update({
        "$set": {
            "clip_pins": [],
            "emoji_pins": [],
            "version": 0,
            "updated_at": datetime.now(UTC),
        }
    })


async def save_keyboard_device(
    *, tenant_id: str, user_id: str, report: DeviceReport
) -> None:
    """Keep the latest report of this installation and when each version came."""
    owner = {"tenant_id": tenant_id, "user_id": user_id}
    now = datetime.now(UTC)
    seen = {"version": report.version, "at": now.isoformat(timespec="seconds")}
    doc = await KeyboardDevice.find_one({**owner, "install_id": report.install_id})
    if doc is None:
        installs = await KeyboardDevice.find(owner).sort("+updated_at").to_list()
        for old in installs[: max(0, len(installs) - MAX_DEVICE_INSTALLS + 1)]:
            await old.delete()
        with contextlib.suppress(DuplicateKeyError):
            await KeyboardDevice(
                **owner, **report.model_dump(), versions=[seen]
            ).insert()
        return
    versions = doc.versions
    if doc.version != report.version:
        versions = [*versions, seen][-MAX_DEVICE_VERSIONS:]
    await doc.set({**report.model_dump(), "versions": versions, "updated_at": now})


def merge_context_terms(context: object, terms: list[str]) -> object:
    """Merge vocabulary terms into a Soniox ``context`` object."""
    if not terms:
        return context
    if isinstance(context, str):
        context = {"text": context}
    merged: dict[str, Any] = dict(context) if isinstance(context, dict) else {}
    existing = merged.get("terms")
    base = [str(t) for t in existing] if isinstance(existing, list) else []
    merged["terms"] = normalize_terms([*base, *terms])
    return merged


@contextlib.contextmanager
def _covered(covered: bool) -> Iterator[None]:
    """Inside, the prompts are paid by the keyboard plan when [covered]."""
    if not covered:
        yield
        return
    with promptic_services.plan_paid():
        yield


async def _whole_text_cleanup(
    task: PrompticTask, chars: int, covered: bool = False
) -> bool:
    """
    Run a plain cleanup as 0.1.183 did (apps without ``cleanup: true``).

    One call over the whole text with the prompt's own caps (``waiting``);
    not back within CLEANUP_WAIT_S, the task fails with CLEANUP_TIMEOUT and
    the route gives the raw text. Return False then.
    """
    try:
        with promptic_services.waiting(), _covered(covered):
            await asyncio.wait_for(
                promptic_services.process_promptic(task, sync=True), CLEANUP_WAIT_S
            )
    except TimeoutError:
        # The charge follows the answer and is shielded with its ledger row,
        # so a charge that did land is on the ledger; the failed task gets it
        # back (utils/billing/refunds.py: after_final or the sweep).
        logger.warning(
            "dictation.cleanup_timeout task=%s chars=%d wait_s=%.1f",
            task.uid,
            chars,
            CLEANUP_WAIT_S,
        )
        await task.update_and_emit(
            result=None, error=CLEANUP_TIMEOUT, task_status=TaskStatusEnum.error
        )
        return False
    return True


async def _tidy_result(task: PrompticTask) -> None:
    """Store a finished whole-text cleanup with its layout made regular."""
    if task.task_status != TaskStatusEnum.completed or not task.result:
        return
    tidied = tidy_layout(task.result)
    if tidied != task.result:
        await task.update_and_emit(result=tidied)


# The parts path waits this long for the quota check after the cleanup.
QUOTA_WAIT_S = 0.5
# Charges of keyboard cleanups still being written (kept so they are not
# collected; the answer does not wait for them).
_CHARGES: set[asyncio.Task] = set()


async def _keyboard_cleanup(task: PrompticTask, text: str, terms: list[str]) -> None:
    """
    Run a plain keyboard cleanup within the 3 s target (fast_cleanup).

    The quota check runs beside the model calls. The parts that came back
    clean are charged after the answer, in the background, shielded with
    their ledger row. With no part cleaned the task fails (CLEANUP_TIMEOUT)
    and the route gives the raw text back.
    """
    estimated = finance.estimate_text_cost(
        model=fast_cleanup.KEYBOARD_PRICE_MODEL,
        usage={"total_tokens": len(text) // 2 + 1500},
    )
    quota_job = asyncio.create_task(
        finance.check_quota(
            task.user_id,
            estimated,
            raise_exception=False,
            workspace_id=task.workspace_id,
        )
    )
    try:
        outcome = await fast_cleanup.clean_text(str(task.user_id), text, terms)
    except Exception:
        # Never a 500 for the keyboard: the route gives the raw text.
        logger.exception("dictation.cleanup_parts failed task=%s", task.uid)
        quota_job.cancel()
        await task.update_and_emit(
            result=None, error=CLEANUP_TIMEOUT, task_status=TaskStatusEnum.error
        )
        return
    try:
        # A slow Finance must not hold the keyboard past its 3 s.
        quota = await asyncio.wait_for(quota_job, QUOTA_WAIT_S)
    except Exception:
        logger.warning("dictation.cleanup quota check slow or failed task=%s", task.uid)
        quota = estimated
    used = [part.meta for part in outcome.parts if part.text is not None]
    meta: dict[str, object] = {
        "chunk_mode": "keyboard_parts",
        "chunks": used,
        "parts": outcome.total,
        "cleaned_parts": outcome.cleaned,
        "precleaned_parts": outcome.precleaned,
        "part_reasons": [part.reason for part in outcome.parts if part.reason],
    }
    logger.info(
        "dictation.cleanup_parts task=%s chars=%d parts=%d cleaned=%d precleaned=%d "
        "reasons=%s",
        task.uid,
        len(text),
        outcome.total,
        outcome.cleaned,
        outcome.precleaned,
        ",".join(str(r) for r in meta["part_reasons"]) or "-",
    )
    if quota < estimated:
        await task.update_and_emit(
            error="insufficient_quota", task_status=TaskStatusEnum.error
        )
        return
    if not outcome.cleaned:
        # Nothing is charged (only cleaned parts are); the route gives the raw text.
        await task.update_and_emit(
            result=None,
            provider_meta=meta,
            error=_raw_reason(outcome),
            task_status=TaskStatusEnum.error,
        )
        return
    await task.update_and_emit(
        result=outcome.text, provider_meta=meta, task_status=TaskStatusEnum.completed
    )
    amount = sum(promptic_services._cost_for(m) for m in used)
    if amount > 0:
        job = asyncio.create_task(_charge(task, amount, meta))
        _CHARGES.add(job)
        job.add_done_callback(_CHARGES.discard)


def _raw_reason(outcome: fast_cleanup.Outcome) -> str:
    """Name why no part came back clean: a rejected answer, else too late."""
    for name in (CLEANUP_CUT, CLEANUP_SHORT, CLEANUP_DROPPED, CLEANUP_ADDED):
        if any(name in str(part.reason) for part in outcome.parts):
            return name
    return CLEANUP_TIMEOUT


async def _charge(task: PrompticTask, amount: float, meta: dict[str, object]) -> None:
    """Charge a finished keyboard cleanup; shielded so its ledger row is written."""
    try:
        metered = await asyncio.shield(
            finance.meter_cost(
                task.user_id,
                amount,
                meta_data={
                    "service": "promptic",
                    "prompt": task.prompt_name,
                    "provider_meta": meta,
                    "task_uid": task.uid,
                },
                workspace_id=task.workspace_id,
            )
        )
    except Exception:
        logger.exception("Failed to meter keyboard cleanup for task %s", task.uid)
        return
    await task.update_and_emit(
        usage_amount=float(metered.amount) if metered else amount,
        usage_id=metered.uid if metered else None,
    )


async def cleanup_dictation(
    *,
    text: str,
    tenant_id: str,
    user_id: str,
    workspace_id: str | None,
    transcribe_task_uid: str | None = None,
    mode: str = "speed",
    style: str | None = None,
    tone_profile: str | None = None,
    target_language: str | None = None,
    tidy: bool = False,
    write_kind: str | None = None,
) -> PrompticTask:
    """
    Run the ``cleanup`` prompt synchronously with the user's vocabulary.

    With ``style`` the ``keyboard_rewrite`` prompt runs instead (tone,
    register, English or bullets for the keyboard's «میرزا» row). Style
    ``own`` adds ``tone_profile``: the person's habits as descriptor keys.
    """
    # Only plain dictation cleanup strips ASR markers. Rewrites accept typed text.
    cleaned_input = text
    if style is None and not tidy:
        without_marker = re.sub(END_MARKER, "", text)
        cleaned_input = without_marker.strip() or text

    terms = await get_vocabulary_terms(tenant_id=tenant_id, user_id=user_id)
    input_variables: dict[str, object] = {
        "content": cleaned_input,
        # PromptEngine stringifies lists as JSON, so pass a ready bullet list.
        "terms": "\n".join(f"- {term}" for term in terms),
        "language": "Persian",
    }
    meta_data: dict[str, object] = {
        "source": "dictation",
        "client": "qalam",
        "mode": mode,
        "transcribe_task_uid": transcribe_task_uid,
    }
    prompt_name = "cleanup_accuracy" if mode == "accuracy" else CLEANUP_PROMPT
    # «مرتب کن» on written text (no dictation task): its own layout-first prompt.
    if tidy and not style:
        prompt_name = TIDY_PROMPT
    key_parts = f"{prompt_name}:{user_id}:{mode}:{text}:{','.join(terms)}"
    # The keyboard's AI edits of written text are included in the keyboard plan
    # (the free week too): with seconds left they cost no coins (owner, 20 Dec
    # 2026). Only this server sets the flag; a failed check never makes it free.
    covered = (bool(style) or tidy) and await plan_covers(user_id, workspace_id)
    if style:
        prompt_name = REWRITE_PROMPT
        input_variables["style"] = style
        meta_data["style"] = style
        key_parts = f"{REWRITE_PROMPT}:{style}:{key_parts}"
    found: list[dict] = []
    if write_kind == quotes.QUOTE_KIND:
        # Real sources first; the model only picks from them (apps/dictation/quotes.py).
        found = quotes.trusted(
            (await run_search(quotes.search_query(cleaned_input))).results
        )
        input_variables["style"] = "quote"
        input_variables["sources"] = quotes.sources_text(found) or "(no results)"
        key_parts = f"{write_kind}:{key_parts}"
    elif write_kind:
        input_variables["kind"] = WRITE_KINDS[write_kind]
        key_parts = f"{write_kind}:{key_parts}"
    if target_language:
        input_variables["target"] = TARGET_LANGUAGES[target_language]
        key_parts = f"{target_language}:{key_parts}"
    if tone_profile:
        input_variables["tone"] = tone_lines(tone_profile)
        key_parts = f"{tone_profile}:{key_parts}"
    idempotency_key = hashlib.sha256(key_parts.encode()).hexdigest()

    task = await PrompticTask.create_item({
        "prompt_name": prompt_name,
        "input_variables": input_variables,
        "idempotency_key": idempotency_key,
        "tenant_id": tenant_id,
        "user_id": user_id,
        "workspace_id": workspace_id,
        "meta_data": meta_data,
    })
    task.task_status = TaskStatusEnum.processing
    if prompt_name == CLEANUP_PROMPT and not style:
        if fast_cleanup.wants_parts(transcribe_task_uid):
            await _keyboard_cleanup(task, cleaned_input, terms)
            return task
        if not await _whole_text_cleanup(task, len(cleaned_input), covered):
            return task
        await _tidy_result(task)
    else:
        with _covered(covered):
            await promptic_services.process_promptic(task, sync=True)
    if (
        write_kind == quotes.QUOTE_KIND
        and task.task_status == TaskStatusEnum.completed
        and task.result
        and not quotes.already_built(text, task.result)
    ):
        built = quotes.build(text, task.result, found)
        if built is None:
            logger.warning(
                "dictation.quote_refused task=%s sources=%d", task.uid, len(found)
            )
            await task.update_and_emit(
                result=None, error=REWRITE_FAILED, task_status=TaskStatusEnum.error
            )
        else:
            await task.update_and_emit(result=built)
    if task.task_status == TaskStatusEnum.completed and task.result:
        failure = output_failure(style, text, task)
        if failure:
            # A failed task, not a finished one: ending in "error" gives the
            # charge back (utils/billing/refunds.py), as for any failed cleanup.
            await task.update_and_emit(
                result=None, error=failure, task_status=TaskStatusEnum.error
            )
    return task


TITLE_PROMPT = "file_title"
# The app already shows its own quick title; past this, keep that one.
TITLE_TIMEOUT_SECONDS = 8.0
MAX_TITLE_WORDS = 8
MAX_TITLE_CHARS = 80
_TITLE_QUOTES = "\"'«»“”‘’`"  # ruff: ignore[ambiguous-unicode-character-string] -- the curly quotes are the point
_TITLE_LABEL = re.compile(r"^(?:title|عنوان)\s*[:：]\s*", re.IGNORECASE)  # ruff: ignore[ambiguous-unicode-character-string]


def clean_title(raw: str | None) -> str | None:
    """One short line from a model answer: no label, quotes, heading mark or end dot."""
    line = next((item for item in (raw or "").splitlines() if item.strip()), "")
    line = _TITLE_LABEL.sub("", line.strip())
    line = line.strip().lstrip("#").strip(_TITLE_QUOTES + " .،,:;؛!؟?-")
    words = line.split()
    if not words:
        return None
    return " ".join(words[:MAX_TITLE_WORDS])[:MAX_TITLE_CHARS].strip() or None


async def file_title(
    *,
    text: str,
    tenant_id: str,
    user_id: str,
    workspace_id: str | None,
) -> str | None:
    """
    Return a short topical title for a file's text, in the text's language.

    ``None`` when the model fails, is out of credit or is slow: the caller
    keeps its own title, so a title never blocks or fails a file.
    """
    content = text.strip()[:MAX_TITLE_INPUT_CHARS]
    if not content:
        return None
    try:
        task = await PrompticTask.create_item({
            "prompt_name": TITLE_PROMPT,
            "input_variables": {"content": content, "language": "auto"},
            "idempotency_key": hashlib.sha256(
                f"{TITLE_PROMPT}:{user_id}:{content}".encode()
            ).hexdigest(),
            "tenant_id": tenant_id,
            "user_id": user_id,
            "workspace_id": workspace_id,
            "meta_data": {"source": "file_title", "client": "qalam"},
        })
    except Exception:
        logger.exception("file_title: could not create the task")
        return None
    task.task_status = TaskStatusEnum.processing
    try:
        await asyncio.wait_for(
            promptic_services.process_promptic(task, sync=True),
            timeout=TITLE_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        logger.warning("file_title %s timed out; the app keeps its title", task.uid)
        # Cancelled mid-run, the task was never saved again: record why it ended.
        task.task_status = TaskStatusEnum.error
        task.error = "title_timeout"
        try:
            await task.save()
        except Exception:
            logger.exception("file_title %s: could not record the timeout", task.uid)
        return None
    if task.task_status != TaskStatusEnum.completed:
        logger.warning("file_title %s failed: %s", task.uid, task.error)
        return None
    return clean_title(task.result)


async def record_feedback(
    *,
    uid: str,
    tenant_id: str,
    user_id: str,
    rating: str,
    note: str | None,
) -> PrompticTask:
    """Attach a good/bad rating to a dictation cleanup task."""
    task = await PrompticTask.get_item(uid, tenant_id=tenant_id, user_id=user_id)
    if task is None or (task.meta_data or {}).get("source") != "dictation":
        raise NotFoundError()
    meta = dict(task.meta_data or {})
    meta["feedback"] = {
        "rating": rating,
        "note": note,
        "at": datetime.now(UTC).isoformat(),
    }
    task.meta_data = meta
    await task.save()
    logger.info("dictation.feedback task=%s rating=%s", uid, rating)
    return task
