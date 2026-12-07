"""Mirza Qalam dictation services: vocabulary, cleanup, and feedback."""

from __future__ import annotations

import asyncio
import difflib
import hashlib
import itertools
import logging
import re
from datetime import UTC, datetime
from typing import Any

from fastapi_mongo_base.errors import NotFoundError
from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.language.promptic import services as promptic_services
from apps.language.promptic.models import PrompticTask
from utils.billing import finance

from . import fast_cleanup
from .models import DictationVocabulary
from .schemas import MAX_TITLE_INPUT_CHARS, normalize_terms

logger = logging.getLogger(__name__)

CLEANUP_PROMPT = "cleanup"
REWRITE_PROMPT = "keyboard_rewrite"
REWRITE_FAILED = "rewrite_failed"
CLEANUP_CUT = "cleanup_cut"
CLEANUP_SHORT = "cleanup_short"
CLEANUP_TIMEOUT = "cleanup_timeout"
CLEANUP_DROPPED = "cleanup_dropped"
# Apps without ``cleanup: true`` (0.1.183 path): past this the person gets
# their raw text back at once (owner 2026-12-01: «خیلی خیلی سریع»).
CLEANUP_WAIT_S = 10.0
# A keyboard cleanup that ended with one of these gives the raw text back
# (200, cleaned=false), never an error.
RAW_TEXT_ERRORS = frozenset({
    CLEANUP_TIMEOUT,
    CLEANUP_CUT,
    CLEANUP_SHORT,
    CLEANUP_DROPPED,
})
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


def kept_enough_words(text: str, result: str) -> bool:
    """Check that a cleanup kept at least 60% of the words of a long text."""
    words = _word_count(text)
    return words < MIN_CHECKED_WORDS or _word_count(result) >= MIN_KEPT_WORDS * words


# Words a cleanup may drop anywhere (normalised: no diacritics, no ZWNJ).
_FILLERS = frozenset({"ام", "آآ", "اوم", "اه", "خب", "ببین", "یعنی", "um", "uh"})  # ruff: ignore[ambiguous-unicode-character-string] -- Persian words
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
)


def _norm_word_spans(text: str) -> list[tuple[str, int, int]]:
    """Return normalized words of ``text`` with their (start, end) char offsets."""
    cleaned = re.sub(r"[\u064b-\u065f\u0670]", " ", text)
    cleaned = cleaned.replace("\u064a", "\u06cc").replace("\u0643", "\u06a9").lower()
    return [(m.group(0), m.start(), m.end()) for m in re.finditer(r"[^\W\u200c]+", cleaned)]


def _format_command_indices(words: list[str], dropped: set[int]) -> set[int]:
    """Return indices inside ``dropped`` covered by explicit spoken layout commands."""
    allowed: set[int] = set()
    i = 0
    n = len(words)
    while i < n:
        if i not in dropped:
            i += 1
            continue
        matched = 0
        for phrase in _FORMAT_COMMAND_PHRASES:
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


def _norm_words(text: str) -> list[str]:
    text = re.sub(r"[\u064b-\u065f\u0670]", "", text)
    text = text.replace("\u064a", "\u06cc").replace("\u0643", "\u06a9").lower()
    text = re.sub(r"[^\w\s\u200c]", " ", text)
    return [w for w in text.replace("\u200c", " ").split() if w]


def _has_phrase(run: list[str], phrases: tuple[tuple[str, ...], ...]) -> bool:
    n = len(run)
    for phrase in phrases:
        plen = len(phrase)
        for i in range(n - plen + 1):
            if tuple(run[i : i + plen]) == phrase:
                return True
    return False


def _correction_cue(words: list[str], first: int, last: int) -> bool:
    """Return True when words[first..last], dropped, reads as a self-correction."""
    run = words[first : last + 1]
    if any(w in _CUES for w in run):
        return True
    if _has_phrase(run, _CORRECTION_PHRASES):
        return True
    pairs = list(itertools.pairwise(run))
    if any(a == b == "نه" for a, b in pairs):
        return True  # «نه نه»
    if any(a == "یعنی" and b in {"نه", "منظورم"} for a, b in pairs):
        return True
    after = words[last + 1 : last + 5]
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


def _gap_has_newline(result: str, out_spans: list[tuple[str, int, int]], j1: int, j2: int) -> bool:
    """Return True when ``result`` contains a newline at the gap [j1..j2)."""
    if not out_spans:
        return "\n" in result
    start = out_spans[j1 - 1][2] if j1 > 0 else 0
    end = out_spans[j2][1] if j2 < len(out_spans) else len(result)
    return "\n" in result[start:end]


def short_cleanup_ok(text: str, result: str) -> bool:
    """
    Check that a cleanup of a short text dropped no real word without a cue.

    Under MIN_CHECKED_WORDS the word count cannot tell a dropped «آها» or a
    «شنبه نه، یکشنبه بیا» turned into «یکشنبه بیا». The only words that may
    go are fillers, executed spoken layout commands (when a newline appears at
    that exact gap in the output), and one stretch that reads as a
    self-correction (a cue such as «ببخشید»/«منظورم»/«نه نه»/«دوباره میگم», a
    restart, or the same slot said again). A long text is left to
    kept_enough_words.
    """
    source = _norm_words(text)
    if len(source) >= MIN_CHECKED_WORDS:
        return True
    out_spans = _norm_word_spans(result)
    output = [w for w, _, _ in out_spans]
    dropped: list[int] = []
    cmd_indices: set[int] = set()
    matcher = difflib.SequenceMatcher(None, source, output, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "delete":
            span = list(range(i1, i2))
            dropped.extend(span)
            if _gap_has_newline(result, out_spans, j1, j2):
                cmd_indices.update(_format_command_indices(source, set(span)))
        elif (
            tag == "replace"
            and "".join(source[i1:i2]) != "".join(output[j1:j2])
            and i2 - i1 > j2 - j1
            # Spelled letters or a spoken number written as the prompt asks is
            # no drop: «ای پی آی» → «API», «بیست و پنج» → «۲۵» (same value).
            and not _same_in_other_script(source[i1:i2], output[j1:j2])
        ):
            # More words went than came: count the stretch as dropped.
            span = list(range(i1, i2))
            dropped.extend(span)
            if _gap_has_newline(result, out_spans, j1, j2):
                cmd_indices.update(_format_command_indices(source, set(span)))
    real = [i for i in dropped if source[i] not in _FILLERS and i not in cmd_indices]
    if not real:
        return True
    first, last = min(real), max(real)
    between = [i for i in range(first, last + 1) if source[i] not in _FILLERS and i not in cmd_indices]
    if set(between) != set(real):
        return False  # real words dropped in two places
    return _correction_cue(source, first, last)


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


async def _whole_text_cleanup(task: PrompticTask, chars: int) -> bool:
    """
    Run a plain cleanup as 0.1.183 did (apps without ``cleanup: true``).

    One call over the whole text with the prompt's own caps (``waiting``);
    not back within CLEANUP_WAIT_S, the task fails with CLEANUP_TIMEOUT and
    the route gives the raw text. Return False then.
    """
    try:
        with promptic_services.waiting():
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
    for name in (CLEANUP_CUT, CLEANUP_SHORT, CLEANUP_DROPPED):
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
) -> PrompticTask:
    """
    Run the ``cleanup`` prompt synchronously with the user's vocabulary.

    With ``style`` the ``keyboard_rewrite`` prompt runs instead (tone,
    register, English or bullets for the keyboard's «میرزا» row). Style
    ``own`` adds ``tone_profile``: the person's habits as descriptor keys.
    """
    # Only plain dictation cleanup strips ASR markers. Rewrites accept typed text.
    cleaned_input = text
    if style is None:
        without_marker = re.sub(r"(?i)\b(?:end|<end>|\[end\])\b[.\s]*$", "", text)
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
    key_parts = f"{CLEANUP_PROMPT}:{user_id}:{mode}:{text}:{','.join(terms)}"
    if style:
        prompt_name = REWRITE_PROMPT
        input_variables["style"] = style
        meta_data["style"] = style
        key_parts = f"{REWRITE_PROMPT}:{style}:{key_parts}"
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
        if not await _whole_text_cleanup(task, len(cleaned_input)):
            return task
    else:
        await promptic_services.process_promptic(task, sync=True)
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
