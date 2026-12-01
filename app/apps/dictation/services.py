"""Mirza Qalam dictation services: vocabulary, cleanup, and feedback."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from datetime import UTC, datetime
from typing import Any

from fastapi_mongo_base.errors import NotFoundError
from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.language.promptic import services as promptic_services
from apps.language.promptic.models import PrompticTask

from .models import DictationVocabulary
from .schemas import MAX_TITLE_INPUT_CHARS, normalize_terms

logger = logging.getLogger(__name__)

CLEANUP_PROMPT = "cleanup"
REWRITE_PROMPT = "keyboard_rewrite"
REWRITE_FAILED = "rewrite_failed"
CLEANUP_CUT = "cleanup_cut"
CLEANUP_SHORT = "cleanup_short"
CLEANUP_TIMEOUT = "cleanup_timeout"
# The person waits for a plain cleanup after the stop tap (owner 2026-12-01:
# «خیلی خیلی سریع»). Past this, they get their raw text back at once.
CLEANUP_WAIT_S = 10.0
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
        without_marker = re.sub(r'(?i)\b(?:end|<end>|\[end\])\b[.\s]*$', '', text)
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
        try:
            await asyncio.wait_for(
                promptic_services.process_promptic(task, sync=True), CLEANUP_WAIT_S
            )
        except TimeoutError:
            # Nothing was charged yet (the charge follows the answer); a failed
            # task gives back any charge that did land (utils/billing/refunds.py).
            logger.warning(
                "dictation.cleanup_timeout task=%s chars=%d wait_s=%.1f",
                task.uid,
                len(cleaned_input),
                CLEANUP_WAIT_S,
            )
            await task.update_and_emit(
                result=None, error=CLEANUP_TIMEOUT, task_status=TaskStatusEnum.error
            )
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
