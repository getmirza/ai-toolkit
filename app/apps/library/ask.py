"""
Ask a question of one file or of a whole library (stage C, definition rows 5 and 6).

The steps, each small and testable on its own:

1. ``gather``: the files the question may use. A whole library uses only files
   whose text is ready; the rest are named in ``skipped`` with the reason,
   never silently dropped (definition rule 3). One file can also come from the
   phone (its text is not in the account yet).
2. ``passages``: every text cut into short numbered pieces that keep their file
   and their moment (seconds into the recording), so an answer can point there.
3. ``rank``: the pieces that share the most words with the question (BM25 over
   normalised Persian/English words). A short single file is sent whole.
4. ``answer``: one cheap-model call (prompt ``library_ask``) that may only use
   those pieces and cites them as [n]; ``[[NOT_FOUND]]`` means "not in your
   files". It runs as a Promptic task, so it is charged from the account's
   credit like every other output.
5. ``citations``: the [n] the answer used, mapped back to file and moment.

When no piece shares a word with the question, the model is not called and
nothing is charged; the answer says it was not found.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi_mongo_base.core.exceptions import BaseHTTPException
from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.language.promptic.models import PrompticTask
from apps.language.promptic.services import process_promptic
from apps.ocr.models import OcrTask
from apps.transcribe.models import TranscribeTask

from . import services
from .models import Source
from .schemas import (
    CLIENT_TEXT_MAX_CHARS,
    AskCitation,
    AskRequest,
    AskResponse,
    AskSkipped,
    AskTurn,
    MessageUpsert,
)

logger = logging.getLogger(__name__)

#: A piece of text is about this long: enough for a thought, small enough to point at.
PASSAGE_CHARS = 700
#: What the model reads at most (about 4k tokens of Persian).
CONTEXT_CHARS = 14_000
#: A single file shorter than this is sent whole, without ranking.
WHOLE_FILE_CHARS = 24_000
#: A library question looks at the newest files first, up to these limits.
MAX_SOURCES = 300
MAX_LIBRARY_CHARS = 3_000_000
MAX_SKIPPED_LISTED = 20
#: Earlier turns the model sees, and how much of each.
MAX_TURNS = 6
TURN_CHARS = 1_500

NOT_FOUND = "[[NOT_FOUND]]"
_FINISHED = {"completed", "done"}
_FAILED = {"error"}
_EPOCH = datetime.min.replace(tzinfo=UTC)
_MODELS: dict[str, Any] = {"transcribe": TranscribeTask, "ocr": OcrTask}


# ---------------------------------------------------------------- words


_DIACRITICS = re.compile(r"[ً-ٰٟـ]")
_WORD = re.compile(r"[\w؀-ۿ]+")
# Persian (U+06F0..) and Arabic (U+0660..) digits read as Latin ones.
_DIGITS = str.maketrans(
    "".join(chr(0x06F0 + i) for i in range(10))
    + "".join(chr(0x0660 + i) for i in range(10)),
    "0123456789" * 2,
)
_ZWNJ = chr(0x200C)
_SUFFIXES = ("هایی", "های", "ها", "ترین", "تر", "ات", "ان")  # ruff: ignore[ambiguous-unicode-character-string]
_STOP_TEXT = """
ها های هایی ای ی و در به از که این آن را با برای تا یا هم اما اگر چه چی چرا
چطور چگونه کی کجا است بود شد شده می نمی هست نیست باشد کرد کرده کنم کنی کند
کنیم کنید کنند من تو او ما شما آنها ایشان یک دو هر همه بعد قبل روی زیر بین
درباره مورد چند خیلی فقط باید نباید گفت گفته دیگه دیگر بله نه آره
the a an of to in on for and or is are was were be been it this that with what
who when where why how which do does did about from at by as
"""  # ruff: ignore[ambiguous-unicode-character-string]
_STOP_WORDS = _STOP_TEXT.split()


def normalise(text: str) -> str:
    """Spell a word one way: Persian ye/kaf, no diacritics, Latin digits, lower."""
    for arabic, persian in (("ي", "ی"), ("ى", "ی"), ("ك", "ک"), ("ة", "ه")):  # ruff: ignore[ambiguous-unicode-character-string]
        text = text.replace(arabic, persian)
    for variant, plain in (("أ", "ا"), ("إ", "ا"), ("آ", "ا"), ("ؤ", "و")):  # ruff: ignore[ambiguous-unicode-character-string]
        text = text.replace(variant, plain)
    text = text.replace(_ZWNJ, " ")
    return _DIACRITICS.sub("", text).translate(_DIGITS).lower()


#: Spelled the way [normalise] leaves words, so «آن» matches the «ان» it becomes.
_STOP = frozenset(normalise(w) for w in _STOP_WORDS)


def _stem(word: str) -> str:
    for suffix in _SUFFIXES:
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def words(text: str) -> list[str]:
    """List the words that carry meaning, normalised and lightly stemmed."""
    return [
        _stem(w)
        for w in _WORD.findall(normalise(text))
        if len(w) > 1 and w not in _STOP
    ]


# ---------------------------------------------------------------- files and pieces


@dataclass
class FileText:
    """The text of one file the question may use."""

    title: str
    source_id: str | None
    #: (seconds from the start or None, sentence)
    sentences: list[tuple[float | None, str]]


@dataclass
class Passage:
    """A short piece of one file, with the moment it starts (None for a document)."""

    file: FileText
    start: float | None
    text: str
    terms: Counter[str] = field(default_factory=Counter)


def passages(files: list[FileText], size: int = PASSAGE_CHARS) -> list[Passage]:
    """Cut each file into pieces of about ``size`` characters, at sentence ends."""
    out: list[Passage] = []
    for file in files:
        buf: list[str] = []
        start: float | None = None
        length = 0
        for at, sentence in file.sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            if buf and length + len(sentence) > size:
                out.append(Passage(file, start, " ".join(buf)))
                buf, length = [], 0
            if not buf:
                start = at
            buf.append(sentence)
            length += len(sentence) + 1
        if buf:
            out.append(Passage(file, start, " ".join(buf)))
    for p in out:
        p.terms = Counter(words(p.text))
    return out


_SENTENCE_END = re.compile(r"(?<=[.!?؟!])\s+|\n+")


def plain_sentences(text: str) -> list[tuple[float | None, str]]:
    """Split a text without times (a document, a link) into sentences."""
    return [(None, s) for s in _SENTENCE_END.split(text) if s.strip()]


def rank(
    question: str, pieces: list[Passage], budget: int = CONTEXT_CHARS
) -> list[Passage]:
    """
    Choose the pieces most about the question (BM25), best first, in ``budget``.

    A word of the question that is in a file's title counts for every piece of
    that file, so «جلسهٔ بودجه» finds the meeting named so. Pieces with no
    shared word are never chosen.
    """
    query = set(words(question))
    if not query or not pieces:
        return []
    n = len(pieces)
    avg = sum(sum(p.terms.values()) for p in pieces) / n or 1.0
    df = Counter(t for p in pieces for t in set(p.terms) if t in query)
    k1, b = 1.4, 0.75
    title_words = {id(p.file): set(words(p.file.title)) for p in pieces}
    scored: list[tuple[float, int, Passage]] = []
    for i, p in enumerate(pieces):
        size = sum(p.terms.values()) or 1
        score = 0.0
        for t in query:
            tf = p.terms.get(t, 0)
            if tf:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * size / avg))
        score += 0.5 * len(query & title_words[id(p.file)])
        if score > 0:
            scored.append((score, i, p))
    scored.sort(key=lambda s: (-s[0], s[1]))
    chosen: list[Passage] = []
    used = 0
    for _, _, p in scored:
        if used + len(p.text) > budget:
            continue
        chosen.append(p)
        used += len(p.text)
    return chosen


def whole_or_ranked(question: str, pieces: list[Passage]) -> list[Passage]:
    """One short file goes whole (in order); otherwise the best pieces."""
    files = {id(p.file) for p in pieces}
    if len(files) == 1 and sum(len(p.text) for p in pieces) <= WHOLE_FILE_CHARS:
        return pieces
    return rank(question, pieces)


# ---------------------------------------------------------------- prompt and answer


def clock(seconds: float) -> str:
    """Write seconds as 04:05, or 1:04:05 past an hour."""
    total = int(seconds)
    h, rest = divmod(total, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def passages_block(chosen: list[Passage]) -> str:
    """Write the chosen pieces for the prompt: [n], title, moment, then text."""
    lines = []
    for n, p in enumerate(chosen, 1):
        at = f" — {clock(p.start)}" if p.start is not None else ""
        lines.append(f"[{n}] «{p.file.title}»{at}\n{p.text}")
    return "\n\n".join(lines)


def conversation_block(history: list[AskTurn]) -> str:
    """Write the last few turns, shortened, so a follow-up question makes sense."""
    lines = []
    for turn in history[-MAX_TURNS:]:
        text = turn.text.strip()[:TURN_CHARS]
        if text:
            lines.append(f"{'Person' if turn.role == 'user' else 'Assistant'}: {text}")
    return "\n".join(lines)


# A cited number in Latin, Persian or Arabic digits: [3], [۳], [٣].
_CITE = re.compile(r"\[(\d{1,3})\]")  # \d also matches Persian and Arabic digits


def citations(answer: str, chosen: list[Passage]) -> tuple[str, list[AskCitation]]:
    """
    Make the answer's numbers Latin and list the pieces it cited, in order.

    A number that is not one of the pieces is removed from the text: an answer
    never points at something that does not exist.
    """
    seen: dict[int, AskCitation] = {}

    def fix(m: re.Match[str]) -> str:
        n = int(m.group(1).translate(_DIGITS))
        if not 1 <= n <= len(chosen):
            return ""
        if n not in seen:
            p = chosen[n - 1]
            seen[n] = AskCitation(
                n=n,
                source_id=p.file.source_id,
                title=p.file.title,
                start_ms=int(p.start * 1000) if p.start is not None else None,
                quote=p.text[:200],
            )
        return f"[{n}]"

    text = _CITE.sub(fix, answer).strip()
    return text, sorted(seen.values(), key=lambda c: c.n)


def split_not_found(answer: str) -> tuple[bool, str]:
    """Tell whether the files answered, and take the [[NOT_FOUND]] mark off."""
    text = answer.strip()
    if text.startswith(NOT_FOUND):
        return False, text[len(NOT_FOUND) :].strip()
    return True, text


# ---------------------------------------------------------------- the account's files


def _moment(row: dict[str, Any]) -> datetime:
    value = row.get("updated_at") or row.get("created_at")
    if not isinstance(value, datetime):
        return _EPOCH
    return value if value.tzinfo else value.replace(tzinfo=UTC)


async def _ready_job(source: Source) -> tuple[str, dict[str, Any] | None]:
    """
    Find the newest finished job with text.

    With none, say why: pending, failed or missing.
    """
    rows: list[dict[str, Any]] = []
    for ref in source.task_refs:
        model = _MODELS.get(ref.kind)
        if model is None:
            continue
        row = await model.get_pymongo_collection().find_one({
            "uid": ref.uid,
            "tenant_id": source.tenant_id,
            "user_id": source.user_id,
            "is_deleted": {"$ne": True},
        })
        if row is not None:
            rows.append(row)
    ready = [
        r
        for r in rows
        if r.get("task_status") in _FINISHED and (r.get("segments") or r.get("result"))
    ]
    if ready:
        return "ready", max(ready, key=_moment)
    if not rows:
        return "missing", None
    newest = max(rows, key=_moment)
    status = newest.get("task_status")
    return ("failed" if status in _FAILED or status in _FINISHED else "pending"), None


def file_text(source: Source, row: dict[str, Any]) -> FileText:
    """Read a job's text: its timed sentences, or its plain result split up."""
    segments = [
        s
        for s in row.get("segments") or []
        if isinstance(s, dict) and isinstance(s.get("text"), str)
    ]
    if segments:
        sentences = [(float(s.get("start") or 0), s["text"]) for s in segments]
    else:
        sentences = plain_sentences(str(row.get("result") or ""))
    return FileText(title=source.title or "", source_id=source.uid, sentences=sentences)


async def library_files(
    tenant_id: str, user_id: str, library_id: str | None
) -> tuple[list[FileText], list[AskSkipped], int]:
    """Load the user's files with ready text, newest first; name the rest and why."""
    query: dict[str, Any] = {
        "tenant_id": tenant_id,
        "user_id": user_id,
        "is_deleted": {"$ne": True},
    }
    if library_id:
        query["library_id"] = library_id
    sources = await Source.find(query).sort("-updated_at").limit(MAX_SOURCES).to_list()
    files: list[FileText] = []
    skipped: list[AskSkipped] = []
    skipped_count = 0
    chars = 0
    for source in sources:
        state, row = await _ready_job(source)
        if row is None:
            skipped_count += 1
            if len(skipped) < MAX_SKIPPED_LISTED:
                skipped.append(
                    AskSkipped(
                        source_id=source.uid, title=source.title or "", reason=state
                    )
                )
            continue
        file = file_text(source, row)
        size = sum(len(s) for _, s in file.sentences)
        if chars + size > MAX_LIBRARY_CHARS:
            skipped_count += 1
            if len(skipped) < MAX_SKIPPED_LISTED:
                skipped.append(
                    AskSkipped(
                        source_id=source.uid,
                        title=source.title or "",
                        reason="too_much",
                    )
                )
            continue
        chars += size
        files.append(file)
    return files, skipped, skipped_count


def idempotency_key(
    user_id: str, question: str, chosen: list[Passage], history: list[AskTurn]
) -> str:
    """
    Key a question by user, words, conversation and pieces.

    Asked again after a dropped connection, it is answered and charged once.
    """
    digest = hashlib.sha256()
    for part in (
        user_id,
        question.strip(),
        conversation_block(history),
        passages_block(chosen),
    ):
        digest.update(part.encode())
        digest.update(b"\x00")
    return digest.hexdigest()


# ---------------------------------------------------------------- the whole question


def _persian(text: str) -> bool:
    return len(re.findall(r"[؀-ۿ]", text)) >= len(re.findall(r"[A-Za-z]", text))


def _say(question: str, fa: str, en: str) -> str:
    return fa if _persian(question) else en


_NOT_READY = {
    "pending": (
        "متن این پرونده هنوز آماده نیست؛ وقتی آمد دوباره بپرسید.",
        "This file's text is not ready yet; ask again once it is.",
    ),
    "failed": (
        "متن این پرونده ساخته نشد، پس از آن نمی‌شود پرسید.",
        "This file's text could not be made, so it can't be asked.",
    ),
    "missing": (
        "این پرونده متنی ندارد که از آن بپرسید.",
        "This file has no text to ask about.",
    ),
}


def _no_charge(
    question: str,
    fa: str,
    en: str,
    skipped: list[AskSkipped] | None = None,
    skipped_count: int = 0,
) -> AskResponse:
    return AskResponse(
        answer=_say(question, fa, en),
        found=False,
        citations=[],
        files_used=0,
        skipped=skipped or [],
        skipped_count=skipped_count,
    )


async def _run_once(
    data: AskRequest,
    *,
    tenant_id: str,
    user_id: str,
    workspace_id: str | None,
    trace_id: str | None = None,
) -> AskResponse:
    """Answer ``data.question`` from the user's files; charge only a model call."""
    question = data.question.strip()
    skipped: list[AskSkipped] = []
    skipped_count = 0
    scope = "file"
    if data.source_id:
        source = await services.get_source(tenant_id, user_id, data.source_id)
        state, row = await _ready_job(source)
        if row is None:
            fa, en = _NOT_READY.get(state, _NOT_READY["missing"])
            return _no_charge(question, fa, en)
        files = [file_text(source, row)]
    elif data.sentences:
        kept: list[tuple[float | None, str]] = []
        size = 0
        for s in data.sentences:
            size += len(s.text)
            if size > CLIENT_TEXT_MAX_CHARS:
                break
            at = s.start_ms / 1000 if s.start_ms is not None else None
            kept.append((at, s.text))
        files = [
            FileText(title=(data.title or "").strip(), source_id=None, sentences=kept)
        ]
    else:
        scope = "library"
        files, skipped, skipped_count = await library_files(
            tenant_id, user_id, data.library_id
        )
        if not files:
            return _no_charge(
                question,
                "هنوز پرونده‌ای با متن آماده در کتابخانه‌تان نیست.",
                "Your library has no file with ready text yet.",
                skipped=skipped,
                skipped_count=skipped_count,
            )

    pieces = passages(files)
    # One file may go whole (a question like "summarise it" shares no word);
    # a library question only ever uses pieces that share a word with it.
    chosen = (
        whole_or_ranked(question, pieces) if scope == "file" else rank(question, pieces)
    )
    used_files = len({id(p.file) for p in chosen})
    if not chosen:
        logger.info(
            "library_ask_no_match scope=%s files=%s trace=%s",
            scope,
            len(files),
            trace_id,
        )
        return _no_charge(
            question,
            "در پرونده‌هایتان چیزی دربارهٔ این پیدا نکردم. با کلمه‌های دیگری بپرسید.",
            "I found nothing about this in your files. Try other words.",
            skipped=skipped,
            skipped_count=skipped_count,
        )

    task = await PrompticTask.create_item({
        "prompt_name": "library_ask",
        "input_variables": {
            "content": question,
            "language": "auto",
            "passages": passages_block(chosen),
            "conversation": conversation_block(data.history),
        },
        "idempotency_key": idempotency_key(user_id, question, chosen, data.history),
        "tenant_id": tenant_id,
        "user_id": user_id,
        "workspace_id": workspace_id,
        "meta_data": {
            "source": "library_ask",
            "scope": scope,
            "files": used_files,
            "passages": len(chosen),
            "trace_id": trace_id,
        },
    })
    completed = await process_promptic(task)
    if completed.task_status != TaskStatusEnum.completed or not completed.result:
        insufficient = completed.error == "insufficient_quota"
        logger.warning(
            "library_ask_failed scope=%s error=%s trace=%s",
            scope,
            completed.error,
            trace_id,
        )
        raise BaseHTTPException(
            status_code=402 if insufficient else 422,
            error_code="insufficient_quota" if insufficient else "ask_failed",
            detail=completed.error or "Ask failed",
            message={
                "en": "Not enough credit"
                if insufficient
                else "The answer could not be made",
                "fa": "اعتبار کافی نیست"
                if insufficient
                else "پاسخ ساخته نشد؛ دوباره بپرسید",
            },
        )
    found, raw = split_not_found(str(completed.result))
    answer, cited = citations(raw, chosen)
    logger.info(
        "library_ask_done scope=%s files=%s passages=%s cited=%s found=%s "
        "task=%s trace=%s",
        scope,
        used_files,
        len(chosen),
        len(cited),
        found,
        completed.uid,
        trace_id,
    )
    return AskResponse(
        answer=answer,
        found=found,
        citations=cited,
        files_used=used_files,
        skipped=skipped,
        skipped_count=skipped_count,
        uid=str(completed.uid),
    )


async def run(
    data: AskRequest,
    *,
    tenant_id: str,
    user_id: str,
    workspace_id: str | None,
    trace_id: str | None = None,
) -> AskResponse:
    """Answer once, with optional idempotent storage in a saved thread."""
    if data.thread_ref is None:
        return await _run_once(
            data,
            tenant_id=tenant_id,
            user_id=user_id,
            workspace_id=workspace_id,
            trace_id=trace_id,
        )
    if data.question_ref is None or data.answer_ref is None:
        msg = "thread message refs were not validated"
        raise ValueError(msg)
    thread = await services.find_thread(tenant_id, user_id, data.thread_ref)
    if thread is not None and thread.deleted_at is not None:
        raise services._error(404, "ask_thread_not_found", "Ask thread not found")
    cached = await _kept_answer(tenant_id, user_id, data.answer_ref)
    if cached is not None:
        return cached
    claimed_at = await services.claim_answer(tenant_id, user_id, data.answer_ref)
    try:
        return await _answer_in_thread(
            data,
            tenant_id=tenant_id,
            user_id=user_id,
            workspace_id=workspace_id,
            trace_id=trace_id,
        )
    finally:
        await services.release_answer(tenant_id, user_id, data.answer_ref, claimed_at)


async def _kept_answer(
    tenant_id: str, user_id: str, answer_ref: str
) -> AskResponse | None:
    """Return the answer kept for ``answer_ref``: no model call, no charge."""
    cached = await services.find_thread_message(tenant_id, user_id, answer_ref)
    if cached is None:
        return None
    return AskResponse(
        answer=cached.text,
        found=cached.found,
        citations=cached.citations,
        files_used=len({
            citation.source_id
            for citation in cached.citations
            if citation.source_id is not None
        }),
        skipped=cached.skipped,
        skipped_count=cached.skipped_count,
        uid=None,
    )


async def _answer_in_thread(
    data: AskRequest,
    *,
    tenant_id: str,
    user_id: str,
    workspace_id: str | None,
    trace_id: str | None,
) -> AskResponse:
    """Ask once (the caller holds the claim) and keep both turns in the thread."""
    if data.thread_ref is None or data.question_ref is None or data.answer_ref is None:
        msg = "thread message refs were not validated"
        raise ValueError(msg)
    # Asked again just as the first request stored its answer and let go.
    cached = await _kept_answer(tenant_id, user_id, data.answer_ref)
    if cached is not None:
        return cached
    request = data
    if not data.history:
        history = await services.thread_history(
            tenant_id, user_id, data.thread_ref, limit=MAX_TURNS
        )
        request = data.model_copy(update={"history": history})
    result = await _run_once(
        request,
        tenant_id=tenant_id,
        user_id=user_id,
        workspace_id=workspace_id,
        trace_id=trace_id,
    )
    # Every answer is kept, the free "not in your files" ones too, so the
    # conversation reads the same on every phone. An exception leaves before
    # either message is written.
    now = datetime.now(UTC)
    await services.upsert_thread_message(
        tenant_id,
        user_id,
        data.thread_ref,
        data.question_ref,
        MessageUpsert(role="user", text=data.question, at=now),
        library_id=data.library_id,
    )
    await services.upsert_thread_message(
        tenant_id,
        user_id,
        data.thread_ref,
        data.answer_ref,
        MessageUpsert(
            role="assistant",
            text=result.answer,
            found=result.found,
            citations=result.citations,
            skipped=result.skipped,
            skipped_count=result.skipped_count,
            at=now + timedelta(milliseconds=1),
        ),
        library_id=data.library_id,
    )
    return result
