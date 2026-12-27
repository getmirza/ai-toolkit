"""
Meaning review of a finished translation: fix only word-for-word idioms.

A translation model renders idioms, allusions and terms of art word for
word ("the long march through the institutions" -> «راهپیمایی طولانی در
نهادها»), which a reader of the target language cannot follow. Two extra
calls fix that without retranslating the text:

1. notes: one pass over the whole source (a long document: over each part,
   with the document's briefing) lists the expressions whose literal
   translation would mislead, each with one rendering of its meaning. It
   answers NONE for plain text, which then costs nothing more. It runs while
   the translation itself runs.
2. review: the reviewer walks the notes item by item against the draft and
   returns patches (exact draft span -> replacement); only those spans change.

Lab evidence (hub lab/persian-skills, gpt-6-luna): idiom sentences 0/30
literal (production 6/30); a 3,700-word essay ~115 s instead of 87 s, with a
full re-translation it was 321 s. Any failure here returns the draft as is:
the review may improve a translation, never lose one.
"""

import json
import logging
import re
from collections.abc import Awaitable, Callable

from utils.integrations.openrouter import ModelChain

logger = logging.getLogger(__name__)

# services.call_openrouter (passed in, so this module does not import services)
Call = Callable[..., Awaitable[tuple[str, dict[str, object]]]]


class ReviewReplyError(ValueError):
    """The review reply is not the expected JSON."""

    def __init__(self, error: Exception) -> None:
        """Wrap the parse error."""
        super().__init__(f"review reply is not the expected JSON: {error}")


NOTES_PROMPT = (
    "Read the text below. For every idiom, allusion, political or cultural "
    "term of art, fixed expression, and mis-heard or garbled word (e.g. "
    "speech-recognition errors) whose word-for-word translation into "
    "{language} would mislead or confuse a reader (ordinary phrasing that "
    "translates directly does not count), write:\n"
    "- the expression\n- what it really means here\n"
    "- ONE {language} rendering of that MEANING that a skilled native writer "
    "would use. Never give a word-for-word rendering unless that exact phrase "
    "is an established term that ordinary {language} readers understand "
    "without explanation (a calque some translations use does not count); if "
    "you mention the literal form at all, label it 'do not use'. Slogans, "
    "allusions and terms of art are rendered by their meaning. Only exception: "
    "a method or thing named after a person, company or product (e.g. a "
    "technique called after its inventor) keeps that name in {language} "
    "script, with the meaning added once in parentheses where it first "
    "appears.\n"
    "If the text has none of these, reply exactly NONE.\n"
    "Be brief.\n\n{context}<text>\n{content}\n</text>"
)
# A part of a long document: what the whole is about, so a word that only the
# topic explains (a garbled term) is still caught; list items from <text> only.
NOTES_CONTEXT = (
    "The text is one part of a longer document. About the whole document "
    "(for reference; list expressions from <text> only):\n<document>\n"
    "{context}\n</document>\n\n"
)

REVIEW_PROMPT = (
    "Source:\n<source>\n{source}\n</source>\n\n"
    "Meaning notes:\n<notes>\n{notes}\n</notes>\n\n"
    "{language} draft:\n<draft>\n{draft}\n</draft>\n\n"
    "Go through the notes one item at a time. For EVERY place where that "
    "expression occurs in the source, find how the draft renders it and "
    "decide: does a reader get the meaning given in the notes? If the draft "
    "keeps any word-for-word part of it (or a garbled word), write a fix; a "
    "name of a person, company or product keeps that name in {language} "
    "script. Do not change "
    "anything that is not in the notes.\n"
    'Reply with JSON only: {{"items": [{{"expression": "<from the notes>", '
    '"old": "<exact span copied from the draft, covering the whole rendering '
    'of the expression>", "ok": true|false, "new": "<replacement, only when '
    'ok is false>"}}]}}'
)

_SPACE = re.compile(r"[\s‌]+")
_ITEM = re.compile(r"\{[^{}]*\}")  # one item: a flat JSON object
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


def has_notes(notes: str) -> bool:
    """Tell whether the notes list anything (the pass answers NONE otherwise)."""
    return bool(notes.strip()) and not notes.strip().upper().startswith("NONE")


def parse_patches(raw: str) -> list[dict[str, str]]:
    """
    Return the fixes of a review reply as {"old", "new"} pairs.

    Items marked ok, or without both spans, are not fixes. A reply cut off
    mid-way (the output limit) keeps its complete items. A reply with no
    item at all that is not the expected JSON raises ReviewReplyError.
    """
    text = _FENCE.sub("", raw.strip())
    try:
        items = json.loads(text)["items"]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        items = [_item(m.group()) for m in _ITEM.finditer(text)]
        items = [item for item in items if item is not None]
        if not items:
            raise ReviewReplyError(error) from error
    patches = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict) or item.get("ok") is True:
            continue
        old, new = item.get("old"), item.get("new")
        if (
            isinstance(old, str)
            and isinstance(new, str)
            and old.strip()
            and new.strip()
        ):
            patches.append({"old": old, "new": new})
    return patches


def _item(text: str) -> dict | None:
    try:
        item = json.loads(text)
    except json.JSONDecodeError:
        return None
    return item if isinstance(item, dict) and "old" in item else None


# A gap the reviewer may copy differently: spaces or ZWNJs and at most one line
# break (a wrapped line), never a blank line (a paragraph or heading break).
_GAP = "[ \t\u200c]*(?:\n[ \t\u200c]*)?"
_MIN_OLD = 3  # letters; a shorter span matches too many places
_MAX_OLD = 400
_MAX_GROWTH = 300  # a fix may be longer than its span, not a new paragraph


def _occurrences(draft: str, span: str) -> list[tuple[int, int]]:
    """
    Return where ``span`` occurs in ``draft`` as whole words, in order.

    Exact matches first; only if there is none, matches whatever the spacing
    (the reviewer copies a space where the draft has a ZWNJ or a wrapped
    line, or the reverse).
    """
    exact = [(m.start(), m.end()) for m in re.finditer(re.escape(span), draft)]
    letters = _SPACE.sub("", span)
    found = exact or [
        (m.start(), m.end())
        for m in re.finditer(_GAP.join(re.escape(ch) for ch in letters), draft)
    ]
    return [(i, j) for i, j in found if _whole_words(draft, i, j)]


def _whole_words(text: str, start: int, end: int) -> bool:
    before = text[start - 1] if start else " "
    after = text[end] if end < len(text) else " "
    return not (before.isalnum() or after.isalnum())


def apply_patches(
    draft: str, patches: list[dict[str, str]]
) -> tuple[str, int, list[str]]:
    """
    Replace each patch's span in the original draft, never inside another fix.

    Return the new text, how many patches applied and the spans not applied
    (not found, too short or long, or overlapping an earlier fix). Two
    patches with the same span fix its first and its second occurrence.
    """
    chosen: list[tuple[int, int, str]] = []
    missed = []
    for patch in patches:
        old, new = patch["old"], patch["new"]
        size = len(_SPACE.sub("", old))
        if size < _MIN_OLD or len(old) > _MAX_OLD or len(new) > len(old) + _MAX_GROWTH:
            missed.append(old)
            continue
        free = [
            (i, j)
            for i, j in _occurrences(draft, old)
            if all(j <= a or i >= b for a, b, _ in chosen)
        ]
        if not free:
            missed.append(old)
            continue
        chosen.append((*free[0], new))
    for start, end, new in sorted(chosen, reverse=True):
        draft = draft[:start] + new + draft[end:]
    return draft, len(chosen), missed


async def meaning_notes(
    call: Call,
    content: str,
    *,
    language: str,
    chain: ModelChain | None,
    context: str = "",
) -> tuple[str, dict[str, object]]:
    """
    Run the notes pass; ``call`` is services.call_openrouter.

    ``context`` (the briefing and glossary of a long document) is given when
    ``content`` is one part of it.
    """
    about = NOTES_CONTEXT.format(context=context.strip()) if context.strip() else ""
    return await call(
        "",
        NOTES_PROMPT.format(language=language, content=content, context=about),
        temperature=0.2,
        max_tokens=16000,
        fallback_models=chain,
        return_meta=True,
    )


async def review(
    call: Call,
    source: str,
    notes: str,
    draft: str,
    *,
    language: str,
    chain: ModelChain | None,
) -> tuple[str, dict[str, object]]:
    """
    Apply the reviewer's patches to ``draft``.

    Return the reviewed text and a meta dict with the call's provider meta
    (``call``) and counts. Never raises: on any failure the draft comes back
    unchanged with the error in the meta.
    """
    meta: dict[str, object] = {}
    try:
        raw, call_meta = await call(
            "",
            REVIEW_PROMPT.format(
                source=source, notes=notes, draft=draft, language=language
            ),
            temperature=0.1,
            max_tokens=32000,
            fallback_models=chain,
            return_meta=True,
        )
        meta["call"] = call_meta
        patches = parse_patches(raw)
    except Exception as error:  # the review may improve a draft, never lose one
        logger.warning("meaning review failed, keeping the draft: %s", str(error)[:300])
        meta["error"] = str(error)[:300]
        return draft, meta
    fixed, applied, missed = apply_patches(draft, patches)
    meta.update(patches=len(patches), applied=applied, missed=len(missed))
    return fixed, meta
