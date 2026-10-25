"""
Decide a prompt's output language in code, so the model never guesses it.

Why: the summarize prompt used to tell the model "write in the source's
language". The model then had to detect that language itself, and the
Persian typography rules in the same prompt pulled it towards Persian:
run as-is over 9 English lab sources, codex/gpt-6-luna wrote 3 of 9
summaries in Persian and glm-5.3-flash 9 of 9; one line naming the
language fixed every case (hub ``lab/summarization/FINDINGS_2026-10-24.md``,
candidates ``prod_luna``, ``prod_prompt`` and ``prod_lang``).

A prompt opts in with ``output_language: source`` in its YAML. Its
``language`` variable is then resolved before the template is rendered:

* a concrete value from the caller wins (``"English"``, ``"fa"``, ...):
  the "user's language" policy, chosen per request by the caller;
* ``"auto"`` or no value means the source's own language, detected here
  from the script of ``content`` (Persian, Arabic or English). When the
  script or language is not one we recognise, the template still gets a
  fixed instruction (SOURCE_LANGUAGE) instead of a language name; that is
  the only case left to the model, and it is explicit in the request.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

#: Caller values that mean "no language chosen; follow the source".
AUTO_VALUES = frozenset({"", "auto", "auto-detect", "detect", "source"})

#: What the template gets when the source's language is not recognised.
SOURCE_LANGUAGE = "the source's own language (do not translate)"

# Caller spellings of a language -> the name the prompts use.
_LANGUAGE_NAMES = {
    "fa": "Persian",
    "fas": "Persian",
    "per": "Persian",
    "pes": "Persian",
    "farsi": "Persian",
    "persian": "Persian",
    "فارسی": "Persian",
    "en": "English",
    "eng": "English",
    "english": "English",
    "انگلیسی": "English",
    "ar": "Arabic",
    "ara": "Arabic",
    "arabic": "Arabic",
    "عربی": "Arabic",
}

_SAMPLE_CHARS = 20000
_ARABIC_SCRIPT = re.compile(
    r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff\ufb50-\ufdff\ufe70-\ufeff]"
)
_LATIN = re.compile(r"[A-Za-z\u00c0-\u024f]")
# Persian against Arabic inside the Arabic script: letters only Persian has
# (plus Persian kaf/yeh) versus letters only Arabic has (plus tanwin).
_PERSIAN_ONLY = re.compile(r"[پچژگ]")
_PERSIAN_KAF_YEH = re.compile(r"[\u06a9\u06cc]")
_ARABIC_ONLY = re.compile(r"[\u0629\u0643\u064a\u0649]")
_TANWIN = re.compile(r"[\u064b-\u064d]")
_WORD = re.compile(r"[a-z']+")
_ENGLISH_STOPWORDS = frozenset({
    "the",
    "and",
    "of",
    "to",
    "in",
    "is",
    "that",
    "it",
    "for",
    "with",
    "as",
    "was",
    "on",
    "are",
    "this",
    "be",
    "by",
    "not",
    "or",
    "have",
    "from",
    "at",
    "which",
    "but",
    "we",
    "you",
    "they",
    "their",
    "has",
    "were",
    "an",
    "a",
    "its",
    "can",
    "will",
    "would",
})


def normalize_language(value: object) -> str | None:
    """
    Return the prompt name of a caller's language, or None for "auto".

    Known codes and spellings map to the names the prompts use (``fa`` ->
    ``Persian``); anything else is passed through as the caller wrote it.
    """
    text = str(value or "").strip()
    if text.lower() in AUTO_VALUES:
        return None
    return _LANGUAGE_NAMES.get(text.lower(), text)


def detect_source_language(text: object) -> str | None:
    """
    Name the language of ``text`` from its script, or None when unsure.

    Persian and Arabic are told apart by their script-specific letters;
    Latin-script text is called English only when common English words
    make up a fair share of it, so a French or German source is not
    mislabelled. Anything else (mixed, other scripts, no letters) is None.
    """
    sample = str(text or "")[:_SAMPLE_CHARS]
    letters = sum(1 for ch in sample if ch.isalpha())
    if letters == 0:
        return None
    arabic = len(_ARABIC_SCRIPT.findall(sample))
    latin = len(_LATIN.findall(sample))
    if arabic >= latin and arabic / letters >= 0.3:
        return _persian_or_arabic(sample)
    if latin > arabic and latin / letters >= 0.5 and _looks_english(sample):
        return "English"
    return None


def _persian_or_arabic(sample: str) -> str:
    persian = 3 * len(_PERSIAN_ONLY.findall(sample)) + len(
        _PERSIAN_KAF_YEH.findall(sample)
    )
    arabic = len(_ARABIC_ONLY.findall(sample)) + 3 * len(_TANWIN.findall(sample))
    return "Arabic" if arabic > persian else "Persian"


def _looks_english(sample: str) -> bool:
    words = _WORD.findall(sample.lower())
    if not words:
        return False
    hits = sum(1 for word in words if word in _ENGLISH_STOPWORDS)
    if len(words) < 8:
        return hits >= 1
    return hits / len(words) >= 0.1


def resolve_output_language(language: object, content: object) -> str:
    """Return the language the template names: the caller's, else the source's."""
    explicit = normalize_language(language)
    if explicit:
        return explicit
    return detect_source_language(content) or SOURCE_LANGUAGE


def uses_source_language(model_cfg: Mapping[str, object]) -> bool:
    """Whether the prompt opted in with ``output_language: source``."""
    return model_cfg.get("output_language") == "source"


def resolve_language_variables(
    model_cfg: Mapping[str, object], input_variables: dict
) -> dict:
    """
    Return ``input_variables`` with ``language`` resolved for an opted-in prompt.

    Other prompts get the same dict back untouched, so their ``language``
    keeps whatever meaning their own template gives it.
    """
    if not uses_source_language(model_cfg):
        return input_variables
    variables = dict(input_variables)
    variables["language"] = resolve_output_language(
        variables.get("language"), variables.get("content")
    )
    return variables
