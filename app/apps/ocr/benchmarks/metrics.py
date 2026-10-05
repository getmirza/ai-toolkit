"""
Quality metrics for the OCR benchmark.

Text similarity (CER/WER) with script-aware splits for Persian/Latin/number
content, plus lightweight Markdown structure-preservation counts.

All comparison functions operate on plain strings; callers decide whether to
pass raw or normalized text. ``normalize_benchmark_text`` provides the
canonical normalization used for the "normalized" metric columns.
"""

from __future__ import annotations

import re
import unicodedata

# Script buckets used for split error reporting.
SCRIPT_CLASSES = ("fa", "latin", "digit", "other")

_FA_SCRIPT_RANGES = (
    (0x0600, 0x06FF),
    (0x0750, 0x077F),
    (0xFB50, 0xFDFF),
    (0xFE70, 0xFEFF),
)

# Chars that normalize away entirely: tatweel, Arabic diacritics, directional
# marks, joiners.
_STRIP_CHARS_RE = re.compile(
    r"[\u0640\u064b-\u065f\u0670\u06d6-\u06ed\u200b-\u200f\u202a-\u202e"
    r"\u2066-\u2069\ufeff]"
)

_CHAR_FOLD = str.maketrans({
    "\u064a": "\u06cc",  # arabic yeh -> farsi yeh
    "\u0643": "\u06a9",  # arabic kaf -> keheh
    "\u0629": "\u0647",  # taa marbuta -> heh
    "\u0623": "\u0627",  # alef hamza above -> alef
    "\u0625": "\u0627",  # alef hamza below -> alef
    "\u0671": "\u0627",  # alef wasla -> alef
    "\u0624": "\u0648",  # waw hamza -> waw
    "\u0626": "\u06cc",  # yeh hamza -> farsi yeh
    "\u060c": ",",  # arabic comma
    "\u061b": ";",  # arabic semicolon
    "\u061f": "?",  # arabic question mark
    "\u066b": ".",  # arabic decimal separator
    "\u066c": ",",  # arabic thousands separator
    "\u2013": "-",
    "\u2014": "-",
    "\u2026": "...",
    "\u00ab": '"',
    "\u00bb": '"',
})

# Persian / Arabic-Indic / extended digits -> ASCII.
_DIGIT_FOLD = str.maketrans(
    "۰۱۲۳۴۵۶۷۸۹"
    "٠١٢٣٤٥٦٧٨٩"
    "０１２３４５６７８９",
    "0123456789" * 3,
)

_WHITESPACE_RE = re.compile(r"\s+")

_HEADING_RE = re.compile(r"^#{1,6}\s+\S")
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)\S")
_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_TABLE_SEPARATOR_RE = re.compile(r"^\s*\|?[\s:|-]*-[\s:|-]*\|?\s*$")


def normalize_benchmark_text(text: str) -> str:
    """
    Canonical normalization for quality comparison.

    Folds Arabic-script variants onto their Persian forms, unifies digits to
    ASCII, strips tatweel/diacritics/invisible marks and ZWNJ, folds common
    Arabic punctuation to ASCII, collapses whitespace, and casefolds Latin.
    """
    folded = unicodedata.normalize("NFKC", text).translate(_CHAR_FOLD)
    folded = folded.translate(_DIGIT_FOLD)
    folded = _STRIP_CHARS_RE.sub("", folded)
    folded = _WHITESPACE_RE.sub(" ", folded)
    return folded.strip().casefold()


def char_class(ch: str) -> str:
    """Classify a character as ``fa``, ``latin``, ``digit`` or ``other``."""
    category = unicodedata.category(ch)
    if category == "Nd":
        return "digit"
    if not category.startswith("L"):
        return "other"
    code = ord(ch)
    if any(lo <= code <= hi for lo, hi in _FA_SCRIPT_RANGES):
        return "fa"
    if code < 0x250:
        return "latin"
    return "other"


def extract_script_subseq(text: str, cls: str) -> str:
    """
    Return the ordered subsequence of characters belonging to ``cls``.

    Digits are folded to ASCII so Persian/Arabic numeral variants in OCR
    output are not counted as errors against ASCII-digit references.
    """
    if cls not in SCRIPT_CLASSES:
        msg = f"unknown script class: {cls}"
        raise ValueError(msg)
    parts: list[str] = []
    for ch in text:
        if char_class(ch) != cls:
            continue
        parts.append(ch.translate(_DIGIT_FOLD) if cls == "digit" else ch)
    return "".join(parts)


def _levenshtein(a: str | list[str], b: str | list[str]) -> int:
    """Classic edit distance over a sequence (chars or tokens)."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, item_a in enumerate(a, start=1):
        current = [i]
        for j, item_b in enumerate(b, start=1):
            cost = 0 if item_a == item_b else 1
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
            )
        previous = current
    return previous[-1]


_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MD_MARKUP_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)|[#|`>*_-]")


def content_only(text: str) -> str:
    """
    Strip markup (HTML tags, Markdown syntax) uniformly from any engine.

    Applied identically to references and hypotheses so CER/WER measure
    content quality, not markup-style differences (e.g. HTML tables vs
    pipe tables). Whitespace-only remnants collapse afterwards.
    """
    stripped = _HTML_TAG_RE.sub(" ", text)
    stripped = _MD_MARKUP_RE.sub(" ", stripped)
    return _WHITESPACE_RE.sub(" ", stripped).strip()


def _error_rate(reference: str | list[str], hypothesis: str | list[str]) -> float:
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return _levenshtein(reference, hypothesis) / len(reference)


def cer(reference: str, hypothesis: str) -> float:
    """Character error rate: edit distance over reference characters."""
    return _error_rate(reference, hypothesis)


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate: edit distance over whitespace-separated tokens."""
    return _error_rate(reference.split(), hypothesis.split())


def cer_by_script(reference: str, hypothesis: str) -> dict[str, float | None]:
    """
    CER restricted to each script subsequence.

    A class absent from the reference yields ``None`` (not measurable), so
    Persian-only errors never mask Latin accuracy and vice versa.
    """
    scores: dict[str, float | None] = {}
    for cls in ("fa", "latin", "digit"):
        ref_sub = extract_script_subseq(reference, cls)
        if not ref_sub:
            scores[cls] = None
        else:
            scores[cls] = _error_rate(ref_sub, extract_script_subseq(hypothesis, cls))
    return scores


def _count_table_blocks(markdown: str) -> int:
    """Count Markdown pipe-table blocks (header line + separator line)."""
    lines = markdown.splitlines()
    count = 0
    i = 0
    while i < len(lines) - 1:
        if "|" in lines[i] and _TABLE_SEPARATOR_RE.match(lines[i + 1] or ""):
            count += 1
            i += 2
            while i < len(lines) and "|" in lines[i]:
                i += 1
        else:
            i += 1
    return count


def _ratio(pred: int, ref: int) -> float | None:
    if ref == 0:
        return None
    return min(pred, ref) / ref


def _heading_texts(markdown: str) -> list[str]:
    return [
        _WHITESPACE_RE.sub(" ", line.lstrip("#").strip()).casefold()
        for line in markdown.splitlines()
        if _HEADING_RE.match(line)
    ]


def _token_f1(a: list[str], b: list[str]) -> float | None:
    if not a or not b:
        return None
    common = set(a) & set(b)
    if not common:
        return 0.0
    precision = len(common) / len(set(b))
    recall = len(common) / len(set(a))
    return 2 * precision * recall / (precision + recall)


def structure_metrics(reference_md: str, predicted_md: str) -> dict[str, object]:
    """Structure-preservation counts and scores for Markdown output."""
    headings_ref = sum(
        1 for line in reference_md.splitlines() if _HEADING_RE.match(line)
    )
    headings_pred = sum(
        1 for line in predicted_md.splitlines() if _HEADING_RE.match(line)
    )
    tables_ref = _count_table_blocks(reference_md)
    tables_pred = _count_table_blocks(predicted_md)
    lists_ref = sum(
        1 for line in reference_md.splitlines() if _LIST_ITEM_RE.match(line)
    )
    lists_pred = sum(
        1 for line in predicted_md.splitlines() if _LIST_ITEM_RE.match(line)
    )
    heading_ref_texts = _heading_texts(reference_md)
    heading_pred_texts = _heading_texts(predicted_md)
    images_ref = len(_IMAGE_RE.findall(reference_md))
    images_pred = len(_IMAGE_RE.findall(predicted_md))
    return {
        "headings_ref": headings_ref,
        "headings_pred": headings_pred,
        "heading_score": _ratio(headings_pred, headings_ref),
        "heading_text_f1": _token_f1(heading_ref_texts, heading_pred_texts),
        "tables_ref": tables_ref,
        "tables_pred": tables_pred,
        "table_score": _ratio(tables_pred, tables_ref),
        "list_items_ref": lists_ref,
        "list_items_pred": lists_pred,
        "list_score": _ratio(lists_pred, lists_ref),
        "images_ref": images_ref,
        "images_pred": images_pred,
        "image_score": _ratio(images_pred, images_ref),
    }
