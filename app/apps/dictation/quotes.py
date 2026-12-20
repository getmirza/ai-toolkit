"""
«مستند برای حرفم»: a real quotation for the person's point.

The model never writes the quotation. The server searches the web, the model
picks one passage from the results, and this module accepts it only when the
quotation is word for word inside that result's text and the author's name is
in the same result. Anything else is refused, so a made-up verse or a wrong
author never reaches the person.
"""

from __future__ import annotations

import json
import re
import unicodedata
from urllib.parse import urlparse

QUOTE_KIND = "quote"
MAX_QUERY_CHARS = 200
MIN_QUOTE_WORDS = 3
MAX_QUOTE_WORDS = 60
_FOLD = str.maketrans({"ي": "ی", "ك": "ک", "ۀ": "ه", "ة": "ه", "أ": "ا", "إ": "ا"})
_MARKS = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_NOT_WORD = re.compile(r"[^\w]+", re.UNICODE)
_FENCE = re.compile(r"^```(?:json)?|```$", re.MULTILINE)


# Only these sites are used: they print the verse or the saying with its real
# author. Quote-collection sites are full of wrong attributions (a verse "of
# Rumi" that Rumi never wrote), and a source that is wrong makes the answer wrong.
TRUSTED_SITES = (
    "ganjoor.net",
    "fa.wikiquote.org",
    "en.wikiquote.org",
    "fa.wikisource.org",
    "en.wikisource.org",
    "paulgraham.com",
)


def search_query(text: str) -> str:
    """Return the web search for a quotation that backs ``text``."""
    return (
        f"{text.strip()[:MAX_QUERY_CHARS]} شعر یا جمله‌ی معروف "
        "گنجور ویکی‌گفتاور wikiquote ganjoor"
    )


def trusted(results: list[dict]) -> list[dict]:
    """Keep the results of the trusted sites."""
    kept = []
    for item in results:
        host = (urlparse(str(item.get("url", ""))).hostname or "").removeprefix("www.")
        if host in TRUSTED_SITES:
            kept.append(item)
    return kept


def sources_text(results: list[dict]) -> str:
    """Return the numbered results the model reads."""
    return "\n\n".join(
        f"[{index}] {item.get('title', '')} ({item.get('url', '')})\n"
        f"{item.get('snippet', '')}"
        for index, item in enumerate(results, start=1)
    )


def _norm(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).translate(_FOLD)
    folded = _MARKS.sub("", folded).replace("\u200c", " ")
    return _NOT_WORD.sub(" ", folded.casefold()).strip()


def _parse(raw: str) -> dict | None:
    body = _FENCE.sub("", raw.strip()).strip()
    start, end = body.find("{"), body.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(body[start : end + 1])
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def build(text: str, raw: str, results: list[dict]) -> str | None:
    """
    Return ``text`` followed by the checked quotation, or None to refuse.

    ``raw`` is the model's JSON answer; ``results`` are the search results it saw.
    """
    data = _parse(raw)
    if not data or data.get("none"):
        return None
    try:
        source = results[int(data["n"]) - 1]
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    quote = str(data.get("quote") or "").strip().strip("«»\"'“” ")
    author = str(data.get("author") or "").strip()
    words = len(_norm(quote).split())
    if not MIN_QUOTE_WORDS <= words <= MAX_QUOTE_WORDS or not author:
        return None
    haystack = _norm(f"{source.get('title', '')} {source.get('snippet', '')}")
    if _norm(quote) not in haystack:
        return None
    parts = [word for word in _norm(author).split() if len(word) > 1]
    if not parts or any(word not in haystack for word in parts):
        return None
    site = (urlparse(str(source.get("url", ""))).hostname or "").removeprefix("www.")
    tail = f" ({site})" if site else ""
    return f"{text.rstrip()}\n\n«{quote}»\n— {author}{tail}"


def already_built(text: str, result: str) -> bool:
    """True when ``result`` is a finished answer (a repeated call reuses a task)."""
    return result.startswith(f"{text.rstrip()}\n\n«")
