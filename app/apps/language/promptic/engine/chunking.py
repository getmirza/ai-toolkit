"""Split long content on markdown sections, fences, and paragraphs."""

from __future__ import annotations

import re
from dataclasses import dataclass

_FENCE_OPEN = re.compile(r"^(`{3,})")
_HEADING = re.compile(r"^(#{1,6}) (?=\S)")


@dataclass(frozen=True, slots=True)
class _Span:
    start: int
    end: int
    heading_level: int | None = None


@dataclass(frozen=True, slots=True)
class _Unit:
    text: str
    separator: str
    heading_level: int | None = None


def _find_markdown_spans(content: str) -> list[_Span]:
    lines = content.splitlines(keepends=True)
    offsets: list[int] = []
    offset = 0
    for line in lines:
        offsets.append(offset)
        offset += len(line)

    spans: list[_Span] = []
    line_index = 0
    while line_index < len(lines):
        line_text = lines[line_index].rstrip("\r\n")
        fence_match = _FENCE_OPEN.match(line_text)
        if fence_match:
            opening_index = line_index
            opening_length = len(fence_match.group(1))
            closing_index = line_index + 1
            while closing_index < len(lines):
                closing_text = lines[closing_index].rstrip("\r\n")
                closing_match = _FENCE_OPEN.match(closing_text)
                if (
                    closing_match
                    and len(closing_match.group(1)) >= opening_length
                    and not closing_text[closing_match.end() :].strip()
                ):
                    spans.append(
                        _Span(
                            start=offsets[opening_index],
                            end=offsets[closing_index] + len(closing_text),
                        )
                    )
                    line_index = closing_index + 1
                    break
                closing_index += 1
            else:
                spans.append(_Span(start=offsets[opening_index], end=len(content)))
                break
            continue

        heading_match = _HEADING.match(line_text)
        if heading_match:
            spans.append(
                _Span(
                    start=offsets[line_index],
                    end=offsets[line_index] + len(line_text),
                    heading_level=len(heading_match.group(1)),
                )
            )
        line_index += 1

    return spans


def _plain_spans(content: str, start: int, end: int) -> list[_Span]:
    spans: list[_Span] = []
    paragraph_start = start
    while paragraph_start < end:
        separator_at = content.find("\n\n", paragraph_start, end)
        paragraph_end = end if separator_at == -1 else separator_at
        if paragraph_start < paragraph_end:
            spans.append(_Span(start=paragraph_start, end=paragraph_end))
        if separator_at == -1:
            break
        paragraph_start = separator_at + 2
    return spans


def _build_units(content: str, markdown_spans: list[_Span]) -> list[_Unit]:
    spans: list[_Span] = []
    cursor = 0
    for markdown_index, markdown_span in enumerate(markdown_spans):
        plain_start = cursor
        plain_end = markdown_span.start
        if markdown_index:
            while plain_start < plain_end and content[plain_start] in "\r\n":
                plain_start += 1
        while plain_end > plain_start and content[plain_end - 1] in "\r\n":
            plain_end -= 1
        spans.extend(_plain_spans(content, plain_start, plain_end))
        spans.append(markdown_span)
        cursor = markdown_span.end

    plain_start = cursor
    if markdown_spans:
        while plain_start < len(content) and content[plain_start] in "\r\n":
            plain_start += 1
    spans.extend(_plain_spans(content, plain_start, len(content)))

    units: list[_Unit] = []
    previous_end = 0
    for span in spans:
        units.append(
            _Unit(
                text=content[span.start : span.end],
                separator=content[previous_end : span.start],
                heading_level=span.heading_level,
            )
        )
        previous_end = span.end
    return units


def _section_length(units: list[_Unit], heading_index: int) -> int:
    heading = units[heading_index]
    heading_level = heading.heading_level
    if heading_level is None:
        return len(heading.text)

    section_length = len(heading.text)
    for unit in units[heading_index + 1 :]:
        if unit.heading_level is not None and unit.heading_level <= heading_level:
            break
        section_length += len(unit.separator) + len(unit.text)
    return section_length


def _pack_units(units: list[_Unit], max_chars: int) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for unit_index, unit in enumerate(units):
        separator = unit.separator if current else ""
        if (
            current
            and unit.heading_level is not None
            and current_len + len(separator) + _section_length(units, unit_index)
            > max_chars
        ):
            chunks.append("".join(current))
            current = []
            current_len = 0
            separator = ""

        if len(unit.text) > max_chars:
            if current:
                chunks.append("".join(current))
                current = []
                current_len = 0
            chunks.extend(
                unit.text[index : index + max_chars]
                for index in range(0, len(unit.text), max_chars)
            )
            continue

        if current and current_len + len(separator) + len(unit.text) > max_chars:
            chunks.append("".join(current))
            current = []
            current_len = 0
            separator = ""

        current.extend((separator, unit.text))
        current_len += len(separator) + len(unit.text)

    if current:
        chunks.append("".join(current))

    return chunks


def _split_paragraphs(content: str, max_chars: int) -> list[str]:
    paragraphs = content.split("\n\n")
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for paragraph in paragraphs:
        paragraph_len = len(paragraph)
        if paragraph_len > max_chars:
            if current:
                chunks.append("\n\n".join(current))
                current = []
                current_len = 0
            chunks.extend(
                paragraph[index : index + max_chars]
                for index in range(0, paragraph_len, max_chars)
            )
            continue

        separator_len = 2 if current else 0
        if current and current_len + separator_len + paragraph_len > max_chars:
            chunks.append("\n\n".join(current))
            current = []
            current_len = 0
            separator_len = 0

        current.append(paragraph)
        current_len += separator_len + paragraph_len

    if current:
        chunks.append("\n\n".join(current))

    return chunks


def split_into_chunks(content: str, max_chars: int) -> list[str]:
    """Split content using headings, intact fences, then paragraph boundaries."""
    if not content:
        return []
    if len(content) <= max_chars:
        return [content]

    markdown_spans = _find_markdown_spans(content)
    if not markdown_spans:
        return _split_paragraphs(content, max_chars)
    return _pack_units(_build_units(content, markdown_spans), max_chars)


# Boundaries a map/reduce split may cut at, best first: a blank line, a line
# break (speaker turns of a transcript), a sentence end, then any space.
_CUT_PATTERNS = (
    re.compile(r"\n\s*\n"),
    re.compile(r"\n"),
    re.compile(r"[.!?؟。…][\"'»”)]*\s"),
    re.compile(r"\s"),
)


def _best_cut(content: str, lo: int, hi: int) -> int:
    """Return an index in (lo, hi] just after the best boundary, else ``hi``."""
    for pattern in _CUT_PATTERNS:
        last = None
        for match in pattern.finditer(content, lo, hi):
            last = match
        if last is not None:
            return last.end()
    return hi


def split_balanced(content: str, max_chars: int) -> list[str]:
    """
    Split plain text (a transcript, a book) into near-equal parts.

    Every part is at most ``max_chars`` long. The number of parts is the
    smallest that fits, and each cut falls at the best boundary in the last
    quarter before the target length, so no part ends mid-word (unless the
    text has no whitespace at all) and the last part is not a tiny tail.
    Joining the parts gives back ``content`` exactly.
    """
    if not content:
        return []
    if max_chars <= 0:
        error = ValueError("max_chars must be positive")
        raise error
    if len(content) <= max_chars:
        return [content]

    parts: list[str] = []
    start = 0
    while start < len(content):
        remaining = len(content) - start
        if remaining <= max_chars:
            parts.append(content[start:])
            break
        count = -(-remaining // max_chars)  # ceil
        target = min(max_chars, -(-remaining // count))
        hi = start + target
        lo = start + max(1, (target * 3) // 4)
        cut = _best_cut(content, lo, hi)
        parts.append(content[start:cut])
        start = cut
    return parts


def overlap_tail(text: str, overlap_chars: int) -> str:
    """
    Return the end of ``text`` (about ``overlap_chars`` long) to show before the next part.

    It starts at a boundary so it does not open mid-word or mid-sentence.
    """
    if overlap_chars <= 0 or not text:
        return ""
    if len(text) <= overlap_chars:
        return text
    lo = len(text) - overlap_chars
    hi = min(len(text), lo + overlap_chars // 2)
    return text[_best_cut(text, lo, hi) :]
