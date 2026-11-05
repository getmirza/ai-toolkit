"""Emit the supported Markdown subset as Typst source."""

from __future__ import annotations

import re
from pathlib import Path

_RTL_RANGES = ((0x0590, 0x08FF), (0xFB1D, 0xFDFF), (0xFE70, 0xFEFF))
_INLINE_FORMULA_RE = re.compile(r"(?<!\$)\$([^$]+)\$(?!\$)")
MITEX_PACKAGE = "@preview/mitex:0.2.7"


def _is_rtl_char(char: str) -> bool:
    code = ord(char)
    return any(start <= code <= end for start, end in _RTL_RANGES)


def _is_rtl_paragraph(text: str) -> bool:
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return False
    ratio = sum(_is_rtl_char(char) for char in letters) / len(letters)
    first_letter = next((char for char in text if char.isalpha()), None)
    if first_letter is None:
        return False
    if _is_rtl_char(first_letter):
        return ratio >= 0.2
    return ratio > 0.4


def _typst_string(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


# Characters that start Typst syntax in markup: a reference (@), a label (<>),
# code (#), math ($), raw text (`), a non-breaking space (~) or a content
# block ([]). Plain text holding them, such as a "@channel" handle in a title,
# must stay text: on 2026-11-04 one made Typst look for a missing label and
# the PDF was never made. Markdown's _ and * emphasis is kept, but an
# underscore inside a word (snake_case) is text, as in Markdown.
_MARKUP_SPECIAL_RE = re.compile(r'([\\"#@<>$`~\[\]])')
_IN_WORD_UNDERSCORE_RE = re.compile(r"(?<=\w)_(?=\w)")


def _markup_text(value: str) -> str:
    escaped = _MARKUP_SPECIAL_RE.sub(r"\\\1", value)
    return _IN_WORD_UNDERSCORE_RE.sub(r"\\_", escaped)


def _formula(value: str, *, raw: bool) -> str:
    if raw:
        return f'#text("{_typst_string(value)}")'
    return f'#mitex("{_typst_string(value)}")'


def _inline(value: str, *, raw_formulas: bool) -> str:
    parts = _INLINE_FORMULA_RE.split(value)
    output: list[str] = []
    for index, part in enumerate(parts):
        output.append(
            _formula(part, raw=raw_formulas) if index % 2 else _markup_text(part)
        )
    return "".join(output)


def emit_markdown(  # ruff: ignore[complex-structure]
    markdown: str,
    *,
    image_paths: dict[str, Path] | None = None,
    raw_formulas: bool = False,
) -> str:
    """Convert headings, text, lists, tables, code, images, and formulas."""
    paths = image_paths or {}
    lines = [f'#import "{MITEX_PACKAGE}": mitex', ""] if not raw_formulas else []
    source_lines = markdown.replace("\r\n", "\n").splitlines()
    i = 0
    while i < len(source_lines):
        line = source_lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        if stripped.startswith("```"):
            code: list[str] = []
            i += 1
            while i < len(source_lines) and not source_lines[i].strip().startswith(
                "```"
            ):
                code.append(source_lines[i])
                i += 1
            i += 1
            lines.append(f"```\n{chr(10).join(code)}\n```")
            continue
        if stripped == "$$":
            formula: list[str] = []
            i += 1
            while i < len(source_lines) and source_lines[i].strip() != "$$":
                formula.append(source_lines[i])
                i += 1
            i += 1
            lines.append(_formula("\n".join(formula), raw=raw_formulas))
            continue
        heading = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if heading:
            prefix = "=" * len(heading.group(1))
            lines.append(
                f"{prefix} {_inline(heading.group(2), raw_formulas=raw_formulas)}"
            )
            i += 1
            continue
        image = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", stripped)
        if image:
            caption, source = image.groups()
            path = paths.get(source.strip())
            if path:
                lines.append(
                    f'#align(center)[#image("{_typst_string(path.as_posix())}")]'
                )
            if caption:
                lines.append(f"_({_markup_text(caption)})_")
            i += 1
            continue
        if (
            stripped.startswith("|")
            and i + 1 < len(source_lines)
            and "|" in source_lines[i + 1]
        ):
            table_rows: list[list[str]] = []
            while i < len(source_lines) and source_lines[i].strip().startswith("|"):
                cells = [
                    cell.strip()
                    for cell in source_lines[i].strip().strip("|").split("|")
                ]
                if not all(set(cell) <= set("-: ") for cell in cells):
                    table_rows.append(cells)
                i += 1
            columns = max((len(row) for row in table_rows), default=1)
            cells = [
                f"[{_inline(cell, raw_formulas=raw_formulas)}]"
                for row in table_rows
                for cell in row
            ]
            lines.append(f"#table(columns: {columns}, {', '.join(cells)})")
            continue
        if re.match(r"^\s*[-*+]\s+", line) or re.match(r"^\s*\d+[.)]\s+", line):
            ordered = bool(re.match(r"^\s*\d+[.)]\s+", line))
            marker = "+" if ordered else "-"
            item = re.sub(r"^\s*(?:[-*+]|\d+[.)])\s+", "", line)
            lines.append(f"{marker} {_inline(item, raw_formulas=raw_formulas)}")
            i += 1
            continue
        paragraph = [stripped]
        i += 1
        while (
            i < len(source_lines)
            and source_lines[i].strip()
            and not re.match(
                r"^(#{1,6})\s|^!\[|^\$\$?$|^```|^\s*[-*+]\s+|^\s*\d+[.)]\s+|^\s*\|",
                source_lines[i].strip(),
            )
        ):
            paragraph.append(source_lines[i].strip())
            i += 1
        text = " ".join(paragraph)
        body = _inline(text, raw_formulas=raw_formulas)
        lines.append(f"#text(dir: rtl)[{body}]" if _is_rtl_paragraph(text) else body)
    return "\n\n".join(lines) + "\n"
