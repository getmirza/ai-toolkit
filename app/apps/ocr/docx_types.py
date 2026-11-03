"""
Typing helpers for python-docx: factory vs class, and OOXML node Protocol.

Protocol method names must match python-docx oxml helpers (get_or_add_pPr).
"""

# ruff: file-ignore[undocumented-public-method, invalid-function-name]

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol

from docx.section import Section as DocxSection
from docx.section import _BaseHeaderFooter as HeaderFooterPart
from docx.styles.style import ParagraphStyle as DocxStyle
from docx.table import Table as DocxTable
from docx.table import _Row as DocxTableRow
from docx.text.paragraph import Paragraph as DocxParagraph
from docx.text.run import Run as DocxRun


class OxmlNode(Protocol):
    """XML element produced by python-docx ``OxmlElement`` / ``parse_xml``."""

    text: str | None
    tag: object
    xml: str

    def append(self, child: object) -> object: ...
    def set(self, key: str, value: str) -> None: ...
    def get(self, key: str, default: str | None = None) -> str | None: ...
    def find(self, path: str) -> OxmlNode | None: ...
    def findall(self, path: str) -> list[OxmlNode]: ...
    def remove(self, child: object) -> None: ...
    def insert_element_before(self, elm: object, *tags: str) -> None: ...
    def get_or_add_pPr(self) -> OxmlNode: ...
    def get_or_add_rPr(self) -> OxmlNode: ...
    def get_or_add_rFonts(self) -> OxmlNode: ...
    def get_or_add_sz(self) -> OxmlNode: ...
    def get_or_add_trPr(self) -> OxmlNode: ...
    def get_or_add_rtl(self) -> OxmlNode: ...
    def iter(self, tag: object | None = None) -> Iterator[OxmlNode]: ...


class OxmlParent(Protocol):
    """Body or other parent that can append child XML nodes."""

    def append(self, child: object) -> object: ...


__all__ = [
    "DocxParagraph",
    "DocxRun",
    "DocxSection",
    "DocxStyle",
    "DocxTable",
    "DocxTableRow",
    "HeaderFooterPart",
    "OxmlNode",
    "OxmlParent",
]
