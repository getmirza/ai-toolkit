"""Markdown to DOCX conversion strategy."""

from __future__ import annotations

import logging
import re

from apps.artifacts.enums import ArtifactFormat
from apps.converter.registry import register
from apps.ocr.document_intelligence.markdown_parser import parse_markdown
from apps.ocr.document_intelligence.renderers.docx import render_docx

logger = logging.getLogger(__name__)


def markdown_bytes_to_docx(source_bytes: bytes, *, title: str = "") -> bytes:
    """Convert UTF-8 markdown bytes to a DOCX document."""
    markdown = source_bytes.decode("utf-8", errors="replace")
    return markdown_text_to_docx(markdown, title=title)


def markdown_text_to_docx(markdown: str, *, title: str = "") -> bytes:
    """Convert a markdown string to DOCX bytes via the shared DI renderer."""
    ast = parse_markdown(markdown, title=title)
    result = render_docx(ast).getvalue()
    nodes = [node for page in ast.pages for node in page.nodes]
    logger.info(
        "task.convert.manual_verify format=docx image_count=%d "
        "formula_count=%d engine=docx",
        sum(node.asset_bytes is not None for node in nodes),
        len(re.findall(r"\$[^$]+\$|\$\$", markdown)),
    )
    return result


register(
    ArtifactFormat.markdown,
    ArtifactFormat.docx,
    markdown_bytes_to_docx,
    name="markdown_docx",
)
