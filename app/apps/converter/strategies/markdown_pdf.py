"""Markdown to PDF conversion strategy using Typst."""

from __future__ import annotations

import logging
import re
import tempfile
from pathlib import Path

from apps.artifacts.enums import ArtifactFormat
from apps.converter.registry import register

from ..markdown_assets import resolve_markdown_images_to_bytes
from ..typst.compiler import TypstCompileError, compile_typst
from ..typst.emitter import emit_markdown

logger = logging.getLogger(__name__)


def compile_markdown_to_pdf(markdown: str, *, title: str = "") -> bytes:
    """Compile Markdown through a temporary Typst workspace."""
    source = markdown
    if title and not re.search(r"^#\s+", source, re.MULTILINE):
        source = f"# {title}\n\n{source}"
    images = resolve_markdown_images_to_bytes(source)
    formula_count = len(re.findall(r"\$[^$]+\$|\$\$", source))
    with tempfile.TemporaryDirectory(prefix="markdown-typst-") as temp_dir:
        workdir = Path(temp_dir)
        image_paths: dict[str, Path] = {}
        for index, (url, data) in enumerate(images.items(), start=1):
            path = workdir / "assets" / f"image_{index}.png"
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(data)
            image_paths[url] = Path("assets") / path.name
        typst_path = workdir / "document.typ"
        output_path = workdir / "document.pdf"
        typst_path.write_text(
            emit_markdown(source, image_paths=image_paths), encoding="utf-8"
        )
        try:
            compile_typst(typst_path, output_path, workdir=workdir)
        except TypstCompileError:
            typst_path.write_text(
                emit_markdown(source, image_paths=image_paths, raw_formulas=True),
                encoding="utf-8",
            )
            compile_typst(typst_path, output_path, workdir=workdir)
        result = output_path.read_bytes()
    logger.info(
        "task.convert.manual_verify format=pdf image_count=%d "
        "formula_count=%d engine=typst",
        len(images),
        formula_count,
    )
    return result


def markdown_bytes_to_pdf(source_bytes: bytes, *, title: str = "") -> bytes:
    """Convert UTF-8 markdown bytes to a PDF document."""
    markdown = source_bytes.decode("utf-8", errors="replace")
    return markdown_text_to_pdf(markdown, title=title)


def markdown_text_to_pdf(markdown: str, *, title: str = "") -> bytes:
    """Convert a Markdown string to PDF bytes via Typst."""
    return compile_markdown_to_pdf(markdown, title=title)


register(
    ArtifactFormat.markdown,
    ArtifactFormat.pdf,
    markdown_bytes_to_pdf,
    name="markdown_pdf",
)
