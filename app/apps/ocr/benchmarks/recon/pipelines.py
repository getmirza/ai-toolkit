"""
The pipelines the rebuild benchmark can run, each turning a source PDF into Word.

Every pipeline gets the same three inputs: the PDF bytes, the model to use,
and a client that records every model call (tokens, cost, time). Each run
returns several Word files, because one pipeline can deliver Word in
different ways and each way is scored on its own:

- ``word``   the pipeline's own Word (flowing text, real headings and tables)
- ``layout`` the pipeline's own Word with every element at its source position
- ``site``   Markdown -> converter -> Word: what the site delivers today

To add a pipeline: write one ``async def run_x(pdf, model, client, workdir)``
returning ``Rebuild`` and add it to ``PIPELINES``.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

from apps.ocr.document_intelligence import markdown_parser
from apps.ocr.document_intelligence.elements import ChatJsonClient


@dataclass
class Rebuild:
    """What one pipeline run produced."""

    outputs: dict[str, bytes] = field(default_factory=dict)
    pages: int = 0
    failed_pages: list[int] = field(default_factory=list)


def _site_docx(markdown: str, output_dir: Path) -> bytes:
    """
    Markdown -> Word the way the site does it.

    Production uploads the pictures and links them by URL; the converter then
    downloads them. Here the same link form points at the local file.
    """
    from apps.artifacts.enums import ArtifactFormat
    from apps.converter.services import render_markdown_to_format

    linked = re.sub(
        r"\]\((assets/[^)]+)\)",
        lambda m: f"](http://local{output_dir / m.group(1)})",
        markdown,
    )
    markdown_parser.fetch_http_image_bytes = lambda url, *a, **k: Path(
        url.removeprefix("http://local")
    ).read_bytes()
    return render_markdown_to_format(linked, target_format=ArtifactFormat.docx)


PRODUCTION = "production"  # model name meaning: the chain production uses


async def _run_pipeline(pdf: bytes, workdir: Path, **pipeline_args: object) -> Rebuild:
    """Run DocumentIntelligencePipeline once and collect all three Word files."""
    if pipeline_args.get("page_models") == [PRODUCTION]:
        del pipeline_args["page_models"]
    if pipeline_args.get("vlm_model") == PRODUCTION:
        del pipeline_args["vlm_model"]
    from apps.ocr.document_intelligence.pipeline import DocumentIntelligencePipeline
    from apps.ocr.document_intelligence.renderers.docx_absolute import (
        render_docx_absolute,
    )

    pipe = DocumentIntelligencePipeline(output_dir=workdir, **pipeline_args)
    try:
        result = await pipe.process(BytesIO(pdf), "source.pdf")
        layout = render_docx_absolute(result.document_ast, pdf_data=pdf).getvalue()
        return Rebuild(
            outputs={
                "word": result.docx_bytes,
                "layout": layout,
                "site": _site_docx(result.markdown, result.output_dir),
            },
            pages=len(result.stats.pages),
            failed_pages=[p.page_number for p in result.stats.pages if p.failed],
        )
    finally:
        pipe.cleanup()


async def run_element(
    pdf: bytes, model: str, client: ChatJsonClient, workdir: Path
) -> Rebuild:
    """Layout detection (Paddle), then one model call per detected element."""
    return await _run_pipeline(
        pdf, workdir, mode="element", vlm_model=model, openrouter_client=client
    )


async def run_page(
    pdf: bytes, model: str, client: ChatJsonClient, workdir: Path
) -> Rebuild:
    """One model call per page; the model marks pictures, header and footer."""
    return await _run_pipeline(
        pdf, workdir, mode="page", page_models=[model], openrouter_client=client
    )


async def run_native(
    pdf: bytes, model: str, client: ChatJsonClient, workdir: Path
) -> Rebuild:
    """
    Word-made PDF pages rebuilt from their own text, fonts and lines (no OCR).

    Scanned pages in the same file fall back to page mode with ``model``.
    """
    return await _run_pipeline(
        pdf, workdir, mode="native", page_models=[model], openrouter_client=client
    )


async def run_comic(
    pdf: bytes, model: str, client: ChatJsonClient, workdir: Path
) -> Rebuild:
    """Page mode with the comic prompt: panels placed, bubble text after each."""
    return await _run_pipeline(
        pdf, workdir, mode="comic", page_models=[model], openrouter_client=client
    )


PipelineFn = Callable[[bytes, str, ChatJsonClient, Path], Awaitable[Rebuild]]

PIPELINES: dict[str, PipelineFn] = {
    "element": run_element,
    "page": run_page,
    "native": run_native,
    "comic": run_comic,
}
