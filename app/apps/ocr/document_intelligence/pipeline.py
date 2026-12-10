"""
Document Intelligence Pipeline orchestrator.

Wires the independent stages together:
Loader -> Layout Detection -> Element Processing (OCR/VLM) -> Reading Order ->
Document AST -> Markdown/Word Renderers -> Asset Manager.

Runs entirely on CPU today. The layout backend (LayoutDetector) and the VLM
client (ElementProcessor) are the two points designed to later be swapped for
calls to an external GPU service without touching the rest of the pipeline.
"""

from __future__ import annotations

import asyncio
import logging
import tempfile
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Literal

import pymupdf
from PIL import Image

from apps.ocr import checkpoint_store
from apps.ocr.pipeline.normalization import (
    normalize_persian,
    restore_thousands_separator,
)

from .assets import Asset, AssetManager
from .ast import ASTNode, DocumentAST, PageAST, build_ast, build_document_ast
from .elements import ChatJsonClient, ElementProcessor, ProcessedElement
from .layout import VISUAL_TYPES, LayoutDetector, LayoutElement, LayoutType
from .loader import Document, Page, load_document, release_freed_memory
from .markdown_parser import parse_markdown
from .native.formulas import clean_latex
from .native.page import is_native_page, read_native_page
from .page_figures import (
    FindsPictures,
    LayoutBusyError,
    LayoutPausedError,
    draw_tags,
    pdf_pictures,
    shared_finder,
    tags_to_markers,
)
from .page_markers import PageMarkers, PictureBox, placeholder, split_markers
from .page_reader import PageReader
from .reading_order import ReadingOrderResolver
from .renderers.docx import render_docx
from .renderers.docx_absolute import render_docx_absolute
from .renderers.markdown import render_markdown
from .structure.paragraph_merge import merge_paragraphs
from .structure.table_continuation import merge_table_continuations

DocxMode = Literal["semantic", "visual"]
ProgressCallback = Callable[[int, int], Awaitable[None]]

logger = logging.getLogger(__name__)

# Comic mode renders pieces near their source resolution (see __init__).
COMIC_DPI = 96


def _node_to_dict(node: ASTNode) -> dict:
    return {
        "type": node.type.value,
        "text": node.text,
        "html": node.html,
        "latex": node.latex,
        "caption": node.caption,
        "description": node.description,
        "chart_data": node.chart_data,
        "asset_path": node.asset_path,
        "children": [_node_to_dict(c) for c in node.children],
        "page_number": node.page_number,
        "level": node.level,
        "rows": node.rows,
        "cell_merges": [list(m) for m in node.cell_merges],
        "confidence": node.confidence,
        "bbox": list(node.bbox),
        "ordered": node.ordered,
        "repeat_header_row": node.repeat_header_row,
        "marked": node.marked,
        "font": node.font,
        "font_size": node.font_size,
        "bold": node.bold,
        "color": node.color,
        "align": node.align,
        "line_pitch_pt": node.line_pitch_pt,
    }


def _node_from_dict(data: dict) -> ASTNode:
    return ASTNode(
        type=LayoutType(data["type"]),
        text=data.get("text", ""),
        html=data.get("html", ""),
        latex=data.get("latex", ""),
        caption=data.get("caption", ""),
        description=data.get("description", ""),
        chart_data=data.get("chart_data"),
        asset_path=data.get("asset_path", ""),
        children=[_node_from_dict(c) for c in data.get("children", [])],
        page_number=data.get("page_number", 1),
        level=data.get("level", 0),
        rows=data.get("rows", []),
        cell_merges=[tuple(m) for m in data.get("cell_merges", [])],
        confidence=data.get("confidence", 0.0),
        bbox=tuple(data.get("bbox", (0.0, 0.0, 0.0, 0.0))),
        ordered=data.get("ordered", False),
        repeat_header_row=data.get("repeat_header_row", False),
        marked=data.get("marked", False),
        font=data.get("font", ""),
        font_size=data.get("font_size", 0.0),
        bold=data.get("bold", False),
        color=data.get("color", ""),
        align=data.get("align", ""),
        line_pitch_pt=data.get("line_pitch_pt", 0.0),
    )


def _page_to_checkpoint(page_ast: PageAST, page_stat: PageStats) -> dict:
    """
    Serialize one page's AST + stats for Redis.

    Only text/structure is checkpointed. Visual assets (figures/charts) are
    written to files under this pipeline instance's own temp output_dir via
    AssetManager, which doesn't survive a process crash -- a page resumed
    from checkpoint after a crash keeps its full text but loses any figure
    it contained. Fixing that would mean checkpointing asset image bytes
    too, not just page text/structure; left as a known, documented gap.
    """
    return {
        "page_ast": {
            "page_number": page_ast.page_number,
            "nodes": [_node_to_dict(n) for n in page_ast.nodes],
            "page_width": page_ast.page_width,
            "page_height": page_ast.page_height,
            "page_dpi": page_ast.page_dpi,
            "column_count": page_ast.column_count,
        },
        "page_stat": {
            "page_number": page_stat.page_number,
            "layout_time": page_stat.layout_time,
            "vlm_time": page_stat.vlm_time,
            "elements": page_stat.elements,
            "failed": page_stat.failed,
            "error": page_stat.error,
        },
    }


def _page_from_checkpoint(data: dict) -> tuple[PageAST, PageStats]:
    pa = data["page_ast"]
    ps = data["page_stat"]
    page_ast = PageAST(
        page_number=pa["page_number"],
        nodes=[_node_from_dict(n) for n in pa["nodes"]],
        page_width=pa.get("page_width", 0.0),
        page_height=pa.get("page_height", 0.0),
        page_dpi=pa.get("page_dpi", 300.0),
        column_count=pa.get("column_count", 1),
    )
    page_stat = PageStats(
        page_number=ps["page_number"],
        layout_time=ps["layout_time"],
        vlm_time=ps["vlm_time"],
        elements=ps.get("elements", []),
        failed=ps.get("failed", False),
        error=ps.get("error"),
    )
    return page_ast, page_stat


# Local PaddleOCR is CPU bound: one page at a time, so a rescue never takes the
# cores the cloud-read pages of other tasks still need.
_LOCAL_OCR_LOCK = asyncio.Lock()


async def _read_locally(image: Image.Image) -> str | None:
    """Read ``image`` with the in-process PaddleOCR (plain text, no layout)."""
    from apps.ocr.paddle_ocr_services import _predict_single_image

    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=90)
    async with _LOCAL_OCR_LOCK:
        return await asyncio.to_thread(_predict_single_image, buffer)


@dataclass
class PageStats:
    """Represent PageStats."""

    page_number: int
    layout_time: float
    vlm_time: float
    elements: list[dict] = field(default_factory=list)
    failed: bool = False
    error: str | None = None
    # Read by local PaddleOCR because no cloud model could (weaker, no tables).
    degraded: bool = False


@dataclass
class PipelineStats:
    """Represent PipelineStats."""

    pages: list[PageStats] = field(default_factory=list)
    render_time: float = 0.0
    total_time: float = 0.0


@dataclass
class PipelineResult:
    """Represent PipelineResult."""

    markdown: str
    docx_bytes: bytes
    output_dir: Path
    assets: list[Asset]
    stats: PipelineStats
    document_ast: DocumentAST


def _placeholder_index(node: ASTNode, count: int) -> int | None:
    """Return the picture index a placeholder paragraph stands for, else None."""
    if node.type != LayoutType.paragraph:
        return None
    for index in range(count):
        if node.text.strip() == placeholder(index):
            return index
    return None


def _region_nodes(marked: PageMarkers, image: Image.Image) -> list[ASTNode]:
    """Header and footer nodes for the lines the page reader marked."""
    width, height = image.size
    top = (0.0, 0.0, float(width), height * 0.05)
    bottom = (0.0, height * 0.95, float(width), float(height))
    headers = [
        ASTNode(type=LayoutType.header, text=text, bbox=top, marked=True)
        for text in marked.headers
    ]
    footers = [
        ASTNode(type=LayoutType.footer, text=text, bbox=bottom, marked=True)
        for text in marked.footers
    ]
    return headers + footers


def summarize_stats(stats: PipelineStats, include_elements: bool = False) -> dict:
    """
    Compact, Mongo-friendly summary of per-page timing/confidence.

    Full per-element detail is always available in logs; it's only embedded
    here when ``include_elements`` is set (Settings.ocr_di_output_debug).
    """
    pages_summary = []
    failed_pages: list[int] = []
    for p in stats.pages:
        # Not every element has a confidence (a native text page has none);
        # a stats summary must never fail a task whose pages were all read.
        confidences = [
            e["confidence"] for e in p.elements if e.get("confidence") is not None
        ]
        entry = {
            "page_number": p.page_number,
            "layout_time": round(p.layout_time, 3),
            "vlm_time": round(p.vlm_time, 3),
            "element_count": len(p.elements),
            "avg_confidence": round(sum(confidences) / len(confidences), 3)
            if confidences
            else None,
            "failed": p.failed,
            "degraded": p.degraded,
        }
        if p.failed:
            failed_pages.append(p.page_number)
        if include_elements:
            entry["elements"] = p.elements
        pages_summary.append(entry)
    return {
        "pages": pages_summary,
        "render_time": round(stats.render_time, 3),
        "total_time": round(stats.total_time, 3),
        "failed_pages": failed_pages,
    }


class DocumentIntelligencePipeline:
    """Orchestrates the full Document Loader -> Renderers pipeline for one document."""

    def __init__(
        self,
        dpi: int | None = None,
        confidence_threshold: float | None = None,
        padding_ratio: float | None = None,
        iou_threshold: float | None = None,
        max_concurrent_vlm: int | None = None,
        max_concurrent_pages: int | None = None,
        vlm_model: str | None = None,
        openrouter_client: ChatJsonClient | None = None,
        output_dir: str | Path | None = None,
        mode: str | None = None,
        page_models: list[str] | None = None,
        picture_finder: FindsPictures | None = None,
    ) -> None:
        """Initialize the instance."""
        from server.config import Settings

        self.mode = (mode or Settings.ocr_di_mode or "element").lower()
        self.page_reader = (
            PageReader(
                page_models or Settings.ocr_page_models,
                client=openrouter_client,
                max_side=Settings.ocr_page_max_side,
                # Comic mode is page mode with the panel-and-bubble prompt.
                prompt="comic" if self.mode == "comic" else "page",
            )
            if self.mode in ("page", "native", "comic")
            else None
        )
        # Page and native modes find pictures with a layout model; comic mode
        # keeps its own prompt, which places pictures itself.
        if self.mode not in ("page", "native"):
            picture_finder = None
        elif picture_finder is None and Settings.ocr_page_figures:
            picture_finder = shared_finder()
        self.picture_finder = picture_finder
        # Comic pieces are pictures at screen resolution (a webtoon strip is
        # 780 px wide); 300 DPI blew them up 4x into a 183 MB Word file.
        default_dpi = COMIC_DPI if self.mode == "comic" else Settings.ocr_pipeline_dpi
        self.dpi = dpi or default_dpi
        self.output_dir = (
            Path(output_dir)
            if output_dir
            else Path(tempfile.mkdtemp(prefix="di_output_"))
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        # Native mode: the source PDF, opened once, read page by page.
        self._native_pdf: pymupdf.Document | None = None
        # Page/native mode with pictures: the source PDF, for its own pictures.
        self._source_pdf: pymupdf.Document | None = None

        self.layout_detector = LayoutDetector(
            confidence_threshold=(
                confidence_threshold
                if confidence_threshold is not None
                else Settings.ocr_layout_confidence_threshold
            ),
            padding_ratio=(
                padding_ratio
                if padding_ratio is not None
                else Settings.ocr_di_crop_padding_ratio
            ),
            iou_threshold=(
                iou_threshold
                if iou_threshold is not None
                else Settings.ocr_di_iou_threshold
            ),
        )
        self.element_processor = ElementProcessor(
            vlm_model=vlm_model, openrouter_client=openrouter_client
        )
        self.reading_order = ReadingOrderResolver()
        self.asset_manager = AssetManager(
            self.output_dir, photo_jpeg=self.mode == "comic"
        )
        self.max_concurrent_vlm = (
            max_concurrent_vlm
            if max_concurrent_vlm is not None
            else Settings.ocr_di_max_concurrent_vlm
        )
        # Bounds how many pages may be processed "in flight" concurrently.
        # Layout detection itself stays serialized per document (see
        # ``_detect_layout`` / ``_layout_lock`` below -- the underlying
        # PaddleX predictor is not safe for concurrent inference calls on one
        # shared instance), but this lets each page's downstream VLM/HTTP
        # element-extraction step overlap with other pages' layout detection
        # and VLM calls instead of the whole document running strictly
        # page-by-page.
        self.max_concurrent_pages = (
            max_concurrent_pages
            if max_concurrent_pages is not None
            else Settings.ocr_di_max_concurrent_pages
        )
        # Serializes calls into the shared LayoutDetector instance across
        # concurrently-running pages of *this* document -- see
        # ``_detect_layout`` for why that's necessary.
        self._layout_lock = asyncio.Lock()

    async def process(
        self,
        file_bytes: BytesIO,
        filename: str,
        mode: DocxMode = "semantic",
        on_page_done: ProgressCallback | None = None,
        task_uid: str | None = None,
    ) -> PipelineResult:
        """
        Run the full pipeline on a PDF/image and return markdown + docx + assets.

        ``mode="semantic"`` (default) produces a flowing, fully-editable Word
        document built from real Paragraph/Heading/Table/Section objects —
        no Text Box or Shape for normal content. ``mode="visual"`` instead
        reproduces the source page's visual layout by placing each element
        in an absolutely-positioned floating text box; it trades editability
        for closer visual fidelity and is meant for forms/brochures, not as
        the default output.

        ``on_page_done``, if given, is awaited after every page (successful
        or not) with ``(completed_pages, total_pages)`` -- callers use it to
        report progress on long documents. A failing callback must not abort
        the document, so exceptions from it are only logged.

        ``task_uid``, if given, checkpoints each page's AST to Redis as it
        completes and reuses any checkpoint left by an earlier run of the
        same content (crashed or failed) instead of reprocessing that page -- see
        ``_page_to_checkpoint`` for what is (and isn't) preserved.

        Pages run with bounded concurrency (``self.max_concurrent_pages``):
        layout detection is serialized across pages (one shared
        ``LayoutDetector`` instance, not safe for concurrent inference calls
        -- see ``_detect_layout``), but each page's VLM/HTTP element
        extraction overlaps with other pages' layout detection and VLM
        calls, so wall-clock time is no longer ``sum(page_time)``.
        ``completed_pages`` passed to ``on_page_done`` therefore reflects
        pages finished so far (completion order), not submission order --
        still monotonic, never double-counted, never regresses.
        """
        t_start = time.time()
        file_bytes.seek(0)
        file_bytes.name = filename
        document: Document = load_document(file_bytes, dpi=self.dpi)
        if self.mode == "native" and document.pdf_data:
            self._native_pdf = pymupdf.open(stream=document.pdf_data, filetype="pdf")
        if self.picture_finder is not None and document.pdf_data:
            self._source_pdf = self._native_pdf or pymupdf.open(
                stream=document.pdf_data, filetype="pdf"
            )
        total_pages = len(document.pages)
        checkpoints = await checkpoint_store.load_pages(task_uid) if task_uid else {}

        page_semaphore = asyncio.Semaphore(max(1, self.max_concurrent_pages))
        completed_lock = asyncio.Lock()
        completed_count = 0
        page_results: list[tuple[PageAST, PageStats] | None] = [None] * total_pages

        async def _run_page(index: int, page: Page) -> None:
            nonlocal completed_count

            cached = checkpoints.get(page.page_number)
            if cached is not None:
                page_ast, page_stat = _page_from_checkpoint(cached)
            else:
                async with page_semaphore:
                    page_ast, page_stat = await self._attempt_page(page)
                await self._checkpoint(task_uid, page, (page_ast, page_stat))
            page_results[index] = (page_ast, page_stat)

            async with completed_lock:
                completed_count += 1
                current = completed_count

            if on_page_done is not None:
                try:
                    await on_page_done(current, total_pages)
                except Exception:
                    logger.exception(
                        "Progress callback failed on page %d/%d; continuing",
                        current,
                        total_pages,
                    )

        await asyncio.gather(
            *(_run_page(i, page) for i, page in enumerate(document.pages))
        )

        await self._retry_failed_pages(document.pages, page_results, task_uid)
        await self._rescue_failed_pages(document.pages, page_results)

        page_asts = [result[0] for result in page_results if result is not None]
        page_stats = [result[1] for result in page_results if result is not None]

        asset_map = {a.path: a.rel_path for a in self.asset_manager.get_assets()}
        document_ast = build_document_ast(page_asts, asset_map)
        # Merge adjacent same-page paragraph blocks that are really one
        # paragraph split by layout detection, before any renderer sees
        # them -- see structure/paragraph_merge.py.
        document_ast = merge_paragraphs(document_ast)
        # Merge a table cut off at the bottom of one page with its
        # continuation at the top of the next into one logical table --
        # see structure/table_continuation.py.
        document_ast = merge_table_continuations(document_ast)

        t_render = time.time()
        markdown = render_markdown(document_ast)
        docx_buf = (
            render_docx(document_ast, pdf_data=document.pdf_data)
            if mode == "semantic"
            else render_docx_absolute(document_ast, pdf_data=document.pdf_data)
        )
        render_time = time.time() - t_render

        docx_bytes = docx_buf.getvalue()
        (self.output_dir / "document.md").write_text(markdown, encoding="utf-8")
        (self.output_dir / "document.docx").write_bytes(docx_bytes)

        stats = PipelineStats(
            pages=page_stats, render_time=render_time, total_time=time.time() - t_start
        )
        self._log_stats(stats)

        return PipelineResult(
            markdown=markdown,
            docx_bytes=docx_bytes,
            output_dir=self.output_dir,
            assets=self.asset_manager.get_assets(),
            stats=stats,
            document_ast=document_ast,
        )

    async def _attempt_page(self, page: Page) -> tuple[PageAST, PageStats]:
        """Render and read one page; a failure is returned, not raised."""
        try:
            # Render inside the caller's semaphore and drop right after, so
            # only max_concurrent_pages images are in memory.
            native = self._native_page(page)
            if native is not None:
                return await self._read_native(page, native)
            await asyncio.to_thread(page.ensure_image)
            return await self._process_page(page)
        except Exception as exc:
            # Each element call already retries transient failures (see
            # ElementProcessor._call_with_retry); reaching here means retries
            # were exhausted or the page did not render. One unlucky page must
            # not discard every other page's work: isolate it, and let
            # _retry_failed_pages try it again.
            logger.warning(
                "Page %d failed after retries; skipping it, continuing",
                page.page_number,
                exc_info=True,
            )
            return (
                PageAST(page_number=page.page_number, nodes=[]),
                PageStats(
                    page_number=page.page_number,
                    layout_time=0.0,
                    vlm_time=0.0,
                    failed=True,
                    error=f"{type(exc).__name__}: {exc}"[:300],
                ),
            )
        finally:
            page.release_image()
            release_freed_memory()

    @staticmethod
    async def _checkpoint(
        task_uid: str | None, page: Page, result: tuple[PageAST, PageStats]
    ) -> None:
        """
        Checkpoint a finished page; a failed page never is.

        A resumed run must try a failed page again, not reload the failure
        (2026-10-29: 104 of 117 pages came back empty and the task was still
        marked completed and charged).
        """
        if task_uid and not result[1].failed and not result[1].degraded:
            await checkpoint_store.save_page(
                task_uid, page.page_number, _page_to_checkpoint(*result)
            )

    async def _retry_failed_pages(
        self,
        pages: list[Page],
        page_results: list[tuple[PageAST, PageStats] | None],
        task_uid: str | None,
    ) -> None:
        """
        Try every failed page once more, one at a time, in place.

        The failures seen in production were transient (PDFium "Failed to
        load page" while other pages rendered, provider errors); one page
        alone avoids whatever the concurrent first pass ran into.
        """
        for index, page in enumerate(pages):
            result = page_results[index]
            if result is None or not result[1].failed:
                continue
            logger.info("Page %d: second attempt", page.page_number)
            retried = await self._attempt_page(page)
            await self._checkpoint(task_uid, page, retried)
            page_results[index] = retried

    async def _rescue_failed_pages(
        self,
        pages: list[Page],
        page_results: list[tuple[PageAST, PageStats] | None],
    ) -> None:
        """
        Read each page no cloud model could with local PaddleOCR, in place.

        The page is marked ``degraded`` (plain text, no tables, lower quality)
        and is never checkpointed, so a resumed task asks the cloud models
        again. A page local OCR cannot read either stays failed.
        """
        from server.config import Settings

        if not Settings.ocr_local_rescue:
            return
        for index, page in enumerate(pages):
            result = page_results[index]
            if result is None or not result[1].failed:
                continue
            rescued = await self._read_page_locally(page, result[1].error)
            if rescued is not None:
                page_results[index] = rescued

    async def _read_page_locally(
        self, page: Page, cloud_error: str | None
    ) -> tuple[PageAST, PageStats] | None:
        """Return the local reading of ``page``, or None when it has no text."""
        t0 = time.time()
        try:
            image = await asyncio.to_thread(page.ensure_image)
            text = await _read_locally(image)
            width, height = image.width, image.height
        except Exception:
            logger.warning(
                "Page %d: local OCR failed; the page stays unread",
                page.page_number,
                exc_info=True,
            )
            return None
        finally:
            page.release_image()
            release_freed_memory()
        text = normalize_persian((text or "").strip())
        if not text:
            return None
        logger.warning(
            "Page %d read by local OCR (cloud models failed: %s)",
            page.page_number,
            cloud_error,
        )
        node = ASTNode(
            type=LayoutType.paragraph, text=text, page_number=page.page_number
        )
        return (
            PageAST(
                page_number=page.page_number,
                nodes=[node],
                page_width=width,
                page_height=height,
                page_dpi=self.dpi,
            ),
            PageStats(
                page_number=page.page_number,
                layout_time=0.0,
                vlm_time=time.time() - t0,
                degraded=True,
                error=f"cloud: {cloud_error}"[:300],
            ),
        )

    async def _detect_layout(self, page: Page) -> list[LayoutElement]:
        """
        Run layout detection for one page, off the event loop and serialized.

        ``LayoutDetector.detect`` is a synchronous, blocking call into a
        PaddleX predictor (see ``layout.py``): ``BasePredictor.__call__``
        mutates shared, unsynchronized instance state (e.g.
        ``self.batch_sampler.batch_size``) on every invocation, and
        ``LayoutDetector._get_model`` lazily populates a plain (unlocked)
        dict the first time each model is used. Neither is safe to call
        concurrently from multiple threads/coroutines against the one
        ``LayoutDetector`` instance this pipeline owns, so calls are
        serialized with ``self._layout_lock`` -- moving the work to a
        thread (``asyncio.to_thread``) still keeps the event loop free for
        *other* pages' VLM/HTTP calls to overlap with whichever page
        currently holds the lock.
        """
        async with self._layout_lock:
            return await asyncio.to_thread(
                self.layout_detector.detect, page.image, page
            )

    @property
    def model_label(self) -> str:
        """The model (or page-mode chain) this pipeline reads pages with."""
        if self.page_reader is not None:
            return ",".join(self.page_reader.models)
        return self.element_processor.vlm_model

    async def _read_whole_page(self, page: Page) -> tuple[PageAST, PageStats]:
        """Page mode: one VLM call for the whole page, parsed into AST nodes."""
        assert self.page_reader is not None  # ruff: ignore[assert] -- page mode only
        image = page.ensure_image()
        t0 = time.time()
        pictures, source, reason = await self._find_pictures(image, page)
        layout_time = time.time() - t0
        tagged_image = None
        if pictures:
            try:
                tagged_image = await asyncio.to_thread(
                    draw_tags, image, pictures, self.page_reader.max_side
                )
            except Exception as exc:
                logger.warning(
                    "ocr.page_figures tagging failed page_id=%s page=%d error=%s",
                    page.id,
                    page.page_number,
                    type(exc).__name__,
                )
                pictures, reason = None, "tagging"
        if tagged_image is not None:
            reading = await self.page_reader.read(tagged_image, prompt="page_figures")
        else:
            reading = await self.page_reader.read(image)
        text = reading.markdown
        if self.picture_finder is not None:
            tagged = tags_to_markers(text, pictures or [])
            text = tagged.markdown
            log = logger.warning if pictures is None or tagged.missing else logger.info
            log(
                "ocr.page_figures page_id=%s page=%d source=%s layout_ms=%d "
                "found=%d placed=%d missing=%d unknown=%d fallback=%s reason=%s",
                page.id,
                page.page_number,
                source,
                round(layout_time * 1000),
                len(pictures or []),
                tagged.placed,
                tagged.missing,
                tagged.unknown,
                pictures is None,
                reason or "-",
            )
        marked = split_markers(text)
        body = restore_thousands_separator(marked.markdown)
        nodes = parse_markdown(body).pages[0].nodes
        nodes = self._place_pictures(nodes, marked, image, page.id)
        nodes = _region_nodes(marked, image) + nodes
        for node in nodes:
            node.page_number = page.page_number
        return (
            PageAST(
                page_number=page.page_number,
                nodes=nodes,
                page_width=page.width,
                page_height=page.height,
                page_dpi=page.dpi,
            ),
            PageStats(
                page_number=page.page_number,
                layout_time=layout_time,
                vlm_time=reading.duration,
                elements=[
                    {
                        "id": f"{page.id}_page",
                        "type": "page",
                        "confidence": 1.0,
                        "duration": round(reading.duration, 3),
                        "tokens": reading.tokens,
                        "model": reading.model,
                    }
                ],
            ),
        )

    async def _find_pictures(
        self, image: Image.Image, page: Page
    ) -> tuple[list[PictureBox] | None, str, str]:
        """
        Return the page's pictures, where they came from, and a fallback reason.

        A digital PDF page gives its own pictures (exact, no model). A scan
        or an image upload asks the layout model. Pictures are None when the
        layout model failed, was busy or is paused: the page is then read
        with the plain prompt. A page never fails because of layout.
        """
        if self.picture_finder is None:
            return [], "none", ""
        if self._source_pdf is not None and page.page_number <= len(self._source_pdf):
            try:
                pictures = pdf_pictures(self._source_pdf[page.page_number - 1])
            except Exception as exc:
                logger.warning(
                    "ocr.page_figures pdf pictures failed page_id=%s page=%d error=%s",
                    page.id,
                    page.page_number,
                    type(exc).__name__,
                )
                pictures = None
            if pictures is not None:
                return pictures, "pdf", ""
        try:
            return await self.picture_finder.find(image), "layout", ""
        except Exception as exc:
            reason = (
                "busy"
                if isinstance(exc, LayoutBusyError)
                else "paused"
                if isinstance(exc, LayoutPausedError)
                else "timeout"
                if isinstance(exc, TimeoutError)
                else "error"
            )
            logger.warning(
                "ocr.page_figures layout skipped page_id=%s page=%d reason=%s error=%s",
                page.id,
                page.page_number,
                reason,
                type(exc).__name__,
            )
            return None, "layout", reason

    def _native_page(self, page: Page) -> pymupdf.Page | None:
        """Return the source PDF page when native mode can rebuild it, else None."""
        if self._native_pdf is None:
            return None
        pdf_page = self._native_pdf[page.page_number - 1]
        return pdf_page if is_native_page(pdf_page) else None

    async def _read_native(
        self, page: Page, pdf_page: pymupdf.Page
    ) -> tuple[PageAST, PageStats]:
        """Native mode: rebuild a Word-made page from its own text, fonts and lines."""
        t0 = time.time()
        nodes = read_native_page(
            pdf_page, page.page_number, self.dpi, self.asset_manager, page.id
        )
        scale = self.dpi / 72
        layout_time = time.time() - t0
        t1 = time.time()
        for node in nodes:
            if node.type == LayoutType.formula:
                await self._read_formula(node)
            elif node.description and node.asset_path:
                await self._read_text_picture(node)
        vlm_time = time.time() - t1
        duration = layout_time + vlm_time
        return (
            PageAST(
                page_number=page.page_number,
                nodes=nodes,
                page_width=pdf_page.rect.width * scale,
                page_height=pdf_page.rect.height * scale,
                page_dpi=self.dpi,
            ),
            PageStats(
                page_number=page.page_number,
                layout_time=layout_time,
                vlm_time=vlm_time,
                elements=[
                    {
                        "id": f"{page.id}_native",
                        "type": "native",
                        "duration": round(duration, 3),
                    }
                ],
            ),
        )

    async def _read_formula(self, node: ASTNode) -> None:
        """
        Ask the page model for a formula's LaTeX; keep it as a picture otherwise.

        A formula the model cannot read stays on the page as its picture, so a
        missing model or a failed call never drops it.
        """
        if self.page_reader is not None:
            try:
                with Image.open(node.asset_path) as picture:
                    reading = await self.page_reader.ask(
                        picture.convert("RGB"), node.description, max_tokens=1024
                    )
                node.latex = clean_latex(reading.markdown)
            except Exception:
                logger.warning("Formula not read; keeping its picture", exc_info=True)
        node.description = ""
        if not node.latex:
            node.type = LayoutType.figure

    async def _read_text_picture(self, node: ASTNode) -> None:
        """
        Read a line the PDF cannot give (Nastaliq) from its picture.

        Kept as its picture when the model is missing or fails: the line is
        never dropped and never left as scrambled letters.
        """
        text = ""
        if self.page_reader is not None:
            try:
                with Image.open(node.asset_path) as picture:
                    reading = await self.page_reader.ask(
                        picture.convert("RGB"), node.description, max_tokens=512
                    )
                text = reading.markdown.strip()
            except Exception:
                logger.warning("Text picture not read; keeping it", exc_info=True)
        node.description = ""
        if text:
            node.text = text
            node.asset_path = ""
        else:
            node.type = LayoutType.figure
            node.text = ""

    def _place_pictures(
        self,
        nodes: list[ASTNode],
        marked: PageMarkers,
        image: Image.Image,
        page_id: str,
    ) -> list[ASTNode]:
        """Swap each picture placeholder paragraph for the cropped picture."""
        width, height = image.size
        pad = 0.01  # a little margin, so a tightly drawn box does not clip the edge
        out: list[ASTNode] = []
        for node in nodes:
            index = _placeholder_index(node, len(marked.pictures))
            if index is None:
                out.append(node)
                continue
            box = marked.pictures[index]
            bbox = (
                max(0.0, box.left - pad) * width,
                max(0.0, box.top - pad) * height,
                min(1.0, box.right + pad) * width,
                min(1.0, box.bottom + pad) * height,
            )
            crop = image.crop(tuple(int(v) for v in bbox))
            asset = self.asset_manager.save_image(
                crop, f"{page_id}_picture{index}", asset_type="figure"
            )
            out.append(
                ASTNode(type=LayoutType.figure, asset_path=asset.path, bbox=bbox)
            )
        return out

    async def _process_page(self, page: Page) -> tuple[PageAST, PageStats]:
        if self.page_reader is not None:
            return await self._read_whole_page(page)
        t0 = time.time()
        layout_elements = await self._detect_layout(page)
        layout_time = time.time() - t0

        if not layout_elements:
            logger.warning("Page %d: no layout elements detected", page.page_number)
            return (
                PageAST(page_number=page.page_number, nodes=[]),
                PageStats(
                    page_number=page.page_number, layout_time=layout_time, vlm_time=0.0
                ),
            )

        t1 = time.time()
        processed = await self._process_elements(layout_elements, page.image)
        vlm_time = time.time() - t1

        texts = {p.id: p.text for p in processed if p.text}
        ordered = self.reading_order.resolve(
            list(layout_elements), page.width, texts=texts
        )
        column_count = self.reading_order.detect_column_count(
            list(layout_elements), page.width
        )
        page_ast = build_ast(
            processed,
            ordered,
            page.page_number,
            page.width,
            page.height,
            page.dpi,
            column_count=column_count,
        )

        elem_stats = [
            {
                "id": p.id,
                "type": p.type.value,
                "confidence": p.confidence,
                "duration": round(p.vlm_duration, 3),
                "tokens": p.vlm_tokens,
            }
            for p in processed
        ]
        return (
            page_ast,
            PageStats(
                page_number=page.page_number,
                layout_time=layout_time,
                vlm_time=vlm_time,
                elements=elem_stats,
            ),
        )

    async def _process_elements(
        self, elements: list[LayoutElement], page_image: Image.Image
    ) -> list[ProcessedElement]:
        semaphore = asyncio.Semaphore(self.max_concurrent_vlm)

        async def _one(elem: LayoutElement) -> ProcessedElement:
            async with semaphore:
                processed = await self.element_processor.process(elem, page_image)
                if elem.type in VISUAL_TYPES:
                    crop = page_image.crop((
                        int(elem.padded_bbox[0]),
                        int(elem.padded_bbox[1]),
                        int(elem.padded_bbox[2]),
                        int(elem.padded_bbox[3]),
                    ))
                    asset_type = "chart" if elem.type == LayoutType.chart else "figure"
                    asset = self.asset_manager.save_image(
                        crop, elem.id, asset_type=asset_type
                    )
                    processed.asset_path = asset.path
                return processed

        return await asyncio.gather(*(_one(e) for e in elements))

    def _log_stats(self, stats: PipelineStats) -> None:
        for p in stats.pages:
            logger.info(
                "Page %d: layout=%.2fs vlm=%.2fs elements=%d",
                p.page_number,
                p.layout_time,
                p.vlm_time,
                len(p.elements),
            )
        logger.info("Render: %.2fs, total: %.2fs", stats.render_time, stats.total_time)
        sequential_estimate = sum(p.layout_time + p.vlm_time for p in stats.pages)
        logger.info(
            "Concurrency check: %d pages, wall-clock=%.2fs, "
            "sum-of-page-times=%.2fs, max_concurrent_pages=%d "
            "(wall-clock well under the sum confirms pages overlapped)",
            len(stats.pages),
            stats.total_time,
            sequential_estimate,
            self.max_concurrent_pages,
        )

    def cleanup(self) -> None:
        """
        Remove the temp layout-crop dir. The output dir (md/docx/assets) is.

        left for the caller to upload/persist and clean up itself.
        """
        self.layout_detector.cleanup()
        if self._source_pdf is not None and self._source_pdf is not self._native_pdf:
            self._source_pdf.close()
            self._source_pdf = None
