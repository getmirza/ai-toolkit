"""Document Loader — detects file type, extracts pages as images."""

from __future__ import annotations

import functools
import logging
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

from PIL import Image

logger = logging.getLogger(__name__)


class UnsupportedSourceTypeError(TypeError):
    """Raised when load_document receives an unsupported source type."""

    def __init__(self, source_type: type) -> None:
        """Initialize the error."""
        super().__init__(f"Unsupported source type: {source_type}")


class UnsupportedFileTypeError(ValueError):
    """Raised when the document MIME type is not supported."""

    def __init__(self, mime: str) -> None:
        """Initialize the error."""
        super().__init__(f"Unsupported file type: {mime}")


@dataclass
class Page:
    """
    One page; a PDF page's image is rendered only while it is processed.

    ``image`` is None for a PDF page until ``ensure_image`` and again after
    ``release_image``. Rendering every page up front held ~26 MB per A4 page
    at 300 DPI: a 117-page PDF passed the 6 GB limit and the kernel killed
    ai-toolkit with every task in it (2026-10-29, twice).
    """

    id: str
    page_number: int
    image: Image.Image | None
    width: int
    height: int
    dpi: int = 300
    render: Callable[[], Image.Image] | None = field(default=None, repr=False)

    def ensure_image(self) -> Image.Image:
        """Render the page if it is not in memory; return it."""
        if self.image is None:
            if self.render is None:
                raise PageImageUnavailableError(self.page_number)
            self.image = self.render()
            self.width, self.height = self.image.width, self.image.height
        return self.image

    def release_image(self) -> None:
        """Drop a re-renderable image once the page is done."""
        if self.render is not None:
            self.image = None


class PageImageUnavailableError(RuntimeError):
    """A page without an image and without a way to render it."""

    def __init__(self, page_number: int) -> None:
        """Name the page."""
        super().__init__(f"page {page_number} has no image")


@dataclass
class Document:
    """Represent Document."""

    id: str
    filename: str
    pages: list[Page]
    pages_count: int
    created_at: str
    pdf_data: bytes | None = None


def load_document(source: str | Path | BytesIO, dpi: int = 300) -> Document:
    """Load any supported document type and return a Document with rendered pages."""
    doc_id = str(uuid.uuid4())
    created = datetime.now(tz=UTC).isoformat()

    if isinstance(source, (str, Path)):
        path = Path(source) if isinstance(source, str) else source
        filename = path.name
        raw_bytes = path.read_bytes()
    elif isinstance(source, BytesIO):
        raw_bytes = source.read()
        source.seek(0)
        filename = getattr(source, "name", "unknown")
    else:
        raise UnsupportedSourceTypeError(type(source))

    mime = _detect_mime(raw_bytes, filename)

    if mime == "application/pdf":
        pages = _render_pdf(raw_bytes, dpi)
    elif mime.startswith("image/"):
        single: Image.Image = Image.open(BytesIO(raw_bytes)).convert("RGB")
        pages = [
            Page(
                id=f"{doc_id}_p001",
                page_number=1,
                image=single.copy(),
                width=single.width,
                height=single.height,
                dpi=dpi,
            )
        ]
    else:
        raise UnsupportedFileTypeError(mime)

    logger.info("Loaded %s — %d pages (%s)", filename, len(pages), mime)
    return Document(
        id=doc_id,
        filename=filename,
        pages=pages,
        pages_count=len(pages),
        created_at=created,
        pdf_data=raw_bytes if mime == "application/pdf" else None,
    )


def _detect_mime(data: bytes, filename: str = "") -> str:
    """Detect MIME type from bytes or filename."""
    if data[:4] == b"%PDF":
        return "application/pdf"
    if data[:2] == b"\xff\xd8":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"\x89PNG":
        return "image/png"
    if data[:2] in (b"BM",):
        return "image/bmp"
    if data[:4] == b"RIFF":
        return "image/webp"

    ext = Path(filename).suffix.lower() if filename else ""
    ext_map = {
        ".pdf": "application/pdf",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".bmp": "image/bmp",
        ".webp": "image/webp",
        ".tiff": "image/tiff",
        ".tif": "image/tiff",
    }
    return ext_map.get(ext, "application/octet-stream")


# PDFium is not thread-safe, even across separate documents; pages render
# in worker threads (asyncio.to_thread), so one render at a time. Without
# this a 117-page PDF crashed ai-toolkit natively three times (2026-10-29).
_PDFIUM_LOCK = threading.Lock()


def release_freed_memory() -> None:
    """
    Hand memory freed by a finished page back to the OS (glibc only).

    Even with MALLOC_ARENA_MAX=2 a 117-page OCR still grew ~35 MB a page
    (peak 4.8 GB of a 6.1 GB limit); malloc_trim returns the freed pages.
    A no-op where glibc is not present.
    """
    trim = _malloc_trim()
    if trim is not None:
        trim(0)


@functools.cache
def _malloc_trim() -> Callable[[int], int] | None:
    import ctypes
    import ctypes.util

    try:
        return ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6").malloc_trim
    except (OSError, AttributeError):
        return None


def _render_pdf_page(pdf_bytes: bytes, index: int, scale: float) -> Image.Image:
    """Render one PDF page to an RGB image (serialized: PDFium is not thread-safe)."""
    import pypdfium2 as pdfium

    with _PDFIUM_LOCK:
        doc = pdfium.PdfDocument(pdf_bytes)
        try:
            pil = doc[index].render(scale=scale).to_pil()
        finally:
            doc.close()
    return pil if pil.mode == "RGB" else pil.convert("RGB")


# Largest image one PDF page may render to (about 120 MB as RGB). An A4
# page at 300 DPI is 8.7 M pixels, so normal pages never reach it. A manhwa
# PDF with 780x15000 pt pages rendered to 600 MB per page at 300 DPI and the
# kernel killed ai-toolkit eight times in ten minutes (2026-10-31).
MAX_PAGE_PIXELS = 40_000_000


def page_dpi_for(width_pt: float, height_pt: float, dpi: int) -> int:
    """Return ``dpi``, lowered only as far as needed to stay under MAX_PAGE_PIXELS."""
    area_in2 = (width_pt / 72.0) * (height_pt / 72.0)
    if area_in2 <= 0 or area_in2 * dpi * dpi <= MAX_PAGE_PIXELS:
        return dpi
    return max(1, int((MAX_PAGE_PIXELS / area_in2) ** 0.5))


def _render_pdf(pdf_bytes: bytes, dpi: int) -> list[Page]:
    """List PDF pages with their size; images are rendered on demand."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(pdf_bytes)
    pages: list[Page] = []
    try:
        for i in range(len(doc)):
            width_pt, height_pt = doc[i].get_size()
            page_dpi = page_dpi_for(width_pt, height_pt, dpi)
            if page_dpi < dpi:
                logger.info(
                    "Page %d is %dx%d pt; rendering at %d DPI instead of %d",
                    i + 1, round(width_pt), round(height_pt), page_dpi, dpi,
                )  # fmt: skip
            scale = page_dpi / 72.0
            pages.append(
                Page(
                    id=f"p{i + 1:04d}",
                    page_number=i + 1,
                    image=None,
                    width=round(width_pt * scale),
                    height=round(height_pt * scale),
                    dpi=page_dpi,
                    render=functools.partial(_render_pdf_page, pdf_bytes, i, scale),
                )
            )
    finally:
        doc.close()
    return pages
