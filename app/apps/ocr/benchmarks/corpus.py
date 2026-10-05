"""
Corpus construction and loading for the OCR benchmark.

Synthetic Persian/English items are generated deterministically from
``corpus_content`` (PDFs committed under ``corpus/``). The real-document
item (a Media-hosted user PDF) is fetched at runtime into a gitignored
cache; its ground truth (pymupdf text layer) is derived there and never
committed.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from PIL import Image

from .corpus_content import SYNTHETIC_ITEMS

BENCH_DIR = Path(__file__).resolve().parent
CORPUS_DIR = BENCH_DIR / "corpus"
CACHE_DIR = CORPUS_DIR / ".cache"
FONT_DIR = BENCH_DIR / "fonts"
MANIFEST_PATH = CORPUS_DIR / "MANIFEST.json"
GROUND_TRUTH_PATH = CORPUS_DIR / "ground_truth.json"

RENDER_DPI = 300

# Real user document (Media uid) used as the corpus seed. Raw bytes and
# extracted ground truth stay in the gitignored cache dir.
REAL_PDF_UID = "01a0eda0-3d8b-7f10-bf53-a23c10f7457c"
REAL_PDF_ITEM_ID = "real-psych-pages"

REAL_PDF_DIGITAL_PAGE_COUNT = 6
REAL_PDF_SCAN_PAGE_COUNT = 3


@dataclass
class BenchPage:
    """One benchmarkable page with deterministic input bytes and GT."""

    item_id: str
    page_number: int  # 1-based within item
    kind: str
    language: str
    image_bytes: bytes  # PNG rendered at RENDER_DPI
    ground_truth_text: str | None
    ground_truth_markdown: str | None
    source: str  # "synthetic" | "real_media"


@dataclass
class Corpus:
    """All benchmarkable pages of the fixed corpus."""

    pages: list[BenchPage]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _blocks_to_markdown(blocks: list[dict]) -> str:
    """
    Render blocks as Markdown.

    Lines inside one block (table rows, list items) join with a single
    newline; blocks join with a blank line, so tables stay contiguous.
    """
    blocks_lines: list[list[str]] = []
    for block in blocks:
        kind = block["kind"]
        if kind == "heading1":
            blocks_lines.append([f"# {block['text']}"])
        elif kind == "heading2":
            blocks_lines.append([f"## {block['text']}"])
        elif kind == "heading3":
            blocks_lines.append([f"### {block['text']}"])
        elif kind == "paragraph":
            blocks_lines.append([block["text"]])
        elif kind == "bullet_list":
            blocks_lines.append([f"- {item}" for item in block["items"]])
        elif kind == "numbered_list":
            blocks_lines.append(
                [f"{i}. {item}" for i, item in enumerate(block["items"], 1)]
            )
        elif kind == "table":
            rows = block["rows"]
            header = rows[0]
            table = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
            table.extend("| " + " | ".join(row) + " |" for row in rows[1:])
            blocks_lines.append(table)
        elif kind == "footer":
            blocks_lines.append([block["text"]])
    return "\n\n".join("\n".join(chunk) for chunk in blocks_lines)


def _blocks_to_plain_text(blocks: list[dict]) -> str:
    """Plain page text: markdown minus heading hashes (tables keep pipes)."""
    md = _blocks_to_markdown(blocks)
    plain_lines = []
    for line in md.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("#"):
            stripped = stripped.lstrip("#").strip()
        plain_lines.append(stripped)
    return "\n".join(plain_lines).strip()


_BASE_CSS = """
@font-face {
  font-family: 'Vazirmatn';
  src: url('file://%(fonts)s/Vazirmatn-Regular.ttf');
  font-weight: normal;
}
@font-face {
  font-family: 'Vazirmatn';
  src: url('file://%(fonts)s/Vazirmatn-Bold.ttf');
  font-weight: bold;
}
@page { size: A4; margin: 2cm; }
body { font-family: 'Vazirmatn', 'DejaVu Sans'; font-size: 11.5pt;
       line-height: 1.7; margin: 0; }
h1 { font-size: 17pt; margin: 0 0 10pt 0; }
h2 { font-size: 13.5pt; margin: 12pt 0 6pt 0; }
h3 { font-size: 12pt; margin: 10pt 0 5pt 0; }
p { margin: 0 0 8pt 0; text-align: justify; }
table { border-collapse: collapse; width: 100%%; margin: 6pt 0 10pt 0; }
td, th { border: 0.7pt solid #444; padding: 3pt 6pt; font-size: 10.5pt; }
th { background-color: #eee; }
ul, ol { margin: 0 0 8pt 0; padding-inline-start: 0; }
.footer { margin-top: 24pt; padding-top: 4pt;
          border-top: 0.7pt solid #666; font-size: 9.5pt; color: #333; }
.cols { column-count: 2; column-gap: 22pt; }
"""


_BLOCK_HTML_TAGS = {
    "heading1": "h1",
    "heading2": "h2",
    "heading3": "h3",
    "paragraph": "p",
}


def _render_block_html(block: dict) -> str:
    """Render one corpus block as HTML."""
    kind = block["kind"]
    tag = _BLOCK_HTML_TAGS.get(kind)
    if tag:
        return f"<{tag}>{block['text']}</{tag}>"
    if kind in ("bullet_list", "numbered_list"):
        list_tag = "ul" if kind == "bullet_list" else "ol"
        items = "".join(f"<li>{i}</li>" for i in block["items"])
        return f"<{list_tag}>{items}</{list_tag}>"
    if kind == "table":
        rows = block["rows"]
        head = "".join(f"<th>{c}</th>" for c in rows[0])
        body = "".join(
            "<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>"
            for row in rows[1:]
        )
        return f"<table><tr>{head}</tr>{body}</table>"
    return ""


def _wrap_columns(body_html: str, body_blocks: list[dict]) -> str:
    """Wrap body HTML in a two-column container, keeping the title full-width."""
    if not body_blocks:
        return body_html
    if body_blocks[0]["kind"] == "heading1":
        title_html = _render_block_html(body_blocks[0])
        rest_html = "\n".join(
            _render_block_html(b) for b in body_blocks[1:]
        )
        return f"{title_html}\n<div class=\"cols\">{rest_html}</div>"
    return f"<div class=\"cols\">{body_html}</div>"


def _render_blocks_html(blocks: list[dict], *, direction: str, columns: bool) -> str:
    parts: list[str] = []
    body_blocks = blocks
    footer_block = None
    if blocks and blocks[-1]["kind"] == "footer":
        footer_block = blocks[-1]
        body_blocks = blocks[:-1]

    body_html = "\n".join(_render_block_html(b) for b in body_blocks)
    if columns:
        body_html = _wrap_columns(body_html, body_blocks)

    parts.append(body_html)
    if footer_block:
        parts.append(f"<div class=\"footer\">{footer_block['text']}</div>")

    css = _BASE_CSS % {"fonts": FONT_DIR}
    direction_attr = f'lang="{"fa" if direction == "rtl" else "en"}" dir="{direction}"'
    return (
        f"<!DOCTYPE html><html {direction_attr}><head><meta charset=\"utf-8\">"
        f"<style>{css}</style></head><body>{''.join(parts)}</body></html>"
    )


def _scan_degrade(image: Image.Image, seed: int) -> bytes:
    """Make a rendered page look like a 150-dpi office scan (deterministic)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    gray = image.convert("L")
    small = gray.resize(
        (gray.width // 2, gray.height // 2), Image.Resampling.LANCZOS
    )
    arr = np.asarray(small).astype(np.int16)
    noise = rng.normal(0, 9, arr.shape)
    arr = np.clip(arr + noise, 0, 255)
    degraded = Image.fromarray(arr.astype("uint8"))
    degraded = degraded.rotate(
        0.45, resample=Image.Resampling.BICUBIC, fillcolor=235
    )
    degraded = Image.eval(degraded, lambda v: 235 - (235 - v) * 0.92)
    buf = io.BytesIO()
    degraded.save(buf, format="JPEG", quality=48)
    return buf.getvalue()


def _jpeg_bytes_to_pdf(jpeg: bytes, page_size_points: tuple[float, float]) -> bytes:
    """Wrap a JPEG into a single-page image-only PDF with the given size."""
    doc = pymupdf.open()
    page = doc.new_page(width=page_size_points[0], height=page_size_points[1])
    page.insert_image(page.rect, stream=jpeg)
    data = doc.tobytes(deflate=True, garbage=3)
    doc.close()
    return data


def _write_deterministic_pdf(pdf_path: Path) -> bytes:
    """Scrub PDF metadata timestamps so regeneration is byte-stable."""
    doc = pymupdf.open(pdf_path)
    doc.set_metadata({})
    data = doc.tobytes(deflate=True, garbage=3)
    doc.close()
    pdf_path.write_bytes(data)
    return data


def build_synthetic_corpus() -> None:
    """(Re)generate the committed synthetic corpus deterministically."""
    from weasyprint import HTML

    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_items: list[dict] = []
    ground_truth: dict[str, dict] = {}

    for item in SYNTHETIC_ITEMS:
        item_id = item["id"]
        item_dir = CORPUS_DIR / item_id
        item_dir.mkdir(exist_ok=True)
        direction = "rtl" if item["language"] == "fa" else "ltr"
        columns = item["kind"] == "multi_column"
        item_gt_pages: list[dict] = []
        for page_index, blocks in enumerate(item["pages"], start=1):
            html = _render_blocks_html(blocks, direction=direction, columns=columns)
            pdf_path = item_dir / f"page{page_index}.pdf"
            HTML(string=html).write_pdf(pdf_path)
            _write_deterministic_pdf(pdf_path)

            pdf_bytes = pdf_path.read_bytes()
            doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
            page = doc[0]
            pix = page.get_pixmap(dpi=RENDER_DPI)
            clean = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

            if item["kind"] == "scanned":
                seed = int(
                    hashlib.sha256(item_id.encode()).hexdigest()[:8], 16
                )
                jpeg = _scan_degrade(clean, seed=seed)
                pdf_bytes = _jpeg_bytes_to_pdf(
                    jpeg, (page.rect.width, page.rect.height)
                )
                pdf_path.write_bytes(pdf_bytes)

            item_gt_pages.append({
                "page_number": page_index,
                "text": _blocks_to_plain_text(blocks),
                "markdown": _blocks_to_markdown(blocks),
            })
            doc.close()

        ground_truth[item_id] = {
            "kind": item["kind"],
            "language": item["language"],
            "pages": item_gt_pages,
        }
        manifest_items.append({
            "id": item_id,
            "kind": item["kind"],
            "language": item["language"],
            "source": "synthetic",
            "files": sorted(p.name for p in item_dir.glob("*.pdf")),
            "sha256": {
                p.name: _sha256(p.read_bytes())
                for p in sorted(item_dir.glob("*.pdf"))
            },
        })

    manifest = {
        "render_dpi": RENDER_DPI,
        "items": manifest_items,
        "real_media_item": {
            "id": REAL_PDF_ITEM_ID,
            "media_uid": REAL_PDF_UID,
            "source": "real_media",
            "fetched": False,
            "digital_pages": [],
            "scan_pages": [],
            "sha256": None,
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    GROUND_TRUTH_PATH.write_text(json.dumps(ground_truth, indent=2, ensure_ascii=False))


def _load_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        msg = "corpus MANIFEST.json missing; run make_corpus first"
        raise RuntimeError(msg)
    return json.loads(MANIFEST_PATH.read_text())


def _load_ground_truth() -> dict:
    if not GROUND_TRUTH_PATH.exists():
        msg = "corpus ground_truth.json missing; run make_corpus first"
        raise RuntimeError(msg)
    return json.loads(GROUND_TRUTH_PATH.read_text())


def _fetch_real_pdf() -> Path:
    """Download the Media-hosted real PDF into the gitignored cache."""
    import httpx

    base_url = os.environ.get("MEDIA_BASE_URL", "").rstrip("/")
    api_key = os.environ.get("MEDIA_API_KEY", "")
    if not base_url or not api_key:
        msg = (
            "MEDIA_BASE_URL/MEDIA_API_KEY not set; cannot fetch the real "
            "Media corpus item"
        )
        raise RuntimeError(msg)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = CACHE_DIR / f"{REAL_PDF_ITEM_ID}.pdf"
    if pdf_path.exists():
        return pdf_path

    with httpx.Client(timeout=180, follow_redirects=False) as client:
        response = client.get(
            f"{base_url}/f/{REAL_PDF_UID}",
            params={"signed_url": True},
            headers={"Authorization": f"Bearer {api_key}"},
        )
        if response.is_redirect:
            signed_url = response.headers.get("location")
            if not signed_url:
                msg = "Media did not return a signed URL"
                raise RuntimeError(msg)
            response = client.get(signed_url)
        response.raise_for_status()
        pdf_path.write_bytes(response.content)
    return pdf_path


def _select_real_pages(pdf_path: Path) -> list[dict]:
    """Deterministically pick digital-text and scanned pages of the real PDF."""
    doc = pymupdf.open(pdf_path)
    digital: list[tuple[int, str]] = []
    scanned: list[int] = []
    for index in range(1, doc.page_count + 1):
        page = doc[index - 1]
        text = page.get_text().strip()
        if len(text) >= 300:
            digital.append((index, text))
        elif len(text) < 50:
            scanned.append(index)
    doc.close()

    chosen: list[dict] = []
    if digital:
        step = max(1, len(digital) // REAL_PDF_DIGITAL_PAGE_COUNT)
        picked = digital[::step][:REAL_PDF_DIGITAL_PAGE_COUNT]
        chosen.extend({"page_number": idx, "text": text} for idx, text in picked)
    chosen.extend(
        {"page_number": index, "text": None}
        for index in scanned[:REAL_PDF_SCAN_PAGE_COUNT]
    )
    return chosen


def _page_png_bytes(page: pymupdf.Page) -> bytes:
    pix = page.get_pixmap(dpi=RENDER_DPI)
    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _real_pages(pdf_path: Path) -> list[BenchPage]:
    selected = _select_real_pages(pdf_path)
    doc = pymupdf.open(pdf_path)
    pages: list[BenchPage] = []
    try:
        for entry in selected:
            index = entry["page_number"]
            page = doc[index - 1]
            pages.append(
                BenchPage(
                    item_id=REAL_PDF_ITEM_ID,
                    page_number=index,
                    kind="real_digital" if entry["text"] else "real_scan",
                    language="en",
                    image_bytes=_page_png_bytes(page),
                    ground_truth_text=entry["text"],
                    ground_truth_markdown=None,
                    source="real_media",
                )
            )
    finally:
        doc.close()
    return pages


def register_real_pdf_fetch() -> None:
    """Fetch the real PDF once and pin its checksum/pages in the manifest."""
    manifest = _load_manifest()
    real = manifest.get("real_media_item")
    if not real:
        msg = "manifest lacks real_media_item; regenerate corpus"
        raise RuntimeError(msg)
    pdf_path = _fetch_real_pdf()
    pdf_bytes = pdf_path.read_bytes()
    selected = _select_real_pages(pdf_path)
    real["fetched"] = True
    real["sha256"] = _sha256(pdf_bytes)
    real["digital_pages"] = [
        e["page_number"] for e in selected if e["text"] is not None
    ]
    real["scan_pages"] = [
        e["page_number"] for e in selected if e["text"] is None
    ]
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))


def verify_real_pdf_checksum() -> None:
    """Fail loudly if the cached real PDF no longer matches the manifest."""
    manifest = _load_manifest()
    real = manifest.get("real_media_item", {})
    expected = real.get("sha256")
    pdf_path = CACHE_DIR / f"{REAL_PDF_ITEM_ID}.pdf"
    if expected and pdf_path.exists():
        actual = _sha256(pdf_path.read_bytes())
        if actual != expected:
            msg = (
                "cached real PDF sha256 changed; delete "
                f"{pdf_path} and re-fetch"
            )
            raise RuntimeError(msg)


def load_corpus(include_real: bool = True) -> Corpus:
    """Load the fixed corpus: committed synthetic PDFs + optional real item."""
    manifest = _load_manifest()
    ground_truth = _load_ground_truth()
    pages: list[BenchPage] = []

    for item in manifest["items"]:
        item_id = item["id"]
        gt_pages = {
            p["page_number"]: p for p in ground_truth[item_id]["pages"]
        }
        for pdf_name in item["files"]:
            pdf_path = CORPUS_DIR / item_id / pdf_name
            page_number = int(pdf_name.replace("page", "").replace(".pdf", ""))
            doc = pymupdf.open(pdf_path)
            try:
                image_bytes = _page_png_bytes(doc[0])
            finally:
                doc.close()
            gt = gt_pages[page_number]
            pages.append(
                BenchPage(
                    item_id=item_id,
                    page_number=page_number,
                    kind=item["kind"],
                    language=item["language"],
                    image_bytes=image_bytes,
                    ground_truth_text=gt["text"],
                    ground_truth_markdown=gt["markdown"],
                    source="synthetic",
                )
            )

    if include_real:
        real = manifest.get("real_media_item", {})
        if real.get("fetched"):
            verify_real_pdf_checksum()
            pdf_path = _fetch_real_pdf()
            pages.extend(_real_pages(pdf_path))
        else:
            msg = (
                "real Media item not fetched; run "
                "register_real_pdf_fetch() first or pass include_real=False"
            )
            raise RuntimeError(msg)

    return Corpus(pages=pages)
