"""
Font, size and picture position: how close the rebuilt file looks to the source.

Both sides are compared as PDFs, the way a reader sees them: the source PDF
as given, the rebuilt Word file printed to PDF by LibreOffice. PDF keeps the
real font name and size of every line and the box of every picture.

- fonts: for each text element of truth.json that carries a font, the lines of
  the rebuilt PDF that hold its text; its font family and size must match.
- pictures: for each picture box in the source PDF, the best overlap (IoU) with
  a picture box on the same page of the rebuilt PDF, both as page fractions.
"""

from __future__ import annotations

import re
import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import] -- prints a test file with LibreOffice
import tempfile
from collections import Counter
from pathlib import Path

import pymupdf

from .evaluator import _partial_ratio, norm

_SUBSET_PREFIX = re.compile(r"^[A-Z]{6}\+")
_STYLE_SUFFIX = re.compile(
    r"[-, ]?(regular|bold|italic|oblique|medium|light|semibold)$"
)
_BOLD_FLAG = 16  # pymupdf span flag
SIZE_TOLERANCE_PT = 1.0
PLACED_IOU = 0.5


def docx_to_pdf(docx: Path) -> bytes:
    """Print a Word file to PDF with LibreOffice; raise if it cannot be opened."""
    soffice = shutil.which("soffice") or "soffice"
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
            [
                soffice,
                f"-env:UserInstallation=file://{tmp}/u",
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                tmp,
                str(docx),
            ],
            check=True,
            capture_output=True,
            timeout=240,
        )
        return (Path(tmp) / f"{docx.stem}.pdf").read_bytes()


def family(font_name: str) -> str:
    """Font family key: 'ABCDEF+BTitrBold' and 'B Titr' both give 'btitr'."""
    name = _SUBSET_PREFIX.sub("", font_name or "").lower()
    previous = None
    while previous != name:
        previous, name = name, _STYLE_SUFFIX.sub("", name)
    return re.sub(r"[^a-z0-9]", "", name)


def _lines(pdf: pymupdf.Document) -> list[dict]:
    out = []
    for page_index, page in enumerate(pdf):
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                main = max(spans, key=lambda s: len(s["text"]))
                out.append({
                    "page": page_index,
                    "text": norm("".join(s["text"] for s in spans)),
                    "font": main["font"],
                    "size": main["size"],
                    "bold": bool(main["flags"] & _BOLD_FLAG)
                    or "bold" in main["font"].lower(),
                })
    return out


def _pictures(
    pdf: pymupdf.Document,
) -> list[tuple[int, tuple[float, float, float, float]]]:
    out = []
    for page_index, page in enumerate(pdf):
        w, h = page.rect.width, page.rect.height
        for info in page.get_image_info():
            x0, y0, x1, y1 = info["bbox"]
            if (x1 - x0) * (y1 - y0) < 25:  # a dot, not a picture
                continue
            out.append((page_index, (x0 / w, y0 / h, x1 / w, y1 / h)))
    return out


def _iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def style_score(truth: dict, source_pdf: bytes, rebuilt_pdf: bytes) -> dict:
    """Font, size and bold matches per text element; picture overlap per picture."""
    rebuilt = pymupdf.open(stream=rebuilt_pdf, filetype="pdf")
    lines = _lines(rebuilt)
    font_hits, size_hits, bold_hits, misses = [], [], [], []
    for el in truth["elements"]:
        if not el.get("font") or not el.get("text"):
            continue
        want = norm(el["text"])
        held = [
            ln
            for ln in lines
            if len(ln["text"]) >= 4 and _partial_ratio(ln["text"], want) >= 90
        ]
        if not held:
            continue  # missing text is scored by truth_score, not here
        font = Counter(family(ln["font"]) for ln in held).most_common(1)[0][0]
        size = Counter(round(ln["size"]) for ln in held).most_common(1)[0][0]
        bold = Counter(ln["bold"] for ln in held).most_common(1)[0][0]
        font_ok = font.startswith(family(el["font"])) or family(el["font"]).startswith(
            font
        )
        size_ok = (
            abs(size - el["size"]) <= SIZE_TOLERANCE_PT if el.get("size") else None
        )
        font_hits.append(font_ok)
        if size_ok is not None:
            size_hits.append(size_ok)
        bold_hits.append(bold == bool(el.get("bold")))
        if not font_ok or size_ok is False:
            misses.append(
                f"{el['type']} '{el['text'][:30]}': {el['font']} {el.get('size')}pt"
                f" -> {held[0]['font']} {size}pt"
            )

    source = pymupdf.open(stream=source_pdf, filetype="pdf")
    wanted, got = _pictures(source), _pictures(rebuilt)
    overlaps = [
        max((_iou(box, other) for page2, other in got if page2 == page), default=0.0)
        for page, box in wanted
    ]

    def share(values: list[bool]) -> float | None:
        return sum(values) / len(values) if values else None

    return {
        "font": share(font_hits),
        "size": share(size_hits),
        "bold": share(bold_hits),
        "picture_iou": sum(overlaps) / len(overlaps) if overlaps else None,
        "picture_placed": share([o >= PLACED_IOU for o in overlaps]),
        "style_misses": misses,
    }
