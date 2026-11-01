r"""
Ceiling: how much layout survives when the reading is perfect.

The round-trip table (REPORT_2026-11-01_roundtrip.md) showed that even native
mode, which reads text, places and fonts straight from the PDF, keeps at most
a third of the words in place. This asks where that loss comes from, by
building Word from the source's own text layer, no model involved:

- ``lines``   one fixed box per source line, its own font, size and side
              (right for Persian, left for English), no wrapping. If this is
              not near 100%, the printer (LibreOffice + missing fonts) is the
              loss, not our code.
- ``blocks``  one fixed box per source paragraph, its own font and size, the
              lines joined and wrapped by Word. The editable target design.

Both are scored with ``roundtrip.roundtrip_score`` next to the native
outputs already on disk (``native@production/<page>``).

    python -m apps.ocr.benchmarks.recon.ceiling --out ~/ocr-bench/ceiling
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
from itertools import pairwise
from pathlib import Path

import pymupdf

from apps.ocr.benchmarks.recon import roundtrip, style_check
from apps.ocr.benchmarks.recon.roundtrip_run import ROOT, SET, TEXT_PAGES

_RTL = re.compile(r"[֐-ࣿיִ-﷿ﹰ-﻿]")
_SUBSET = re.compile(r"^[A-Z]{6}\+")
_BOLD_FLAG = 16
_VML = (
    'xmlns:v="urn:schemas-microsoft-com:vml" '
    'xmlns:o="urn:schemas-microsoft-com:office:office"'
)
_SHAPETYPE = (
    '<v:shapetype id="_t202" coordsize="21600,21600" o:spt="202" '
    'path="m,l,21600r21600,l21600,xe"/>'
)
_PAGE_BREAK = (
    '<w:p xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
    '<w:r><w:br w:type="page"/></w:r></w:p>'
)
METRICS = ["text_found", "in_place", "font", "size", "paragraphs"]


def font_name(raw: str) -> str:
    """'ABCDEF+BNazanin-Bold' -> 'BNazanin'; Word picks bold from the run."""
    name = re.split(r"[-,]", _SUBSET.sub("", raw or ""))[0]
    name = re.sub(r"(Bold|Italic|Regular|Light|Medium|MT|PS)+$", "", name)
    return name or "Arial"


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _run(text: str, span: dict) -> str:
    font = font_name(span["font"])
    half_points = round(span["size"] * 2)
    bold = "<w:b/><w:bCs/>" if span["flags"] & _BOLD_FLAG else ""
    rtl = "<w:rtl/>" if _RTL.search(text) else ""
    return (
        f'<w:r><w:rPr><w:rFonts w:ascii="{font}" w:hAnsi="{font}" w:cs="{font}"/>'
        f'{bold}{rtl}<w:sz w:val="{half_points}"/><w:szCs w:val="{half_points}"/>'
        f'</w:rPr><w:t xml:space="preserve">{_escape(text)}</w:t></w:r>'
    )


def _paragraph(runs: str, rtl: bool, line_pt: float | None) -> str:
    side = "right" if rtl else "left"
    bidi = "<w:bidi/>" if rtl else ""
    spacing = (
        f'<w:spacing w:before="0" w:after="0" w:line="{round(line_pt * 20)}" '
        'w:lineRule="exact"/>'
        if line_pt
        else '<w:spacing w:before="0" w:after="0"/>'
    )
    return f'<w:p><w:pPr>{bidi}{spacing}<w:jc w:val="{side}"/></w:pPr>{runs}</w:p>'


def _anchor(boxes: list[str]) -> str:
    """
    One paragraph holding all of a page's boxes.

    A paragraph per box takes a line each in the page flow; a full page of
    them spills onto the next page and takes its boxes along.
    """
    return (
        f'<w:p xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        f'{_VML}><w:pPr><w:spacing w:before="0" w:after="0" w:line="20" '
        f'w:lineRule="exact"/></w:pPr>{"".join(boxes)}</w:p>'
    )


def _box(rect: tuple[float, float, float, float], inner: str, wrap: bool) -> str:
    """Return a fixed text box (a run) at a page position given in points."""
    x0, y0, x1, y1 = rect
    no_wrap = "" if wrap else "mso-wrap-style:none;"
    return (
        f"<w:r><w:pict>{_SHAPETYPE}"
        f'<v:shape type="#_t202" style="position:absolute;left:{x0:.2f}pt;'
        f"top:{y0:.2f}pt;width:{max(x1 - x0, 4):.2f}pt;height:{max(y1 - y0, 4):.2f}pt;"
        f"{no_wrap}mso-position-horizontal-relative:page;"
        'mso-position-vertical-relative:page" filled="f" stroked="f">'
        '<v:textbox inset="0,0,0,0">'
        f"<w:txbxContent>{inner}</w:txbxContent></v:textbox></v:shape>"
        "</w:pict></w:r>"
    )


def _spans(line: dict) -> list[dict]:
    return [s for s in line["spans"] if s["text"].strip()]


def build_docx(pdf: pymupdf.Document, mode: str, out: Path) -> None:
    """Word from the PDF's own text layer: a box per line or per paragraph."""
    import docx
    from docx.oxml import parse_xml
    from docx.shared import Pt

    document = docx.Document()
    body = document.element.body
    section = document.sections[0]
    section.page_width = Pt(pdf[0].rect.width)
    section.page_height = Pt(pdf[0].rect.height)
    for side in ("top", "bottom", "left", "right"):
        setattr(section, f"{side}_margin", Pt(0))

    def add(xml: str) -> None:
        body.sectPr.addprevious(parse_xml(xml))

    for index, page in enumerate(pdf):
        if index:
            add(_PAGE_BREAK)
        boxes: list[str] = []
        for block in page.get_text("dict")["blocks"]:
            lines = [ln for ln in block.get("lines", []) if _spans(ln)]
            if not lines:
                continue
            text = "".join(s["text"] for ln in lines for s in _spans(ln))
            rtl = bool(_RTL.search(text))
            if mode == "lines":
                for line in lines:
                    runs = "".join(_run(s["text"], s) for s in _spans(line))
                    x0, y0, x1, y1 = line["bbox"]
                    paragraph = _paragraph(runs, rtl, y1 - y0)
                    boxes.append(_box((x0, y0, x1, y1), paragraph, wrap=False))
            else:
                runs = "".join(
                    _run(s["text"] + " ", s) for ln in lines for s in _spans(ln)
                )
                heights = [ln["bbox"][3] - ln["bbox"][1] for ln in lines]
                if len(lines) > 1:
                    tops = [ln["bbox"][1] for ln in lines]
                    gaps = [b - a for a, b in pairwise(tops) if b > a]
                    pitch = statistics.median(gaps) if gaps else max(heights)
                else:
                    pitch = max(heights)
                paragraph = _paragraph(runs, rtl, pitch)
                boxes.append(_box(block["bbox"], paragraph, wrap=True))
        add(_anchor(boxes))
    document.save(out)


def _score(docx_path: Path, source_pdf: bytes) -> dict:
    cache = docx_path.with_suffix(".roundtrip.json")
    if cache.exists() and cache.stat().st_mtime >= docx_path.stat().st_mtime:
        return json.loads(cache.read_text())
    score = roundtrip.roundtrip_score(
        source_pdf, style_check.docx_to_pdf(docx_path), detect=lambda p: []
    )
    cache.write_text(json.dumps(score))
    return score


def main() -> None:
    """Build both ceilings per text page, score them, print one table."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pages", default=",".join(TEXT_PAGES))
    parser.add_argument("--out", type=Path, default=ROOT / "ceiling")
    parser.add_argument(
        "--native", type=Path, default=ROOT / "roundtrip/native@production"
    )
    args = parser.parse_args()

    rows = []
    for page in args.pages.split(","):
        source_pdf = (SET / f"{page}.pdf").read_bytes()
        pdf = pymupdf.open(stream=source_pdf, filetype="pdf")
        if not any(roundtrip.has_real_text(p) for p in pdf):
            continue
        run_dir = args.out / page
        run_dir.mkdir(parents=True, exist_ok=True)
        for mode in ("lines", "blocks"):
            target = run_dir / f"{mode}.docx"
            build_docx(pdf, mode, target)
            rows.append({"page": page, "output": mode, **_score(target, source_pdf)})
        for output in ("word", "layout"):
            native = args.native / page / f"{output}.docx"
            if native.exists():
                copy = run_dir / f"native-{output}.docx"
                if not copy.exists():
                    shutil.copy(native, copy)
                score = _score(copy, source_pdf)
                rows.append({"page": page, "output": f"native-{output}", **score})
        print(page, {r["output"]: r["in_place"] for r in rows if r["page"] == page},  # ruff: ignore[print] -- progress
              flush=True)  # fmt: skip

    (args.out / "results.json").write_text(json.dumps(rows, indent=1))
    print("\n| output | " + " | ".join(METRICS) + " |")  # ruff: ignore[print] -- table
    print("|---|" + "---|" * len(METRICS))  # ruff: ignore[print] -- table
    for output in ("lines", "blocks", "native-word", "native-layout"):
        group = [r for r in rows if r["output"] == output]
        cells = [
            f"{statistics.mean(v):.0%}"
            if (v := [r[m] for r in group if r.get(m) is not None])
            else "-"
            for m in METRICS
        ]
        print(f"| {output} | " + " | ".join(cells) + " |")  # ruff: ignore[print] -- table
    print("\nper page in_place")  # ruff: ignore[print] -- table
    for page in sorted({r["page"] for r in rows}):
        cells = {r["output"]: r["in_place"] for r in rows if r["page"] == page}
        shown = {k: (f"{v:.0%}" if v is not None else "-") for k, v in cells.items()}
        print(page, shown)  # ruff: ignore[print] -- table


if __name__ == "__main__":
    main()
