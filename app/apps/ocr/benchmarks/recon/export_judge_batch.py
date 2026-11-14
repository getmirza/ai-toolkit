r"""
Arena folder -> one bundle for the blind judging back-office (kind "ocr").

Reads ``manifest.json`` of ``arena.py`` and builds the file the page
``/back-office/compare-result`` imports:

- every real file is one source: its original page pictures;
- every method+model run on it is one candidate: the rebuilt page pictures plus
  the text of its Word file as Markdown (headings, paragraphs, pipe tables);
- pairs are built between every two systems that both finished the same file,
  with a random A/B order; the key (``systems``) maps ``S1``, ``S2``... to
  ``method@model``. The page never shows it until the judge unblinds.

Pictures become JPEG data URLs, at most 1400 px wide, quality 80, so the
bundle stays small. The automatic judge score is left out on purpose: it would
anchor the human.

    python -m apps.ocr.benchmarks.recon.export_judge_batch ~/ocr-bench/arena \
        --out arena-bundle.json --batch arena-2026-11
"""

from __future__ import annotations

import argparse
import base64
import itertools
import json
import random
import re
from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Any

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from PIL import Image

MAX_WIDTH = 1400
JPEG_QUALITY = 80
_ARABIC = re.compile(r"[\u0600-\u06FF]")
_LATIN = re.compile(r"[A-Za-z]")


def page_data_url(
    path: Path, *, max_width: int = MAX_WIDTH, quality: int = JPEG_QUALITY
) -> str:
    """Return the page as a JPEG data URL, shrunk to ``max_width`` (never enlarged)."""
    with Image.open(path) as image:
        rgb = image.convert("RGB")
    if rgb.width > max_width:
        height = max(1, round(rgb.height * max_width / rgb.width))
        rgb = rgb.resize((max_width, height), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    rgb.save(buffer, format="JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def _cell(text: str) -> str:
    return text.strip().replace("|", "\\|").replace("\n", "<br>")


def _table_markdown(table: Table) -> str:
    rows = [[_cell(c.text) for c in row.cells] for row in table.rows]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [[*r, *[""] * (width - len(r))] for r in rows]
    lines = [
        "| " + " | ".join(rows[0]) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def _paragraph_markdown(paragraph: Paragraph) -> str:
    text = paragraph.text.strip()
    if not text:
        return ""
    style = (paragraph.style.name if paragraph.style is not None else "") or ""
    heading = re.match(r"(?:Heading|عنوان)\s*(\d)", style)
    if style == "Title":
        return f"# {text}"
    if heading:
        return f"{'#' * min(int(heading.group(1)), 6)} {text}"
    if style.startswith("List"):
        return f"- {text}"
    return text.replace("|", "\\|")


def docx_markdown(path: Path) -> str:
    """Return a Word file as Markdown: document order, tables as pipe tables."""
    doc = Document(str(path))
    blocks: list[str] = []
    for child in doc.element.body.iterchildren():
        if child.tag.endswith("}p"):
            block = _paragraph_markdown(Paragraph(child, doc))
        elif child.tag.endswith("}tbl"):
            block = _table_markdown(Table(child, doc))
        else:
            continue
        if block:
            blocks.append(block)
    return "\n\n".join(blocks)


def _lang(text: str) -> str:
    arabic, latin = len(_ARABIC.findall(text)), len(_LATIN.findall(text))
    if not arabic and not latin:
        return "?"
    return "fa" if arabic >= latin else "en"


def _good(entry: dict[str, Any]) -> bool:
    return not entry.get("error") and bool(entry.get("pages"))


def build_bundle(
    arena: Path,
    *,
    batch: str,
    seed: int = 0,
    max_width: int = MAX_WIDTH,
    quality: int = JPEG_QUALITY,
    max_pairs_per_file: int | None = None,
) -> dict[str, Any]:
    """Build the bundle dict (see module docstring) from an arena folder."""
    manifest = json.loads((arena / "manifest.json").read_text(encoding="utf-8"))
    files = {f["name"]: f for f in manifest["files"]}
    good = [e for e in manifest["entries"] if _good(e) and e["file"] in files]
    names = sorted({f"{e['method']}@{e['model']}" for e in good})
    ids = {name: f"S{i}" for i, name in enumerate(names, 1)}
    rng = random.Random(seed)  # ruff: ignore[suspicious-non-cryptographic-random-usage]

    by_file: dict[str, dict[str, dict[str, Any]]] = {}
    for e in good:
        by_file.setdefault(e["file"], {})[ids[f"{e['method']}@{e['model']}"]] = e

    pairs: list[dict[str, str]] = []
    used: dict[str, set[str]] = {}
    for file in sorted(by_file):
        combos = list(itertools.combinations(sorted(by_file[file]), 2))
        if max_pairs_per_file is not None and len(combos) > max_pairs_per_file:
            combos = rng.sample(combos, max_pairs_per_file)
        for left, right in combos:
            a, b = (left, right) if rng.random() < 0.5 else (right, left)
            pairs.append({"sid": file, "A": a, "B": b})
            used.setdefault(file, set()).update((a, b))
    rng.shuffle(pairs)
    for i, p in enumerate(pairs, 1):
        p["pair"] = f"P{i:03d}"

    candidates: dict[str, dict[str, dict[str, Any]]] = {}
    langs: dict[str, str] = {}
    for file, systems in used.items():
        for system in sorted(systems):
            e = by_file[file][system]
            docx = e.get("docx")
            text = (
                docx_markdown(arena / docx) if docx and (arena / docx).exists() else ""
            )
            candidates.setdefault(system, {})[file] = {
                "text": text,
                "images": [
                    page_data_url(arena / p, max_width=max_width, quality=quality)
                    for p in e["pages"]
                ],
            }
            if file not in langs or langs[file] == "?":
                langs[file] = _lang(text)

    sources = [
        {
            "id": file,
            "family": files[file].get("kind") or "?",
            "lang": langs.get(file, "?"),
            "text": "",
            "images": [
                page_data_url(arena / p, max_width=max_width, quality=quality)
                for p in files[file]["pages"]
            ],
        }
        for file in sorted(used)
    ]
    return {
        "batch": batch,
        "kind": "ocr",
        "created": date.today().isoformat(),
        "systems": {ids[n]: n for n in names if ids[n] in candidates},
        "sources": sources,
        "candidates": candidates,
        "pairs": sorted(pairs, key=lambda p: p["pair"]),
    }


def main(argv: list[str] | None = None) -> None:
    """Command line entry: arena folder in, bundle JSON out."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("arena", type=Path, help="folder with manifest.json")
    parser.add_argument("--out", type=Path, required=True, help="bundle JSON to write")
    parser.add_argument("--batch", default=f"ocr-arena-{date.today():%Y%m%d}")
    parser.add_argument("--seed", type=int, default=0, help="A/B order and sampling")
    parser.add_argument("--max-width", type=int, default=MAX_WIDTH)
    parser.add_argument("--quality", type=int, default=JPEG_QUALITY)
    parser.add_argument(
        "--max-pairs-per-file",
        type=int,
        default=None,
        help="sample at most this many pairs per file (default: every pair)",
    )
    args = parser.parse_args(argv)
    if not (args.arena / "manifest.json").exists():
        parser.error(f"no manifest.json in {args.arena}")
    bundle = build_bundle(
        args.arena,
        batch=args.batch,
        seed=args.seed,
        max_width=args.max_width,
        quality=args.quality,
        max_pairs_per_file=args.max_pairs_per_file,
    )
    args.out.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    size = args.out.stat().st_size / 1e6
    print(  # ruff: ignore[print]
        f"{args.out}: {len(bundle['sources'])} sources, "
        f"{len(bundle['pairs'])} pairs, {size:.1f} MB"
    )


if __name__ == "__main__":
    main()
