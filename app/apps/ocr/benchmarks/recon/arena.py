r"""
OCR arena: every method and model on the same real files, ready to look at.

For each file, method and model this runs the rebuild once (cached), prints
each Word file back to page pictures, scores it automatically, and writes one
``manifest.json`` that the online comparison page reads. The owner then looks
at the pages side by side and gives his own score on that page.

Automatic scores:
- ``judge``: a model that is not one of the contenders looks at the original
  page next to the rebuilt page and lists what is missing or wrong (major or
  minor); ``judge_score`` = 10 - 2 per major - 0.5 per minor, never below 0.
- ``roundtrip``: only for files with a real text layer; lost words, broken
  paragraphs and words in place (``roundtrip.roundtrip_score``).

    python -m apps.ocr.benchmarks.recon.arena --out ~/ocr-bench/arena
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from io import BytesIO
from pathlib import Path

import pymupdf
from PIL import Image

from apps.ocr.benchmarks.recon import evaluator, roundtrip, style_check
from apps.ocr.benchmarks.recon.compare import _slug, price_usd, run_one
from apps.ocr.benchmarks.recon.pipelines import PRODUCTION

logger = logging.getLogger("ocr.arena")

SET = Path.home() / "ocr-bench" / "set"
# Real pages of every kind the site gets (name, kind shown to the owner).
FILES = {
    "manual-text": "متن ورد",
    "manual-toc": "فهرست مطالب",
    "sadad-table": "جدول",
    "servicedoc": "سند چندصفحه‌ای ورد",
    "word-doc": "سند ورد",
    "deck-body": "اسلاید طراحی‌شده",
    "llms-en": "اینفوگرافی انگلیسی",
    "print-en1": "گزارش چاپی انگلیسی",
    "scan-doc1": "اسکن سند",
    "scan-form2": "اسکن فرم",
    "photo-app1-fa": "عکس صفحه‌ی گوشی",
    "photo-quote-fa": "عکس متن",
}
# Methods: element = Paddle finds the parts, then one model call per part;
# page = one model call per page; native = text read from the PDF itself.
MODELS = [
    PRODUCTION,
    "antigravity/gemini-3.8-flash-low",
    "agy/gemini-3.8-flash-high",
    "agy/claude-sonnet-4-6",
]
METHODS = {"element": MODELS, "page": MODELS, "native": [PRODUCTION]}
JUDGE = "anthropic/claude-5-sonnet"
PAGE_DPI = 110
# Minor issues count, but past MAX_MINORS they no longer lower the score:
# a long list of small notes must not sink a page with nothing major wrong.
MAJOR_COST, MINOR_COST, MAX_MINORS = 2.0, 0.5, 6


def _jpeg(image: Image.Image, path: Path) -> str:
    image.convert("RGB").save(path, format="JPEG", quality=80, optimize=True)
    return path.name


def _pdf_pages(pdf: bytes, dpi: int = PAGE_DPI) -> list[Image.Image]:
    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        return [
            Image.open(BytesIO(p.get_pixmap(dpi=dpi).tobytes("png"))).convert("RGB")
            for p in doc
        ]


def judge_score(verdicts: list[dict]) -> float:
    """10 minus 2 per major and 0.5 per minor difference (up to 6), never below 0."""
    diffs = [d for v in verdicts for d in v.get("differences", [])]
    major = sum(1 for d in diffs if d.get("severity") == "major")
    minor = min(MAX_MINORS, len(diffs) - major)
    return max(0.0, 10.0 - MAJOR_COST * major - MINOR_COST * minor)


def _cost_usd(record: dict) -> float:
    """Return the run's cost; calls saved before their model had a price are priced now."""
    if not record.get("unpriced_calls") or len(record["served_models"]) != 1:
        return record["cost_usd"]
    late = price_usd(
        record["served_models"][0],
        record["prompt_tokens"],
        record["completion_tokens"],
    )
    return late if late is not None else record["cost_usd"]


def _judge(sources: list[Image.Image], rebuilt: list[Image.Image], cache: Path) -> list:
    if not cache.exists():
        verdicts = [
            evaluator.judge(src, rebuilt[i] if i < len(rebuilt) else None, JUDGE)
            for i, src in enumerate(sources)
        ]
        cache.write_text(json.dumps(verdicts, ensure_ascii=False, indent=1))
    return json.loads(cache.read_text())


async def _entry(name: str, method: str, model: str, out: Path) -> dict:
    """Run (or reuse) one method+model on one file; return its manifest entry."""
    source_pdf = (SET / f"{name}.pdf").read_bytes()
    run_dir = out / "runs" / name / f"{method}@{_slug(model)}"
    if not (run_dir / "run.json").exists():
        doc_dir = out / "sources" / name
        doc_dir.mkdir(parents=True, exist_ok=True)
        (doc_dir / "source.pdf").write_bytes(source_pdf)
        await run_one(method, model, doc_dir, run_dir)
    record = json.loads((run_dir / "run.json").read_text())
    entry = {
        "file": name,
        "method": method,
        "model": model,
        # A page the model never read is a failure, even when Word was built.
        "error": record["error"]
        or (
            f"pages not read: {record['failed_pages']}"
            if record["failed_pages"]
            else None
        ),
        "seconds": record["seconds"],
        "coins": round(_cost_usd(record) * 100, 2),
        "served_models": record["served_models"],
        "pages": [],
    }
    docx = run_dir / "word.docx"
    if not docx.exists():
        return entry
    entry["docx"] = str(docx.relative_to(out))
    try:
        rebuilt_pdf = style_check.docx_to_pdf(docx)
    except Exception as exc:
        entry["error"] = entry["error"] or f"Word file does not open: {exc}"[:200]
        return entry
    for i, page in enumerate(_pdf_pages(rebuilt_pdf)):
        entry["pages"].append(
            str((run_dir / _jpeg(page, run_dir / f"page-{i + 1}.jpg")).relative_to(out))
        )
    verdicts = _judge(
        _pdf_pages(source_pdf, dpi=150),
        _pdf_pages(rebuilt_pdf, dpi=150),
        run_dir / "judge.json",
    )
    entry["judge_score"] = judge_score(verdicts)
    entry["judge_notes"] = [
        {"severity": d.get("severity"), "what": d.get("what", "")[:200]}
        for v in verdicts
        for d in v.get("differences", [])
    ]
    with pymupdf.open(stream=source_pdf, filetype="pdf") as doc:
        has_text = any(roundtrip.has_real_text(p) for p in doc)
    if has_text:
        score = roundtrip.roundtrip_score(source_pdf, rebuilt_pdf)
        entry["roundtrip"] = {
            k: score.get(k)
            for k in ("penalty", "lost_words", "broken_paragraphs", "in_place")
        }
    return entry


def _source_entry(name: str, out: Path) -> dict:
    pdf = SET / f"{name}.pdf"
    folder = out / "sources" / name
    folder.mkdir(parents=True, exist_ok=True)
    pages = [
        str((folder / _jpeg(p, folder / f"page-{i + 1}.jpg")).relative_to(out))
        for i, p in enumerate(_pdf_pages(pdf.read_bytes()))
    ]
    with pymupdf.open(pdf) as doc:
        native = any(roundtrip.has_real_text(p) for p in doc)
    return {"name": name, "kind": FILES[name], "pages": pages, "native": native}


async def main() -> None:
    """Fill what is missing, then write manifest.json."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=Path.home() / "ocr-bench" / "arena")
    parser.add_argument("--files", default=",".join(FILES))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    files, entries = [], []
    for name in args.files.split(","):
        source = _source_entry(name, args.out)
        files.append(source)
        for method, models in METHODS.items():
            if method == "native" and not source["native"]:
                continue  # a scan or photo has no text of its own to read
            for model in models:
                try:
                    entry = await _entry(name, method, model, args.out)
                except Exception as exc:
                    logger.exception(
                        "arena.failed file=%s method=%s model=%s", name, method, model
                    )
                    entry = {
                        "file": name,
                        "method": method,
                        "model": model,
                        "error": f"{type(exc).__name__}: {exc}"[:300],
                        "pages": [],
                    }
                entries.append(entry)
                logger.info(
                    "arena.done file=%s method=%s model=%s judge=%s error=%s",
                    name, method, model, entry.get("judge_score"), entry.get("error"),
                )  # fmt: skip
                manifest = {"judge": JUDGE, "files": files, "entries": entries}
                (args.out / "manifest.json").write_text(
                    json.dumps(manifest, ensure_ascii=False, indent=1)
                )
    logger.info("arena.finished entries=%d", len(entries))


if __name__ == "__main__":
    asyncio.run(main())
