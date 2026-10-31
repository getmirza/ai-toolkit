"""
The rebuild benchmark on the owner's real pages (no exact truth).

The synthetic documents (make_docs.py) have exact truth but are too easy:
native mode was near perfect on them and failed on the owner's own PDFs
(2026-10-30). Real pages have no exact truth, so each output is scored
against two references written independently by two strong models
(``~/ocr-bench/out/ref@*/<page>.md``) and by the visual judge:

- text error:   character error rate against each reference, averaged;
- numbers kept: numbers both references agree on, found in the output;
- judge:        major differences between the original page and the
                rebuilt Word page;
- cost, time:   as in compare.py.

    python -m apps.ocr.benchmarks.recon.real --pipelines native,page \\
        --models antigravity/gemini-3.8-flash-low --judge anthropic/claude-5-sonnet
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from io import BytesIO
from pathlib import Path

import pymupdf
from PIL import Image

from apps.ocr.benchmarks import metrics
from apps.ocr.benchmarks.recon import evaluator, style_check
from apps.ocr.benchmarks.recon.compare import _slug, run_one

ROOT = Path.home() / "ocr-bench"
SET = ROOT / "set"
REFS = [ROOT / "out" / "ref@gpt-6.1-terra", ROOT / "out" / "ref@claude-sonnet"]
# The owner's own digital pages (kind digital_* or slide in set/meta.json).
DEFAULT_PAGES = [
    "manual-text",
    "manual-form",
    "manual-toc",
    "manual-shots",
    "sadad-table",
    "oit-text",
    "servicedoc",
    "word-doc",
    "llms-en",
    "test-en",
    "deck-body",
]


def _prep(text: str) -> str:
    return metrics.content_only(metrics.normalize_benchmark_text(text))


def _text_error(output: str, refs: list[str]) -> float:
    return statistics.mean(min(1.5, metrics.cer(_prep(r), _prep(output))) for r in refs)


def _numbers_kept(output: str, refs: list[str]) -> float | None:
    agreed = set(evaluator.numbers(refs[0])) & set(evaluator.numbers(refs[1]))
    if not agreed:
        return None
    got = set(evaluator.numbers(output))
    return len(agreed & got) / len(agreed)


def _docx_text(docx: Path) -> str:
    inv = evaluator.inventory(docx)
    return inv["text"]


def _stack(pages: list[Image.Image]) -> Image.Image | None:
    """All rebuilt pages one above the other: content that flowed on is not missing."""
    if not pages:
        return None
    width = max(p.width for p in pages)
    canvas = Image.new("RGB", (width, sum(p.height for p in pages)), "white")
    y = 0
    for page_image in pages:
        canvas.paste(page_image, (0, y))
        y += page_image.height
    return canvas


def _judge(page: str, docx: Path, model: str) -> list[str]:
    cache = docx.with_suffix(f".judge.{_slug(model)}.json")
    if not cache.exists():
        pdf = style_check.docx_to_pdf(docx)
        pages = [
            Image.open(BytesIO(p.get_pixmap(dpi=150).tobytes("png"))).convert("RGB")
            for p in pymupdf.open(stream=pdf, filetype="pdf")
        ]
        source = Image.open(SET / f"{page}.png").convert("RGB")
        cache.write_text(
            json.dumps(
                evaluator.judge(source, _stack(pages), model), ensure_ascii=False
            )
        )
    verdict = json.loads(cache.read_text())
    return [
        d.get("what", "")
        for d in verdict.get("differences", [])
        if d.get("severity") == "major"
    ]


async def main() -> None:
    """Run what is missing, score every page, print one table per pipeline."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", required=True)
    parser.add_argument("--pipelines", default="native,page")
    parser.add_argument("--pages", default=",".join(DEFAULT_PAGES))
    parser.add_argument("--out", type=Path, default=ROOT / "real")
    parser.add_argument("--judge")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    rows = []
    for pipeline in args.pipelines.split(","):
        for model in args.models.split(","):
            for page in args.pages.split(","):
                run_dir = args.out / f"{pipeline}@{_slug(model)}" / page
                if args.force or not (run_dir / "run.json").exists():
                    fake_doc = args.out / "_sources" / page
                    fake_doc.mkdir(parents=True, exist_ok=True)
                    source = fake_doc / "source.pdf"
                    if not source.exists():
                        source.write_bytes((SET / f"{page}.pdf").read_bytes())
                    for stale in run_dir.glob("*.judge.*.json"):
                        stale.unlink()  # a new Word file needs a new verdict
                    await run_one(pipeline, model, fake_doc, run_dir)
                record = json.loads((run_dir / "run.json").read_text())
                docx = run_dir / "word.docx"
                refs = [(r / f"{page}.md").read_text() for r in REFS]
                row = {"pipeline": pipeline, "model": model, "page": page, **record}
                if docx.exists():
                    text = _docx_text(docx)
                    row["text_error"] = _text_error(text, refs)
                    row["numbers_kept"] = _numbers_kept(text, refs)
                    if args.judge:
                        row["judge_notes"] = _judge(page, docx, args.judge)
                        row["judge_major"] = len(row["judge_notes"])
                rows.append(row)
                print(
                    page,
                    pipeline,
                    f"err={row.get('text_error', -1):.3f}",
                    f"nums={row.get('numbers_kept')}",
                    f"major={row.get('judge_major')}",
                    flush=True,
                )

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (args.out / f"results-{stamp}.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1)
    )
    for pipeline in args.pipelines.split(","):
        mine = [r for r in rows if r["pipeline"] == pipeline and "text_error" in r]
        if not mine:
            continue
        nums = [r["numbers_kept"] for r in mine if r.get("numbers_kept") is not None]
        majors = [r["judge_major"] for r in mine if "judge_major" in r]
        coins = sum(r["cost_usd"] for r in mine) * 100 / max(1, len(mine))
        print(  # ruff: ignore[print] -- the summary is the output
            f"{pipeline}: text error {statistics.mean(r['text_error'] for r in mine):.3f}"
            f" | numbers kept {statistics.mean(nums):.0%}"
            if nums
            else "",
            f"| judge major/page {statistics.mean(majors):.1f}" if majors else "",
            f"| coins/page {coins:.2f}",
        )


if __name__ == "__main__":
    asyncio.run(main())
