r"""
Score every method by round trip on real pages: rebuild, print to PDF, compare.

Each pipeline runs once per page (cached in --out); each of its Word outputs
(``word`` flowing, ``layout`` fixed positions, ``site`` what users get today)
is printed to PDF and compared with the source by ``roundtrip.roundtrip_score``.
Pages with real text and picture pages are summed up apart, because only
picture pages have ``text_area`` and only text pages have fonts to compare.

    python -m apps.ocr.benchmarks.recon.roundtrip_run \\
        --pipelines native,page,element --model antigravity/gemini-3.8-flash-low
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import pymupdf

from apps.ocr.benchmarks.recon import roundtrip, style_check
from apps.ocr.benchmarks.recon.compare import _slug, run_one

ROOT = Path.home() / "ocr-bench"
SET = ROOT / "set"
TEXT_PAGES = [
    "manual-text", "manual-form", "manual-toc", "manual-shots", "sadad-table",
    "oit-text", "servicedoc", "word-doc", "llms-en", "test-en", "deck-body",
]  # fmt: skip
PICTURE_PAGES = [
    "deck-cover", "scan-doc1", "scan-doc2", "scan-form1", "scan-form2",
    "photo-app1-fa", "photo-quote-fa", "print-en1",
    "comic-1", "comic-2", "comic-3", "comic-4",
]  # fmt: skip
METRICS = [
    "penalty", "text_found", "in_place", "font", "size", "paragraphs", "text_area",
    "pictures",
]  # fmt: skip
# Shown as numbers, not shares: cost per 100 source words (lower is better).
COUNTS = {"penalty"}


def _score(run_dir: Path, output: str, source_pdf: bytes) -> dict | None:
    """Round-trip score of one Word output, cached next to it."""
    docx = run_dir / f"{output}.docx"
    if not docx.exists():
        return None
    cache = run_dir / f"{output}.roundtrip.json"
    if cache.exists() and cache.stat().st_mtime >= docx.stat().st_mtime:
        return json.loads(cache.read_text())
    try:
        rebuilt_pdf = style_check.docx_to_pdf(docx)
    except Exception as exc:
        # Not cached: LibreOffice may be missing here (the service image has
        # none); a later --score-only run on the host scores it.
        return {"error": f"print failed: {type(exc).__name__}"}
    score = roundtrip.roundtrip_score(source_pdf, rebuilt_pdf)
    cache.write_text(json.dumps(score))
    return score


def _cell(values: list[float], metric: str = "") -> str:
    if not values:
        return "-"
    mean = statistics.mean(values)
    return f"{mean:.1f}" if metric in COUNTS else f"{mean:.0%}"


def summarize(rows: list[dict]) -> str:
    """One table per page kind: a line per pipeline and output."""
    out = []
    for kind in ("text", "picture"):
        mine = [r for r in rows if r["kind"] == kind]
        if not mine:
            continue
        out.append(f"\n## {kind} pages\n")
        head = " | ".join(METRICS)
        out.append(f"| method | output | {head} | coins/page | s/page |")
        out.append("|" + "---|" * (len(METRICS) + 4))
        for key in sorted({(r["pipeline"], r["output"]) for r in mine}):
            group = [r for r in mine if (r["pipeline"], r["output"]) == key]
            cells = [
                _cell([r[m] for r in group if r.get(m) is not None], m)
                for m in METRICS
            ]
            coins = statistics.mean(r["cost_usd"] * 100 for r in group)
            secs = statistics.mean(r["seconds"] for r in group)
            out.append(
                f"| {key[0]} | {key[1]} | " + " | ".join(cells)
                + f" | {coins:.2f} | {secs:.0f} |"
            )  # fmt: skip
    return "\n".join(out)


async def main() -> None:
    """Run what is missing, score every output, print the tables."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--pipelines", default="native,page,element")
    parser.add_argument("--outputs", default="word,layout,site")
    parser.add_argument("--pages", default=",".join(TEXT_PAGES + PICTURE_PAGES))
    parser.add_argument("--out", type=Path, default=ROOT / "roundtrip")
    parser.add_argument(
        "--score-only", action="store_true", help="never call a model; score saved runs"
    )
    args = parser.parse_args()

    rows = []
    for page in args.pages.split(","):
        source_pdf = (SET / f"{page}.pdf").read_bytes()
        with pymupdf.open(stream=source_pdf, filetype="pdf") as doc:
            real = any(roundtrip.has_real_text(p) for p in doc)
        kind = "text" if real else "picture"
        for pipeline in args.pipelines.split(","):
            if pipeline == "comic" and not page.startswith("comic"):
                continue
            run_dir = args.out / f"{pipeline}@{_slug(args.model)}" / page
            if not (run_dir / "run.json").exists():
                if args.score_only:
                    continue
                source_dir = args.out / "_sources" / page
                source_dir.mkdir(parents=True, exist_ok=True)
                (source_dir / "source.pdf").write_bytes(source_pdf)
                await run_one(pipeline, args.model, source_dir, run_dir)
            record = json.loads((run_dir / "run.json").read_text())
            for output in args.outputs.split(","):
                score = _score(run_dir, output, source_pdf)
                if score is None:
                    continue
                row = {"page": page, "kind": kind, "pipeline": pipeline,
                       "output": output, **record, **score}  # fmt: skip
                rows.append(row)
                print(page, pipeline, output, {m: score.get(m) for m in METRICS},  # ruff: ignore[print] -- progress
                      flush=True)  # fmt: skip

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (args.out / f"results-{stamp}.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1)
    )
    table = summarize(rows)
    (args.out / f"table-{stamp}.md").write_text(table)
    print(table)  # ruff: ignore[print] -- the table is the output


if __name__ == "__main__":
    asyncio.run(main())
