"""
Compare models x pipelines on rebuilding known documents into Word.

One command answers "is this new model better, and what does it cost?":

    python -m apps.ocr.benchmarks.recon.compare \
        --models antigravity/gemini-3.8-flash-low,gpt-6-luna \
        --pipelines element,page \
        --corpus ~/ocr-bench/recon --out ~/ocr-bench/compare

For every model, pipeline and document it runs the pipeline once (results
are kept, so adding a model later only runs the new model), scores every Word
file it produced against the document's known truth (evaluator.py), and
writes one table: quality, coins per page, seconds per page, calls per page.
``--judge <model>`` adds a visual check: a model compares each rebuilt page
with the original and counts the major differences.

The corpus comes from make_docs.py (documents whose content is known exactly).
1 coin = 1 US cent (owner, 2026-10-30).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import statistics
import tempfile
import time
from dataclasses import asdict
from io import BytesIO
from pathlib import Path

import pymupdf
from PIL import Image

from apps.ocr.benchmarks.engines import UsageRecorder
from apps.ocr.benchmarks.recon import evaluator, style_check
from apps.ocr.benchmarks.recon.pipelines import PIPELINES, Rebuild

COINS_PER_USD = 100

# List prices in USD per 1M tokens (input, output), matched by the longest
# name prefix after the provider. Subscription models (Antigravity through
# Omniroute) cost us quota, not money; they are priced at the list price of
# the same model so pipelines stay comparable.
PRICES: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.8-flash": (0.825, 4.125),
    "gemini-3.1-pro": (2.0, 12.0),
    "gpt-6-luna": (0.10, 0.50),
    "gpt-5.4-nano": (0.20, 1.25),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-6.1-terra": (1.25, 10.0),
    "qwen3-vl-235b-a22b-instruct": (0.20, 0.80),
    "claude-sonnet-4-6": (3.0, 15.0),
}

# The quality columns of the report, in order: (key, Persian label).
COLUMNS = [
    ("numbers", "عدد درست"),
    ("text_found", "متن پیدا شد"),
    ("heading_kept", "تیتر"),
    ("list_kept", "فهرست"),
    ("table_rows_exact", "ردیف جدول"),
    ("table_rows_reversed", "ستون برعکس"),
    ("pictures", "عکس"),
    ("header_footer", "سربرگ"),
    ("page_field", "شماره صفحه"),
    ("equations", "فرمول"),
    ("font", "فونت"),
    ("size", "اندازه‌ی متن"),
    ("picture_placed", "عکس سر جایش"),
]


def price_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float | None:
    """List-price cost of one call; None when the model is not in PRICES."""
    name = model.split("/")[-1]
    match = max((p for p in PRICES if name.startswith(p)), key=len, default=None)
    if match is None:
        return None
    rate_in, rate_out = PRICES[match]
    return (prompt_tokens * rate_in + completion_tokens * rate_out) / 1e6


def _slug(model: str) -> str:
    return model.replace("/", "_").replace(":", "_")


# ── running ─────────────────────────────────────────────────────────────────


def _save_run(
    run_dir: Path,
    pipeline: str,
    model: str,
    doc: Path,
    rebuild: Rebuild | None,
    error: str | None,
    seconds: float,
    recorder: UsageRecorder,
) -> dict:
    """Write the Word files and run.json of one run; return the run record."""
    run_dir.mkdir(parents=True, exist_ok=True)
    for name, data in (rebuild.outputs if rebuild else {}).items():
        (run_dir / f"{name}.docx").write_bytes(data)
    calls = [asdict(c) for c in recorder.calls]
    priced = [
        price_usd(c["model"], c["prompt_tokens"], c["completion_tokens"]) for c in calls
    ]
    record = {
        "pipeline": pipeline,
        "model": model,
        "doc": doc.name,
        "error": error,
        "seconds": round(seconds, 1),
        "pages": rebuild.pages if rebuild else 0,
        "failed_pages": rebuild.failed_pages if rebuild else [],
        "calls": len(calls),
        "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
        "completion_tokens": sum(c["completion_tokens"] for c in calls),
        "cost_usd": sum(p for p in priced if p is not None),
        "unpriced_calls": sum(1 for p in priced if p is None),
        "served_models": sorted({c["model"] for c in calls}),
    }
    (run_dir / "run.json").write_text(json.dumps(record, ensure_ascii=False, indent=1))
    return record


async def run_one(pipeline: str, model: str, doc: Path, run_dir: Path) -> dict:
    """Run one pipeline with one model on one document; save Word files and run.json."""
    recorder = UsageRecorder(purpose=pipeline)
    workdir = Path(tempfile.mkdtemp(prefix="recon_"))
    started = time.time()
    try:
        rebuild = await PIPELINES[pipeline](
            (doc / "source.pdf").read_bytes(), model, recorder, workdir
        )
        error = None
    except Exception as exc:
        rebuild, error = None, f"{type(exc).__name__}: {exc}"[:400]
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    seconds = time.time() - started

    record = _save_run(run_dir, pipeline, model, doc, rebuild, error, seconds, recorder)
    return record


# ── scoring ─────────────────────────────────────────────────────────────────


def _share(elements: list[dict], types: set[str], key: str = "found") -> float | None:
    values = [
        float(e[key]) for e in elements if e["type"] in types and e.get(key) is not None
    ]
    return statistics.mean(values) if values else None


def _ratio(found: int, expected: int) -> float | None:
    return min(1.0, found / expected) if expected else None


def score_docx(docx: Path, doc: Path, judge_model: str | None) -> dict:
    """Score one Word file against the document's truth (and the judge, if asked)."""
    truth = json.loads((doc / "truth.json").read_text())
    scored = evaluator.truth_score(evaluator.inventory(docx), truth)
    elements = scored["elements"]
    tables = [e for e in elements if e["type"] == "table"]
    pictures = scored["pictures"]
    result = {
        "numbers": scored["numbers"]["recall"],
        "text_found": _share(
            elements, {"title", "heading", "paragraph", "caption", "list_item"}
        ),
        "heading_kept": _share(elements, {"title", "heading"}, "kept_as_heading"),
        "list_kept": _share(elements, {"list_item"}, "kept_as_list"),
        "table_rows_exact": statistics.mean(t["rows_exact"] for t in tables)
        if tables
        else None,
        "table_rows_reversed": statistics.mean(t["rows_reversed"] for t in tables)
        if tables
        else None,
        "pictures": _ratio(
            pictures["found"] + pictures["native_charts"], pictures["expected"]
        ),
        "header_footer": _share(
            elements, {"header", "footer"}, "in_header_footer_part"
        ),
        "page_field": _share(elements, {"footer"}, "page_field"),
        "equations": _ratio(scored["formulas"]["omml"], scored["formulas"]["expected"]),
        "misses": scored["misses"],
    }
    try:
        pdf = style_check.docx_to_pdf(docx)
        result["opens"] = True
    except Exception:
        pdf, result["opens"] = None, False
        result["misses"].append("file does not open in LibreOffice")
    rendered = []
    if pdf is not None:
        result.update(
            style_check.style_score(truth, (doc / "source.pdf").read_bytes(), pdf)
        )
        result["misses"] += result.pop("style_misses")
        rendered = [
            Image.open(BytesIO(page.get_pixmap(dpi=150).tobytes("png"))).convert("RGB")
            for page in pymupdf.open(stream=pdf, filetype="pdf")
        ]
    if judge_model:
        cache = docx.with_suffix(f".judge.{_slug(judge_model)}.json")
        if not cache.exists():
            sources = [
                Image.open(p).convert("RGB") for p in sorted(doc.glob("source-p*.png"))
            ]
            verdicts = [
                evaluator.judge(
                    src, rendered[i] if i < len(rendered) else None, judge_model
                )
                for i, src in enumerate(sources)
            ]
            cache.write_text(json.dumps(verdicts, ensure_ascii=False, indent=1))
        verdicts = json.loads(cache.read_text())
        majors = [
            d
            for v in verdicts
            for d in v.get("differences", [])
            if d.get("severity") == "major"
        ]
        result["judge_major"] = len(majors)
        result["judge_notes"] = [d.get("what", "")[:160] for d in majors]
    return result


# ── report ──────────────────────────────────────────────────────────────────


def _cell(values: list[float | None], percent: bool = True) -> str:
    present = [v for v in values if v is not None]
    if not present:
        return "-"
    mean = statistics.mean(present)
    return f"{mean:.0%}" if percent else f"{mean:.1f}"


def summarize(rows: list[dict], judged: bool) -> str:
    """One Markdown table: a row per pipeline / Word output / model."""
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["pipeline"], row["output"], row["model"]), []).append(
            row
        )
    head = ["پایپ‌لاین", "خروجی", "مدل"] + [label for _, label in COLUMNS]
    head += (["ایراد مهم داور در هر سند"] if judged else []) + [
        "سکه برای هر صفحه",
        "ثانیه برای هر صفحه",
        "فراخوانی برای هر صفحه",
        "باز می‌شود",
    ]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for (pipeline, output, model), group in sorted(groups.items()):
        pages = sum(r["pages"] or 1 for r in group)
        cells = [pipeline, output, model]
        cells += [_cell([r.get(key) for r in group]) for key, _ in COLUMNS]
        if judged:
            cells.append(_cell([r.get("judge_major") for r in group], percent=False))
        coins = sum(r["cost_usd"] for r in group) * COINS_PER_USD / pages
        unpriced = any(r["unpriced_calls"] for r in group)
        cells += [
            f"{coins:.2f}" + (" (قیمت ناقص)" if unpriced else ""),
            f"{sum(r['seconds'] for r in group) / pages:.1f}",
            f"{sum(r['calls'] for r in group) / pages:.1f}",
            f"{sum(1 for r in group if r.get('opens'))}/{len(group)}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


async def main() -> None:
    """Parse arguments, run what is missing, score everything, write the report."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", required=True, help="comma-separated model names")
    parser.add_argument("--pipelines", default=",".join(PIPELINES))
    parser.add_argument(
        "--corpus", type=Path, default=Path.home() / "ocr-bench" / "recon2"
    )
    parser.add_argument(
        "--out", type=Path, default=Path.home() / "ocr-bench" / "compare"
    )
    parser.add_argument("--docs", help="comma-separated document names (default: all)")
    parser.add_argument(
        "--judge", help="model that compares rebuilt pages with the originals"
    )
    parser.add_argument(
        "--force", action="store_true", help="run again even if results exist"
    )
    args = parser.parse_args()

    docs = sorted(p for p in args.corpus.iterdir() if (p / "truth.json").exists())
    if args.docs:
        docs = [d for d in docs if d.name in args.docs.split(",")]
    rows: list[dict] = []
    for pipeline in args.pipelines.split(","):
        for model in args.models.split(","):
            for doc in docs:
                run_dir = args.out / "runs" / f"{pipeline}@{_slug(model)}" / doc.name
                if args.force or not (run_dir / "run.json").exists():
                    record = await run_one(pipeline, model, doc, run_dir)
                    print(  # ruff: ignore[print] -- progress line
                        "ran",
                        pipeline,
                        model,
                        doc.name,
                        f"{record['seconds']}s",
                        record["error"] or "",
                        flush=True,
                    )
                record = json.loads((run_dir / "run.json").read_text())
                rows.extend(
                    {**record, "output": docx.stem, **score_docx(docx, doc, args.judge)}
                    for docx in sorted(run_dir.glob("*.docx"))
                )

    report = summarize(rows, judged=bool(args.judge))
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (args.out / f"report-{stamp}.md").write_text(report + "\n")
    (args.out / f"results-{stamp}.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1)
    )
    print(report)  # ruff: ignore[print] -- the report is the output
    print(f"\nsaved: {args.out}/report-{stamp}.md")  # ruff: ignore[print]


if __name__ == "__main__":
    asyncio.run(main())
