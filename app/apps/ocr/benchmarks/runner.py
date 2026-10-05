"""
Benchmark runner CLI.

Usage (from ``app/``, inside the service image so all engine deps exist):

    python -m apps.ocr.benchmarks.runner \
        --options "llm@google/gemini-3.1-flash-lite,di@google/gemini-3.1-flash-lite" \
        --tag myrun

Results land in ``apps/ocr/benchmarks/results/<tag>/`` as ``run.jsonl`` plus
aggregated ``summary.json`` / ``summary.csv``.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import time
from pathlib import Path
from typing import TextIO

from .corpus import BenchPage, Corpus, load_corpus
from .engines import ENGINES, EngineRunResult, parse_engine_options
from .metrics import (
    cer,
    cer_by_script,
    content_only,
    normalize_benchmark_text,
    structure_metrics,
    wer,
)

BENCH_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCH_DIR / "results"


def _score_page(page: BenchPage, result: EngineRunResult) -> dict:
    text = result.text or ""
    gt_text = page.ground_truth_text
    gt_md = page.ground_truth_markdown
    record: dict = {
        "engine": None,  # filled by caller
        "model": None,
        "item_id": page.item_id,
        "page_number": page.page_number,
        "kind": page.kind,
        "language": page.language,
        "error": result.error,
        "time_s": None,
        "calls": len(result.calls),
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "cost_usd_response": result.cost_usd or None,
        "cost_usd_estimated": result.estimated_cost_usd or None,
        "engine_stats": result.engine_stats,
    }
    if gt_text:
        raw_ref = gt_text
        norm_ref = normalize_benchmark_text(gt_text)
        norm_hyp = normalize_benchmark_text(text)
        content_ref = normalize_benchmark_text(content_only(gt_text))
        content_hyp = normalize_benchmark_text(content_only(text))
        record.update({
            "cer_raw": cer(raw_ref, text),
            "wer_raw": wer(raw_ref, text),
            "cer_norm": cer(norm_ref, norm_hyp),
            "wer_norm": wer(norm_ref, norm_hyp),
            "cer_content": cer(content_ref, content_hyp),
            "wer_content": wer(content_ref, content_hyp),
            "cer_by_script_norm": cer_by_script(norm_ref, norm_hyp),
        })
    else:
        record.update({
            "cer_raw": None,
            "wer_raw": None,
            "cer_norm": None,
            "wer_norm": None,
            "cer_content": None,
            "wer_content": None,
            "cer_by_script_norm": None,
        })
    if gt_md:
        record["structure"] = structure_metrics(gt_md, text)
    else:
        record["structure"] = None
    return record


async def _run_option(
    engine_name: str,
    model: str | None,
    pages: list[BenchPage],
    jsonl: TextIO,
) -> None:
    """Run one (engine, model) option over all pages with a shared engine."""
    engine = ENGINES[engine_name]()
    try:
        for page in pages:
            started = time.perf_counter()
            try:
                result = await engine.run_page(page.image_bytes, model)
            except Exception as exc:
                result = EngineRunResult(
                    text="", error=f"{type(exc).__name__}: {exc}"
                )
            elapsed = time.perf_counter() - started
            record = _score_page(page, result)
            record["engine"] = engine_name
            record["model"] = model
            record["time_s"] = elapsed
            record["text"] = result.text
            if result.error:
                print(
                    f"[fail] {engine_name}@{model} {page.item_id}"
                    f"#p{page.page_number}: {result.error}",
                    flush=True,
                )
            else:
                print(
                    f"[ok] {engine_name}@{model} {page.item_id}"
                    f"#p{page.page_number} cer_norm={record.get('cer_norm')}"
                    f" time={elapsed:.1f}s",
                    flush=True,
                )
            jsonl.write(json.dumps(record, ensure_ascii=False) + "\n")
            jsonl.flush()
    finally:
        await engine.close()


async def run_benchmark(
    options: list[tuple[str, str | None]],
    *,
    tag: str,
    include_real: bool = True,
    items_filter: list[str] | None = None,
    limit_pages: int | None = None,
) -> Path:
    """Run every (engine, model) option over the corpus and persist results."""
    corpus: Corpus = load_corpus(include_real=include_real)
    pages = corpus.pages
    if items_filter:
        pages = [p for p in pages if p.item_id in items_filter]
    if limit_pages:
        pages = pages[:limit_pages]

    out_dir = RESULTS_DIR / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "run.jsonl"
    with jsonl_path.open("a", encoding="utf-8") as jsonl:
        for engine_name, model in options:
            await _run_option(engine_name, model, pages, jsonl)

    _write_summaries(out_dir)
    return out_dir


def _write_summaries(out_dir: Path) -> None:
    records = [
        json.loads(line)
        for line in (out_dir / "run.jsonl").read_text().splitlines()
        if line.strip()
    ]
    groups: dict[tuple[str, str], list[dict]] = {}
    for record in records:
        key = (record["engine"], record["model"] or "")
        groups.setdefault(key, []).append(record)

    summary_rows = []
    for (engine, model), group in sorted(groups.items()):
        scored = [r for r in group if r.get("cer_norm") is not None]
        structured = [r for r in group if r.get("structure") is not None]
        row: dict = {
            "engine": engine,
            "model": model or "",
            "pages": len(group),
            "scored_pages": len(scored),
            "failed_pages": sum(1 for r in group if r.get("error") is not None),
            "cer_raw": _mean(scored, "cer_raw"),
            "cer_norm": _mean(scored, "cer_norm"),
            "wer_raw": _mean(scored, "wer_raw"),
            "wer_norm": _mean(scored, "wer_norm"),
            "cer_content": _mean(scored, "cer_content"),
            "wer_content": _mean(scored, "wer_content"),
            "cer_fa_norm": _mean_script(scored, "fa"),
            "cer_latin_norm": _mean_script(scored, "latin"),
            "cer_digit_norm": _mean_script(scored, "digit"),
            "heading_score": _mean_structure(structured, "heading_score"),
            "heading_text_f1": _mean_structure(structured, "heading_text_f1"),
            "table_score": _mean_structure(structured, "table_score"),
            "list_score": _mean_structure(structured, "list_score"),
            "time_s_per_page": _mean(group, "time_s"),
            "calls_per_page": _mean(group, "calls"),
            "prompt_tokens_per_page": _mean(group, "prompt_tokens"),
            "completion_tokens_per_page": _mean(group, "completion_tokens"),
            "cost_usd_per_page_response": _mean(group, "cost_usd_response"),
            "cost_usd_per_page_estimated": _mean(group, "cost_usd_estimated"),
        }
        summary_rows.append(row)

    (out_dir / "summary.json").write_text(
        json.dumps(summary_rows, indent=2, ensure_ascii=False)
    )
    if summary_rows:
        with (out_dir / "summary.csv").open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0]))
            writer.writeheader()
            writer.writerows(summary_rows)


def _mean(rows: list[dict], key: str) -> float | None:
    values = [r[key] for r in rows if r.get(key) is not None]
    return sum(values) / len(values) if values else None


def _mean_script(rows: list[dict], cls: str) -> float | None:
    values = [
        float(scripts[cls])
        for r in rows
        if (scripts := r.get("cer_by_script_norm")) and scripts.get(cls) is not None
    ]
    return sum(values) / len(values) if values else None


def _mean_structure(rows: list[dict], key: str) -> float | None:
    values = [
        float(structure[key])
        for r in rows
        if (structure := r.get("structure")) and structure.get(key) is not None
    ]
    return sum(values) / len(values) if values else None


def main() -> None:
    """CLI entry point for the benchmark runner."""
    parser = argparse.ArgumentParser(description="OCR engine benchmark")
    parser.add_argument(
        "--options",
        required=True,
        help="Comma list of engine[@model], e.g. llm@model-a,di@model-b,paddle",
    )
    parser.add_argument("--tag", required=True, help="Output subdir under results/")
    parser.add_argument(
        "--synthetic-only",
        action="store_true",
        help="Skip the real Media corpus item",
    )
    parser.add_argument("--items", default=None, help="Comma list of item ids")
    parser.add_argument("--limit-pages", type=int, default=None)
    args = parser.parse_args()

    options = parse_engine_options(args.options)
    out_dir = asyncio.run(
        run_benchmark(
            options,
            tag=args.tag,
            include_real=not args.synthetic_only,
            items_filter=args.items.split(",") if args.items else None,
            limit_pages=args.limit_pages,
        )
    )
    print(f"results written to {out_dir}")


if __name__ == "__main__":
    main()
