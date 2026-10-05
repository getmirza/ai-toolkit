"""
Build a Persian-only summary cut from an existing benchmark run tag.

The owner flagged Persian OCR quality as the top criterion. This cut re-scores
the five synthetic ``fa-*`` page kinds in an existing ``run.jsonl`` without any
provider re-runs, writing ``summary-fa.csv`` (per-option Persian means) and
``per-kind-fa.csv`` (option x fa page kind cer_content).

Usage:

    python -m apps.ocr.benchmarks.fa_summary main-run
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent

FA_ITEM_IDS = {
    "fa-digital-medical",
    "fa-scan-clinic",
    "fa-table-invoice",
    "fa-multicol-news",
    "fa-complex-mixed",
}

SUMMARY_FIELDS = [
    "engine",
    "model",
    "pages",
    "cer_raw",
    "cer_norm",
    "wer_raw",
    "wer_norm",
    "cer_content",
    "wer_content",
    "cer_fa_norm",
    "heading_score",
    "heading_text_f1",
    "table_score",
    "list_score",
    "time_s_per_page",
    "calls_per_page",
    "cost_usd_per_page_response",
    "cost_usd_per_page_estimated",
]


def _mean(field: str, records: list[dict]) -> float | None:
    values = [r[field] for r in records if r.get(field) is not None]
    return sum(values) / len(values) if values else None


def _build(tag: str) -> tuple[list[dict], dict[str, list[dict]]]:
    run_dir = BENCH_DIR / "results" / tag
    records = [
        json.loads(line)
        for line in (run_dir / "run.jsonl").read_text().splitlines()
        if line.strip()
    ]
    fa_records = [r for r in records if r["item_id"] in FA_ITEM_IDS]
    option_keys = sorted({(r["engine"], r.get("model") or "-") for r in fa_records})

    rows: list[dict] = []
    for engine, model in option_keys:
        option_records = [
            r
            for r in fa_records
            if r["engine"] == engine and (r.get("model") or "-") == model
        ]
        fa_script = [
            r["cer_by_script_norm"]["fa"]
            for r in option_records
            if r.get("cer_by_script_norm") is not None
            and r["cer_by_script_norm"].get("fa") is not None
        ]
        rows.append({
            "engine": engine,
            "model": model,
            "pages": len(option_records),
            "cer_raw": _mean("cer_raw", option_records),
            "cer_norm": _mean("cer_norm", option_records),
            "wer_raw": _mean("wer_raw", option_records),
            "wer_norm": _mean("wer_norm", option_records),
            "cer_content": _mean("cer_content", option_records),
            "wer_content": _mean("wer_content", option_records),
            "cer_fa_norm": sum(fa_script) / len(fa_script) if fa_script else None,
            "heading_score": _mean("heading_score", option_records),
            "heading_text_f1": _mean("heading_text_f1", option_records),
            "table_score": _mean("table_score", option_records),
            "list_score": _mean("list_score", option_records),
            "time_s_per_page": _mean("time_s", option_records),
            "calls_per_page": _mean("calls", option_records),
            "cost_usd_per_page_response": _mean("cost_usd_response", option_records),
            "cost_usd_per_page_estimated": _mean("cost_usd_estimated", option_records),
        })

    per_kind: dict[str, list[dict]] = {}
    for kind in sorted(FA_ITEM_IDS):
        line: list[dict] = []
        for row in rows:
            records_for_kind = [
                r
                for r in fa_records
                if r["item_id"] == kind
                and r["engine"] == row["engine"]
                and (r.get("model") or "-") == row["model"]
            ]
            line.append({
                "engine": row["engine"],
                "model": row["model"],
                "cer_content": _mean("cer_content", records_for_kind),
            })
        per_kind[kind] = line
    return rows, per_kind


def write_cut(tag: str) -> None:
    """Recompute the Persian-only cut for ``tag`` and write the CSV files."""
    run_dir = BENCH_DIR / "results" / tag
    rows, per_kind = _build(tag)

    with (run_dir / "summary-fa.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    kind_names = sorted(per_kind)
    with (run_dir / "per-kind-fa.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["engine", "model", *kind_names])
        for row in rows:
            cells = [row["engine"], row["model"]]
            for kind in kind_names:
                match = next(
                    r
                    for r in per_kind[kind]
                    if r["engine"] == row["engine"] and r["model"] == row["model"]
                )
                value = match["cer_content"]
                cells.append("" if value is None else f"{value:.4f}")
            writer.writerow(cells)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser()
    parser.add_argument("tag", help="results tag, e.g. main-run")
    args = parser.parse_args()
    write_cut(args.tag)


if __name__ == "__main__":
    main()
