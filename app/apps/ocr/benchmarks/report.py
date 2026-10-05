"""
Aggregate benchmark results across run tags into a Markdown report body.

Usage:

    python -m apps.ocr.benchmarks.report --tags main-run,paddle-run
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCH_DIR / "results"

COLUMNS = [
    ("engine", "engine"),
    ("model", "model"),
    ("pages", "pages"),
    ("failed_pages", "fails"),
    ("cer_raw", "CER raw"),
    ("cer_norm", "CER norm"),
    ("cer_content", "CER content"),
    ("wer_content", "WER content"),
    ("wer_norm", "WER norm"),
    ("cer_fa_norm", "CER fa"),
    ("cer_latin_norm", "CER latin"),
    ("cer_digit_norm", "CER digit"),
    ("heading_score", "headings"),
    ("heading_text_f1", "head-txt F1"),
    ("table_score", "tables"),
    ("list_score", "lists"),
    ("time_s_per_page", "s/page"),
    ("calls_per_page", "calls/pg"),
    ("cost_usd_per_page_response", "USD/page (resp)"),
    ("cost_usd_per_page_estimated", "USD/page (est)"),
]


def _fmt(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        if abs(value) < 0.001 and value > 0:
            return f"{value:.2e}"
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


def load_rows(tags: list[str]) -> list[dict]:
    """Load per-option summary rows from each tag's summary.csv."""
    rows: list[dict] = []
    for tag in tags:
        summary_path = RESULTS_DIR / tag / "summary.csv"
        if not summary_path.exists():
            msg = f"missing summary for tag {tag}: {summary_path}"
            raise FileNotFoundError(msg)
        with summary_path.open() as fh:
            for row in csv.DictReader(fh):
                row["tag"] = tag
                rows.append(row)
    return rows


def load_runs(tags: list[str]) -> list[dict]:
    """Load all per-page records from each tag's run.jsonl."""
    records: list[dict] = []
    for tag in tags:
        jsonl_path = RESULTS_DIR / tag / "run.jsonl"
        if not jsonl_path.exists():
            continue
        for line in jsonl_path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                record["tag"] = tag
                records.append(record)
    return records


def _num(row: dict, key: str) -> float | None:
    value = row.get(key)
    if value in (None, ""):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def kind_breakdown(records: list[dict]) -> dict:
    """Per (tag, option, page-kind) mean CER for the report appendix."""
    """Per (option, page kind) mean CER norm for the report appendix."""
    groups: dict[tuple[str, str, str], list[float]] = {}
    for record in records:
        value = record.get("cer_norm")
        if value is None:
            continue
        option = f"{record['engine']}@{record.get('model') or '-'}"
        key = (record["tag"], option, record["kind"])
        groups.setdefault(key, []).append(float(value))
    result: dict[str, dict[str, float]] = {}
    for (tag, option, kind), values in sorted(groups.items()):
        result.setdefault(f"{tag} :: {option}", {})[kind] = sum(values) / len(values)
    return result


def render_markdown(tags: list[str]) -> str:
    """Render the aggregate results tables as Markdown."""
    rows = load_rows(tags)
    records = load_runs(tags)
    lines: list[str] = []
    header = "| " + " | ".join(label for _, label in COLUMNS) + " |"
    lines.append(header)
    lines.append("|" + "---|" * len(COLUMNS))
    for row in rows:
        cells = []
        for key, _label in COLUMNS:
            if key in ("engine", "model", "pages", "failed_pages"):
                cells.append(str(row.get(key, "")))
            else:
                cells.append(_fmt(_num(row, key)))
        lines.append("| " + " | ".join(cells) + " |")

    lines.append("")
    lines.append("### Per-page-kind mean CER (normalized)")
    lines.append("")
    breakdown = kind_breakdown(records)
    kinds = sorted({k for values in breakdown.values() for k in values})
    lines.append(
        "| option | " + " | ".join(kinds) + " |"
    )
    lines.append("|" + "---|" * (len(kinds) + 1))
    for option, values in breakdown.items():
        cells = [option] + [_fmt(values.get(k)) for k in kinds]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    """CLI entry point printing the aggregate Markdown tables."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--tags", required=True)
    args = parser.parse_args()
    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    print(render_markdown(tags))


if __name__ == "__main__":
    main()
