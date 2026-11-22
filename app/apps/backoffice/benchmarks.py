"""Read-only view of bench runs: ``<dir>/bench-<area>/results/<run_id>/``."""

from __future__ import annotations

import csv
import itertools
import json
import logging
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
HEADLINE_ROWS = 10
MAX_SCORE_ROWS = 500
MAX_REPORT_CHARS = 200_000
MAX_JSON_BYTES = 1_000_000
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
# "draft": no human has confirmed the result yet; "verified": a human has.
RUN_STATUSES = {"draft", "verified"}


def _root(configured: str | None) -> Path | None:
    if not configured:
        return None
    root = Path(configured)
    return root if root.is_dir() else None


def _read_json(path: Path) -> dict[str, Any]:
    try:
        if path.stat().st_size > MAX_JSON_BYTES:
            logger.warning("backoffice bench run.json too large path=%s", path.name)
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning("backoffice bench run.json unreadable path=%s", path.name)
        return {}
    return data if isinstance(data, dict) else {}


def _score_rows(path: Path, limit: int) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    # Stream and stop at the cap: a huge scores file is never read whole.
    with path.open(encoding="utf-8", newline="") as handle:
        return list(itertools.islice(csv.DictReader(handle), limit))


def _engines(run: dict[str, Any], scores: list[dict[str, str]]) -> list[str]:
    declared = run.get("engines")
    if isinstance(declared, list):
        return [str(item) for item in declared]
    return sorted({row["engine"] for row in scores if row.get("engine")})


def _run_dirs(root: Path) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    for area_dir in sorted(root.glob("bench-*")):
        if not area_dir.is_dir():
            continue
        area = area_dir.name.removeprefix("bench-")
        runs = sorted((area_dir / "results").glob("*"))
        found.extend(
            (area, run_dir)
            for run_dir in runs
            if run_dir.is_dir() and (run_dir / "run.json").is_file()
        )
    return found


def _read_report(path: Path) -> str | None:
    """Report text, read at most MAX_REPORT_CHARS + 1 characters."""
    if not path.is_file():
        return None
    with path.open(encoding="utf-8", errors="replace") as handle:
        return handle.read(MAX_REPORT_CHARS + 1)


def list_runs(configured: str | None) -> dict[str, Any]:
    """All runs under the bench directory, with headline rows."""
    root = _root(configured)
    if root is None:
        return {"configured": False, "items": []}
    items = []
    for area, run_dir in _run_dirs(root):
        run = _read_json(run_dir / "run.json")
        scores = _score_rows(run_dir / "scores.csv", HEADLINE_ROWS)
        date = (
            run.get("date")
            or datetime.fromtimestamp(run_dir.stat().st_mtime, UTC).isoformat()
        )
        items.append({
            "area": area,
            "run_id": run_dir.name,
            "date": date,
            "engines": _engines(run, scores),
            "status": run.get("status") if run.get("status") in RUN_STATUSES else None,
            "headline": scores,
        })
    return {"configured": True, "items": items}


def read_run(configured: str | None, area: str, run_id: str) -> dict[str, Any] | None:
    """run.json, score rows and report text of one run; None when absent."""
    root = _root(configured)
    if root is None or not (_SAFE_NAME.match(area) and _SAFE_NAME.match(run_id)):
        return None
    run_dir = (root / f"bench-{area}" / "results" / run_id).resolve()
    if not run_dir.is_relative_to(root.resolve()) or not run_dir.is_dir():
        return None
    run = _read_json(run_dir / "run.json")
    report = _read_report(run_dir / "report.md")
    return {
        "area": area,
        "run_id": run_id,
        "run": run,
        "scores": _score_rows(run_dir / "scores.csv", MAX_SCORE_ROWS),
        "report_md": report[:MAX_REPORT_CHARS] if report is not None else None,
        "report_truncated": report is not None and len(report) > MAX_REPORT_CHARS,
    }
