"""Back-office bench runs: read-only parsing of BACKOFFICE_BENCH_DIR."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from server.config import Settings
from tests.unit.backoffice_support import READ_SCOPE, as_caller, human

pytestmark = pytest.mark.unit

SCORES = "engine,quality,cost_usd\nsoniox,0.91,0.012\nshenava,0.88,0.001\n"


def _run(root: Path, area: str, run_id: str, run: dict | None = None) -> Path:
    run_dir = root / f"bench-{area}" / "results" / run_id
    run_dir.mkdir(parents=True)
    if run is not None:
        (run_dir / "run.json").write_text(json.dumps(run), encoding="utf-8")
    (run_dir / "scores.csv").write_text(SCORES, encoding="utf-8")
    (run_dir / "report.md").write_text("# گزارش\n", encoding="utf-8")
    return run_dir


@pytest.fixture
def bench_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "benchmarks"
    root.mkdir()
    monkeypatch.setattr(Settings, "backoffice_bench_dir", str(root))
    return root


async def test_unset_directory_lists_nothing(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Settings, "backoffice_bench_dir", None)
    with as_caller(human(READ_SCOPE)):
        response = await client.get("/backoffice/benchmarks")
    assert response.json() == {"configured": False, "items": []}


async def test_missing_directory_is_not_configured(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Settings, "backoffice_bench_dir", str(tmp_path / "nope"))
    with as_caller(human(READ_SCOPE)):
        response = await client.get("/backoffice/benchmarks")
    assert response.json() == {"configured": False, "items": []}


async def test_lists_runs_with_headline_rows(
    client: httpx.AsyncClient, bench_root: Path
) -> None:
    _run(bench_root, "summary", "run-1", {"date": "2026-11-12", "engines": ["a"]})
    _run(bench_root, "stt", "run-2", None)  # no run.json: not a run
    _run(bench_root, "ocr", "run-3", {})  # empty run.json: listed, date from mtime
    with as_caller(human(READ_SCOPE)):
        body = (await client.get("/backoffice/benchmarks")).json()
    assert body["configured"] is True
    runs = {(item["area"], item["run_id"]): item for item in body["items"]}
    assert set(runs) == {("summary", "run-1"), ("ocr", "run-3")}
    first = runs["summary", "run-1"]
    assert first["date"] == "2026-11-12"
    assert first["engines"] == ["a"]
    assert [row["engine"] for row in first["headline"]] == ["soniox", "shenava"]
    assert runs["ocr", "run-3"]["engines"] == ["shenava", "soniox"]


async def test_list_shows_only_known_run_status(
    client: httpx.AsyncClient, bench_root: Path
) -> None:
    _run(bench_root, "summary", "draft-1", {"status": "draft"})
    _run(bench_root, "summary", "final-1", {"status": "verified"})
    _run(bench_root, "summary", "odd-1", {"status": "<b>x</b>"})
    _run(bench_root, "stt", "plain-1", {})
    with as_caller(human(READ_SCOPE)):
        body = (await client.get("/backoffice/benchmarks")).json()
    status = {item["run_id"]: item["status"] for item in body["items"]}
    assert status == {
        "draft-1": "draft",
        "final-1": "verified",
        "odd-1": None,
        "plain-1": None,
    }


async def test_run_detail_returns_json_scores_and_report(
    client: httpx.AsyncClient, bench_root: Path
) -> None:
    _run(bench_root, "summary", "run-1", {"date": "2026-11-12"})
    with as_caller(human(READ_SCOPE)):
        body = (await client.get("/backoffice/benchmarks/summary/run-1")).json()
    assert body["run"] == {"date": "2026-11-12"}
    assert len(body["scores"]) == 2
    assert body["report_md"].startswith("# ")
    assert body["report_truncated"] is False


@pytest.mark.parametrize("run_id", ["missing", "run%2F..%2F.."])
async def test_unknown_or_escaping_run_is_404(
    client: httpx.AsyncClient, bench_root: Path, run_id: str
) -> None:
    _run(bench_root, "summary", "run-1", {})
    with as_caller(human(READ_SCOPE)):
        response = await client.get(f"/backoffice/benchmarks/summary/{run_id}")
    assert response.status_code == 404


async def test_unreadable_run_json_still_lists_run(
    client: httpx.AsyncClient, bench_root: Path
) -> None:
    run_dir = _run(bench_root, "summary", "run-1", {})
    (run_dir / "run.json").write_text("{not json", encoding="utf-8")
    with as_caller(human(READ_SCOPE)):
        body = (await client.get("/backoffice/benchmarks")).json()
    assert [item["run_id"] for item in body["items"]] == ["run-1"]


def test_read_run_refuses_names_that_escape_the_root(bench_root: Path) -> None:
    from apps.backoffice import benchmarks

    _run(bench_root, "summary", "run-1", {})
    assert benchmarks.read_run(str(bench_root), "..", "run-1") is None
    assert benchmarks.read_run(str(bench_root), "summary", "..") is None
    assert benchmarks.read_run(str(bench_root), "summary", "run-1") is not None


async def test_stray_files_and_missing_scores_are_skipped(
    client: httpx.AsyncClient, bench_root: Path
) -> None:
    (bench_root / "bench-notes.txt").write_text("not a dir", encoding="utf-8")
    run_dir = bench_root / "bench-stt" / "results" / "run-9"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text('{"engines": ["x"]}', encoding="utf-8")
    with as_caller(human(READ_SCOPE)):
        body = (await client.get("/backoffice/benchmarks")).json()
    item = body["items"][0]
    assert item["area"] == "stt"
    assert item["headline"] == []
    assert item["engines"] == ["x"]


async def test_scores_and_report_are_capped(
    client: httpx.AsyncClient, bench_root: Path
) -> None:
    run_dir = _run(bench_root, "summary", "run-1", {})
    rows = "engine,quality\n" + "".join(f"e{i},0.5\n" for i in range(600))
    (run_dir / "scores.csv").write_text(rows, encoding="utf-8")
    (run_dir / "report.md").write_text("x" * 250_000, encoding="utf-8")
    with as_caller(human(READ_SCOPE)):
        body = (await client.get("/backoffice/benchmarks/summary/run-1")).json()
    assert len(body["scores"]) == 500
    assert len(body["report_md"]) == 200_000
    assert body["report_truncated"] is True
