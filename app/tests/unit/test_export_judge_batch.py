"""Arena folder -> blind judging bundle (OCR kind)."""

import base64
import io
import json
from pathlib import Path

import pytest
from docx import Document
from PIL import Image

from apps.gistjudge import services
from apps.gistjudge.schemas import BatchBundle
from apps.ocr.benchmarks.recon import export_judge_batch as exp

SYSTEMS = [
    ("element", "production"),
    ("page", "production"),
    ("page", "agy/gemini-3.8-flash-high"),
]


def _jpeg(path: Path, size: tuple[int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (200, 30, 30)).save(path, format="JPEG")


def _docx(path: Path, tag: str) -> None:
    doc = Document()
    doc.add_heading(f"عنوان {tag}", level=1)
    doc.add_paragraph("متن نمونه | با خط عمودی")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "نام"
    table.cell(0, 1).text = "مقدار"
    table.cell(1, 0).text = "الف"
    table.cell(1, 1).text = f"{tag}\nدو خطی"
    doc.add_paragraph("نتیجه: باقی می‌ماند")
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)


@pytest.fixture
def arena(tmp_path: Path) -> Path:
    root = tmp_path / "arena"
    entries = []
    _jpeg(root / "sources/file-a/page-1.jpg", (2800, 1400))
    _jpeg(root / "sources/file-b/page-1.jpg", (800, 1000))
    for method, model in SYSTEMS:
        slug = f"{method}@{model.replace('/', '_')}"
        run = root / "runs/file-a" / slug
        _jpeg(run / "page-1.jpg", (2400, 3000))
        _docx(run / "word.docx", f"{method}-{len(model)}")
        entries.append({
            "file": "file-a",
            "method": method,
            "model": model,
            "error": None,
            "pages": [f"runs/file-a/{slug}/page-1.jpg"],
            "docx": f"runs/file-a/{slug}/word.docx",
            "judge_score": 7.5,
        })
    # failed run: skipped. Only one good system on file-b: no pair there.
    entries.append({
        "file": "file-a",
        "method": "native",
        "model": "production",
        "error": "boom",
        "pages": [],
        "docx": None,
        "judge_score": 0,
    })
    run = root / "runs/file-b/page@production"
    _jpeg(run / "page-1.jpg", (800, 1000))
    entries.append({
        "file": "file-b",
        "method": "page",
        "model": "production",
        "error": None,
        "pages": ["runs/file-b/page@production/page-1.jpg"],
        "docx": None,
        "judge_score": 5,
    })
    manifest = {
        "judge": "x",
        "files": [
            {"name": "file-a", "kind": "جدول", "pages": ["sources/file-a/page-1.jpg"]},
            {"name": "file-b", "kind": "اسکن", "pages": ["sources/file-b/page-1.jpg"]},
        ],
        "entries": entries,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False))
    return root


def _width(data_url: str) -> int:
    raw = base64.b64decode(data_url.split(",", 1)[1])
    return Image.open(io.BytesIO(raw)).width


@pytest.mark.unit
class TestExport:
    def test_bundle_is_valid_and_blind(self, arena: Path):
        bundle = exp.build_bundle(arena, batch="arena-test", seed=1)
        parsed = BatchBundle(**bundle)  # same model the API uses
        services.validate_bundle(parsed)
        assert parsed.kind == "ocr"
        # C(3,2) on file-a; file-b has one good system, so it makes no pair and is left out
        assert [src.id for src in parsed.sources] == ["file-a"]
        assert len(parsed.pairs) == 3
        assert {p.sid for p in parsed.pairs} == {"file-a"}
        # the key names the systems; nothing the browser sees does
        assert set(bundle["systems"].values()) == {f"{m}@{mod}" for m, mod in SYSTEMS}
        browser_side = json.dumps({
            "sources": bundle["sources"],
            "pairs": [(p["pair"], p["sid"]) for p in bundle["pairs"]],
            "candidates": bundle["candidates"],
        })
        for method, model in SYSTEMS:
            assert model not in browser_side and f"{method}@" not in browser_side
        assert "7.5" not in json.dumps(
            bundle
        )  # automatic score must not anchor the judge

    def test_images_are_small_jpeg_data_urls(self, arena: Path):
        bundle = exp.build_bundle(arena, batch="arena-test", seed=1)
        src = next(s for s in bundle["sources"] if s["id"] == "file-a")
        assert src["family"] == "جدول" and src["text"] == ""
        assert len(src["images"]) == 1
        assert src["images"][0].startswith("data:image/jpeg;base64,")
        assert _width(src["images"][0]) == 1400  # 2800 -> 1400
        cand = next(iter(bundle["candidates"].values()))["file-a"]
        assert _width(cand["images"][0]) == 1400  # 2400 -> 1400
        assert _width(exp.page_data_url(arena / "sources/file-b/page-1.jpg")) == 800

    def test_candidate_text_is_markdown_with_table(self, arena: Path):
        bundle = exp.build_bundle(arena, batch="arena-test", seed=1)
        text = next(iter(bundle["candidates"].values()))["file-a"]["text"]
        assert text.startswith("# عنوان")
        assert "متن نمونه \\| با خط عمودی" in text
        assert "| نام | مقدار |" in text and "| --- | --- |" in text
        assert "دو خطی" in text and "<br>" in text
        assert "نتیجه: باقی می‌ماند" in text  # labels are kept: no cleaning here

    def test_ab_order_is_random_but_seeded(self, arena: Path):
        a = exp.build_bundle(arena, batch="b", seed=1)
        assert a == exp.build_bundle(arena, batch="b", seed=1)
        firsts = {
            tuple(
                (p["A"], p["B"])
                for p in exp.build_bundle(arena, batch="b", seed=s)["pairs"]
            )
            for s in range(8)
        }
        assert len(firsts) > 1
        for p in a["pairs"]:
            assert p["A"] != p["B"]

    def test_max_pairs_per_file_samples(self, arena: Path):
        bundle = exp.build_bundle(arena, batch="b", seed=1, max_pairs_per_file=2)
        assert len(bundle["pairs"]) == 2

    def test_main_writes_json(self, arena: Path, tmp_path: Path):
        out = tmp_path / "bundle.json"
        exp.main([str(arena), "--out", str(out), "--batch", "arena-x"])
        data = json.loads(out.read_text())
        assert data["batch"] == "arena-x" and data["kind"] == "ocr"

    def test_missing_manifest_is_a_clear_error(self, tmp_path: Path, capsys):
        with pytest.raises(SystemExit) as stop:
            exp.main([str(tmp_path), "--out", str(tmp_path / "o.json")])
        assert stop.value.code == 2
        assert "no manifest.json" in capsys.readouterr().err
