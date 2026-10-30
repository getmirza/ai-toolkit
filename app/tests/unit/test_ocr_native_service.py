"""OCR service: Word-made PDFs go native and deliver native mode's own Word file."""

from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pymupdf
import pytest

from tests.unit.test_ocr_failed_pages import _task


def _text_pdf() -> BytesIO:
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=400)
    page.insert_text((40, 80), "A page made by a word processor.", fontsize=11)
    return BytesIO(doc.tobytes())


def _scan_pdf() -> BytesIO:
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=400)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 80), False)
    page.insert_image(page.rect, pixmap=pix)
    return BytesIO(doc.tobytes())


@pytest.mark.unit
def test_only_a_pdf_with_text_on_every_page_goes_native() -> None:
    from apps.ocr import services as svc

    assert svc._use_native(_text_pdf(), "application/pdf")
    assert not svc._use_native(_scan_pdf(), "application/pdf")
    assert not svc._use_native(_text_pdf(), "image/png")
    with patch("apps.ocr.services.Settings.ocr_native", False):
        assert not svc._use_native(_text_pdf(), "application/pdf")


@pytest.mark.unit
def test_choosing_the_mode_leaves_the_file_where_it_was() -> None:
    from apps.ocr import services as svc

    content = _text_pdf()
    content.seek(5)
    svc._use_native(content, "application/pdf")
    assert content.tell() == 5


async def _run(tmp_path: Path, *, native: bool, upload: AsyncMock) -> SimpleNamespace:
    from apps.ocr import services as svc
    from apps.ocr.schemas import OcrEngineType

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    stats = SimpleNamespace(pages=[SimpleNamespace(page_number=1, failed=False)])
    result = SimpleNamespace(
        markdown="body",
        assets=[],
        output_dir=out_dir,
        stats=stats,
        docx_bytes=b"native-docx",
    )
    di = MagicMock()
    di.process = AsyncMock(return_value=result)
    di.mode = "native" if native else "element"
    di.model_label = "m"
    pipeline_cls = MagicMock(return_value=di)
    with (
        patch("apps.ocr.services._use_native", return_value=native),
        patch("apps.ocr.pipeline.renderer.count_pdf_bytes", return_value=1),
        patch("apps.ocr.services.finance.check_quota", AsyncMock(return_value=999)),
        patch("apps.ocr.document_intelligence.DocumentIntelligencePipeline", pipeline_cls),
        patch("apps.ocr.document_intelligence.summarize_stats", return_value={}),
        patch("apps.ocr.refine.Settings.ocr_refine", False),
        patch("apps.ocr.services._emit_markdown_artifact", AsyncMock(return_value="a")),
        patch("apps.ocr.services._docx_url_via_converter", AsyncMock(return_value="converted")),
        patch("utils.integrations.media.upload_file", upload),
        patch("apps.ocr.services.finance.estimate_ocr_cost", return_value=1.0),
        patch(
            "apps.ocr.services.finance.meter_cost",
            AsyncMock(return_value=SimpleNamespace(amount=1.0, uid="u")),
        ),
        patch("apps.ocr.services.texttools.normalize_text", side_effect=lambda s: s),
    ):
        output = await svc._process_with_document_intelligence(
            _task(), BytesIO(b"%PDF"), "application/pdf", OcrEngineType.document_intelligence
        )
    return SimpleNamespace(output=output, pipeline_cls=pipeline_cls)


@pytest.mark.unit
async def test_native_delivers_its_own_word_file(tmp_path: Path) -> None:
    upload = AsyncMock(return_value="https://media/native.docx")
    run = await _run(tmp_path, native=True, upload=upload)
    assert run.output.provider_meta["docx_url"] == "https://media/native.docx"
    assert upload.await_args.args[0].getvalue() == b"native-docx"
    assert run.pipeline_cls.call_args.kwargs["mode"] == "native"


@pytest.mark.unit
async def test_native_word_upload_failure_falls_back_to_converted(tmp_path: Path) -> None:
    upload = AsyncMock(side_effect=RuntimeError("media down"))
    run = await _run(tmp_path, native=True, upload=upload)
    assert run.output.provider_meta["docx_url"] == "converted"


@pytest.mark.unit
async def test_other_files_keep_the_converted_word_file(tmp_path: Path) -> None:
    upload = AsyncMock(return_value="https://media/native.docx")
    run = await _run(tmp_path, native=False, upload=upload)
    assert run.output.provider_meta["docx_url"] == "converted"
    upload.assert_not_awaited()
    assert run.pipeline_cls.call_args.kwargs == {}
