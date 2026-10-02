"""
Unit tests for env-gated script-aware fast OCR routing (MIR-60).

Routing design (CTO-approved in MIR-64, replaces the pre-OCR VLM probe):

- Enabled only when ``OCR_FAST_LANG_ENGINE`` is set (e.g.
  ``llm:qwen/qwen3-vl-235b-a22b-instruct``). Unset → legacy behavior.
- Applies only when the request left ``ocr_engine`` unspecified (bot traffic).
- Applies only to single-page inputs (single image or single-page PDF);
  multi-page PDFs keep the standard default engine (document_intelligence).
- Fast-first: the single page runs on the fast engine, and the Persian/
  Arabic share of the OCR output text is recorded in ``provider_meta`` as a
  free detection signal. On processing failure the task falls back to the
  standard default engine path.
"""

from contextlib import ExitStack
from io import BytesIO
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.ocr import services as services_mod

QWEN3_VL = "qwen/qwen3-vl-235b-a22b-instruct"

PERSIAN_TEXT = (
    "گزارش ویزیت اولیه بیمار خانمی چهل و دو ساله با شکایت خستگی مزمن و سردرد مقطعی"
)


def _make_task(file_content: BytesIO) -> MagicMock:
    task = MagicMock()
    task.uid = "task_123"
    task.user_id = "user_123"
    task.workspace_id = None
    task.ocr_engine = None
    task.file_content = AsyncMock(return_value=file_content)
    task.save_report = AsyncMock()
    return task


def _common_ocr_patches(file_type: str = "image/jpeg", pages: int = 1) -> list:
    """Build the standard patch bundle for a single-page OCR flow."""
    return [
        patch("apps.ocr.services.mime.check_file_type", return_value=file_type),
        patch("apps.ocr.services.is_compressed_file", return_value=False),
        patch("apps.ocr.services.is_ocr_required", return_value=True),
        patch(
            "apps.ocr.services.prepare_pages",
            return_value=[BytesIO(b"page") for _ in range(pages)],
        ),
        patch(
            "apps.ocr.services.finance.check_quota",
            new_callable=AsyncMock,
            return_value=100,
        ),
        patch("apps.ocr.services.finance.estimate_ocr_cost", return_value=1.0),
        patch(
            "apps.ocr.services.finance.meter_cost",
            new_callable=AsyncMock,
            return_value=MagicMock(amount=1.0, uid="usage_123"),
        ),
        patch(
            "apps.ocr.services.texttools.normalize_text",
            side_effect=lambda text: text,
        ),
        patch("apps.ocr.services.checkpoint_store.clear", AsyncMock()),
    ]


def _enter_all(stack: ExitStack, context_managers: list) -> None:
    for manager in context_managers:
        stack.enter_context(manager)


def _enter_settings(
    stack: ExitStack,
    *,
    ocr_engine: str,
    fast_lang: str | None,
    vlm_model: str = QWEN3_VL,
) -> MagicMock:
    settings = stack.enter_context(patch("apps.ocr.services.Settings"))
    settings.ocr_engine = ocr_engine
    settings.ocr_fast_lang_engine = fast_lang
    settings.ocr_vlm_model = vlm_model
    return settings


@pytest.mark.unit
class TestArabicScriptRatio:
    """Tests for the Unicode-range Persian/Arabic script classifier."""

    def test_persian_text_is_full_ratio(self) -> None:
        from apps.ocr.services import arabic_script_ratio

        assert arabic_script_ratio(PERSIAN_TEXT) == pytest.approx(1.0)

    def test_english_text_has_zero_ratio(self) -> None:
        from apps.ocr.services import arabic_script_ratio

        assert arabic_script_ratio("Quarterly Operations Report") == pytest.approx(0.0)

    def test_empty_text_has_zero_ratio(self) -> None:
        from apps.ocr.services import arabic_script_ratio

        assert arabic_script_ratio("") == pytest.approx(0.0)

    def test_mixed_text_ratio_between_zero_and_one(self) -> None:
        from apps.ocr.services import arabic_script_ratio

        ratio = arabic_script_ratio("سلام Hello")
        assert 0.0 < ratio < 1.0

    def test_digits_and_whitespace_are_ignored_not_counted(self) -> None:
        from apps.ocr.services import arabic_script_ratio

        # Persian letters plus digits/punctuation: ratio must stay 1.0
        assert arabic_script_ratio("سلام ۱۲۳ ۴۵۶، 789!") == pytest.approx(1.0)

    def test_zwnj_counts_toward_arabic_script_side(self) -> None:
        from apps.ocr.services import arabic_script_ratio

        assert arabic_script_ratio("سلام\u200cحالا") == pytest.approx(1.0)


@pytest.mark.unit
class TestParseFastLangEngine:
    """Tests for OCR_FAST_LANG_ENGINE spec parsing."""

    def test_parses_engine_and_model(self) -> None:
        from apps.ocr.services import _parse_fast_lang_engine

        spec = _parse_fast_lang_engine(f"llm:{QWEN3_VL}")
        assert spec == ("llm", QWEN3_VL)

    def test_parses_bare_model_as_llm(self) -> None:
        from apps.ocr.services import _parse_fast_lang_engine

        spec = _parse_fast_lang_engine(QWEN3_VL)
        assert spec == ("llm", QWEN3_VL)

    def test_missing_model_falls_back_to_ocr_vlm_model(self) -> None:
        from apps.ocr.services import _parse_fast_lang_engine

        with (
            patch.object(services_mod.Settings, "ocr_vlm_model", QWEN3_VL),
            patch.object(services_mod.Settings, "ocr_engine", "llm"),
        ):
            spec = _parse_fast_lang_engine("llm")
        assert spec == ("llm", QWEN3_VL)

    def test_rejects_non_llm_engine(self) -> None:
        from apps.ocr.services import _parse_fast_lang_engine

        assert _parse_fast_lang_engine("document_intelligence:pdf-model") is None

    def test_rejects_unknown_engine_name(self) -> None:
        from apps.ocr.services import _parse_fast_lang_engine

        assert _parse_fast_lang_engine("sausage:pdf-model") is None

    def test_rejects_non_string_and_empty(self) -> None:
        from apps.ocr.services import _parse_fast_lang_engine

        assert _parse_fast_lang_engine(None) is None
        assert _parse_fast_lang_engine("") is None
        assert _parse_fast_lang_engine("   ") is None


@pytest.mark.unit
class TestFastLangRouting:
    """Routing behavior tests: single-page fast-first, everything else legacy."""

    async def test_engine_unspecified_single_image_runs_fast_engine(self) -> None:
        from apps.ocr.services import process_ocr

        task = _make_task(BytesIO(b"fake_image_data"))

        with ExitStack() as stack:
            _enter_all(stack, _common_ocr_patches(file_type="image/jpeg"))
            _enter_settings(
                stack, ocr_engine="document_intelligence", fast_lang=f"llm:{QWEN3_VL}"
            )
            stack.enter_context(
                patch("apps.ocr.pipeline.renderer.count_pdf_bytes", return_value=1)
            )
            mock_batch = stack.enter_context(
                patch(
                    "apps.ocr.services.process_pages_batch",
                    new_callable=AsyncMock,
                    return_value=[PERSIAN_TEXT],
                )
            )
            result = await process_ocr(task)

        assert result.task_status == TaskStatusEnum.completed
        # fast engine executed the page with the configured model
        assert mock_batch.await_args.kwargs["model"] == QWEN3_VL
        meta = result.provider_meta
        assert meta["engine"] == "llm"
        routing = meta["script_routing"]
        assert routing["arabic_script_ratio"] == pytest.approx(1.0)
        assert routing["dominant"] is True
        # llm engine yields no docx artifact downstream
        assert "docx_url" not in meta
        assert "artifact_id" not in meta

    async def test_engine_unspecified_single_page_pdf_runs_fast_engine(
        self,
    ) -> None:
        from apps.ocr.services import process_ocr

        task = _make_task(BytesIO(b"fake_pdf"))

        with ExitStack() as stack:
            _enter_all(stack, _common_ocr_patches(file_type="application/pdf"))
            _enter_settings(
                stack, ocr_engine="document_intelligence", fast_lang=f"llm:{QWEN3_VL}"
            )
            mock_count = stack.enter_context(
                patch("apps.ocr.pipeline.renderer.count_pdf_bytes", return_value=1)
            )
            stack.enter_context(
                patch(
                    "apps.ocr.services.process_pages_batch",
                    new_callable=AsyncMock,
                    return_value=[PERSIAN_TEXT],
                )
            )
            result = await process_ocr(task)

        assert result.task_status == TaskStatusEnum.completed
        mock_count.assert_called_once()
        assert result.provider_meta["engine"] == "llm"

    async def test_engine_unspecified_multi_page_pdf_keeps_document_intelligence(
        self,
    ) -> None:
        from apps.ocr.services import process_ocr

        task = _make_task(BytesIO(b"fake_pdf"))
        di_sentinel = MagicMock()

        with ExitStack() as stack:
            stack.enter_context(
                patch(
                    "apps.ocr.services.mime.check_file_type",
                    return_value="application/pdf",
                )
            )
            stack.enter_context(
                patch("apps.ocr.services.is_compressed_file", return_value=False)
            )
            stack.enter_context(
                patch("apps.ocr.services.is_ocr_required", return_value=True)
            )
            stack.enter_context(
                patch("apps.ocr.pipeline.renderer.count_pdf_bytes", return_value=4)
            )
            _enter_settings(
                stack, ocr_engine="document_intelligence", fast_lang=f"llm:{QWEN3_VL}"
            )
            mock_batch = stack.enter_context(
                patch("apps.ocr.services.process_pages_batch", new_callable=AsyncMock)
            )
            mock_di = stack.enter_context(
                patch(
                    "apps.ocr.services._process_with_document_intelligence",
                    new_callable=AsyncMock,
                    return_value=di_sentinel,
                )
            )
            result = await process_ocr(task)

        assert result is di_sentinel
        mock_di.assert_awaited_once()
        # fast path was never used for a multi-page PDF
        mock_batch.assert_not_called()

    async def test_explicit_request_engine_always_wins(self) -> None:
        from apps.ocr.services import process_ocr

        task = _make_task(BytesIO(b"fake_image_data"))
        task.ocr_engine = "document_intelligence"
        di_sentinel = MagicMock()

        with ExitStack() as stack:
            stack.enter_context(
                patch(
                    "apps.ocr.services.mime.check_file_type", return_value="image/jpeg"
                )
            )
            stack.enter_context(
                patch("apps.ocr.services.is_compressed_file", return_value=False)
            )
            stack.enter_context(
                patch("apps.ocr.services.is_ocr_required", return_value=True)
            )
            _enter_settings(stack, ocr_engine="llm", fast_lang=f"llm:{QWEN3_VL}")
            mock_batch = stack.enter_context(
                patch("apps.ocr.services.process_pages_batch", new_callable=AsyncMock)
            )
            mock_di = stack.enter_context(
                patch(
                    "apps.ocr.services._process_with_document_intelligence",
                    new_callable=AsyncMock,
                    return_value=di_sentinel,
                )
            )
            result = await process_ocr(task)

        assert result is di_sentinel
        mock_di.assert_awaited_once()
        mock_batch.assert_not_called()

    async def test_env_unset_disables_routing_entirely(self) -> None:
        from apps.ocr.services import process_ocr

        task = _make_task(BytesIO(b"fake_image_data"))

        with ExitStack() as stack:
            _enter_all(stack, _common_ocr_patches())
            _enter_settings(stack, ocr_engine="llm", fast_lang=None)
            mock_batch = stack.enter_context(
                patch(
                    "apps.ocr.services.process_pages_batch",
                    new_callable=AsyncMock,
                    return_value=["plain legacy text"],
                )
            )
            result = await process_ocr(task)

        assert result.task_status == TaskStatusEnum.completed
        # legacy llm path: no per-page model override, no routing metadata
        assert "model" not in mock_batch.await_args.kwargs
        meta = result.provider_meta
        assert meta["engine"] == "llm"
        assert "script_routing" not in meta

    async def test_unparseable_spec_disables_routing(self) -> None:
        from apps.ocr.services import process_ocr

        task = _make_task(BytesIO(b"fake_image_data"))

        with ExitStack() as stack:
            _enter_all(stack, _common_ocr_patches())
            _enter_settings(
                stack, ocr_engine="llm", fast_lang="not-a-real-engine@model"
            )
            mock_batch = stack.enter_context(
                patch(
                    "apps.ocr.services.process_pages_batch",
                    new_callable=AsyncMock,
                    return_value=["legacy text"],
                )
            )
            result = await process_ocr(task)

        assert result.task_status == TaskStatusEnum.completed
        mock_batch.assert_awaited_once()
        assert "script_routing" not in result.provider_meta

    async def test_fast_engine_failure_falls_back_to_default_engine(self) -> None:
        from apps.ocr.services import process_ocr

        task = _make_task(BytesIO(b"fake_image_data"))
        di_sentinel = MagicMock()
        batch = AsyncMock(side_effect=RuntimeError("upstream down"))

        with ExitStack() as stack:
            _enter_all(stack, _common_ocr_patches())
            _enter_settings(
                stack, ocr_engine="document_intelligence", fast_lang=f"llm:{QWEN3_VL}"
            )
            stack.enter_context(
                patch("apps.ocr.pipeline.renderer.count_pdf_bytes", return_value=1)
            )
            stack.enter_context(patch("apps.ocr.services.process_pages_batch", batch))
            mock_di = stack.enter_context(
                patch(
                    "apps.ocr.services._process_with_document_intelligence",
                    new_callable=AsyncMock,
                    return_value=di_sentinel,
                )
            )
            result = await process_ocr(task)

        # fast attempt failed once, then the task fell back to the default engine
        assert result is di_sentinel
        assert batch.await_count == 1
        mock_di.assert_awaited_once()

    async def test_routing_diagnostics_on_empty_fast_text(self) -> None:
        """A blank page via fast engine is accepted with ratio 0 recorded."""
        from apps.ocr.services import process_ocr

        task = _make_task(BytesIO(b"fake_image_data"))

        with ExitStack() as stack:
            _enter_all(stack, _common_ocr_patches())
            _enter_settings(
                stack, ocr_engine="document_intelligence", fast_lang=f"llm:{QWEN3_VL}"
            )
            stack.enter_context(
                patch(
                    "apps.ocr.services.process_pages_batch",
                    new_callable=AsyncMock,
                    return_value=[""],
                )
            )
            result = await process_ocr(task)

        assert result.task_status == TaskStatusEnum.completed
        routing = result.provider_meta["script_routing"]
        assert routing["arabic_script_ratio"] == pytest.approx(0.0)
        assert routing["dominant"] is False


@pytest.mark.unit
class TestFastLangRoutingDefaults:
    """Routing must be off unless OCR_FAST_LANG_ENGINE carries a usable value."""

    async def test_truthy_mock_spec_keeps_legacy_path(self) -> None:
        """A non-string spec value must disable routing, not crash or route."""
        from apps.ocr.services import process_ocr

        task = _make_task(BytesIO(b"fake_image_data"))

        with ExitStack() as stack:
            _enter_all(stack, _common_ocr_patches())
            settings = stack.enter_context(patch("apps.ocr.services.Settings"))
            settings.ocr_engine = "llm"
            settings.ocr_fast_lang_engine = MagicMock()  # truthy but not str
            mock_batch = stack.enter_context(
                patch(
                    "apps.ocr.services.process_pages_batch",
                    new_callable=AsyncMock,
                    return_value=["legacy text"],
                )
            )
            result = await process_ocr(task)

        assert result.task_status == TaskStatusEnum.completed
        mock_batch.assert_awaited_once()
        assert "model" not in mock_batch.await_args.kwargs
        assert "script_routing" not in result.provider_meta
