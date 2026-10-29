from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


def _provider_meta(*, tokens: int = 10) -> dict:
    return {
        "model": "openai/gpt-5.6-terra",
        "usage": {"total_tokens": tokens},
        "raw_cost": None,
    }


@pytest.mark.unit
@pytest.mark.parametrize(
    ("task_value", "setting", "expected"),
    [
        (None, False, False),
        (None, True, True),
        ("on", False, True),
        ("off", True, False),
    ],
)
def test_resolve_ocr_refine_honors_request_override(
    task_value: str | None, setting: bool, expected: bool
) -> None:
    from apps.ocr.refine import Settings, resolve_ocr_refine

    task = SimpleNamespace(ocr_refine=task_value)

    with patch.object(Settings, "ocr_refine", setting):
        assert resolve_ocr_refine(task) is expected


@pytest.mark.unit
async def test_briefing_input_is_truncated() -> None:
    from apps.ocr.refine import Settings, refine_ocr_markdown

    markdown = "x" * 200
    openrouter = AsyncMock(
        side_effect=[
            ("A short topic.\nterm -> canonical", _provider_meta()),
            ("rewritten", _provider_meta()),
        ]
    )

    with (
        patch.object(Settings, "ocr_refine_briefing_max_chars", 50),
        patch.object(Settings, "ocr_refine_chunk_max_chars", 500),
        patch("apps.ocr.refine.call_openrouter", openrouter),
        patch("apps.ocr.refine.finance.check_quota", AsyncMock(return_value=100)),
        patch("apps.ocr.refine.finance.meter_cost", AsyncMock(return_value=None)),
    ):
        await refine_ocr_markdown(
            markdown,
            user_id="u1",
            workspace_id=None,
            task_uid="t1",
        )

    briefing_user = openrouter.await_args_list[0].args[1]
    assert briefing_user == markdown[:50]
    assert len(briefing_user) <= 50


@pytest.mark.unit
async def test_instruction_is_sent_only_to_rewrite_prompt() -> None:
    from apps.ocr.refine import refine_ocr_markdown

    instruction = "Amin is Amir everywhere"
    openrouter = AsyncMock(
        side_effect=[
            ("A short topic.\nAmin -> Amir", _provider_meta()),
            ("rewritten", _provider_meta()),
        ]
    )

    with (
        patch("apps.ocr.refine.call_openrouter", openrouter),
        patch("apps.ocr.refine.finance.check_quota", AsyncMock(return_value=100)),
        patch("apps.ocr.refine.finance.meter_cost", AsyncMock(return_value=None)),
    ):
        _text, meta = await refine_ocr_markdown(
            "Amin appears here.",
            instruction=instruction,
            user_id="u1",
            workspace_id=None,
            task_uid="t1",
        )

    briefing_call, rewrite_call = openrouter.await_args_list
    assert instruction not in briefing_call.args[0] + briefing_call.args[1]
    assert instruction in rewrite_call.args[0] + rewrite_call.args[1]
    assert meta["instruction_applied"] is True


@pytest.mark.unit
async def test_insufficient_quota_skips_chunk_rewrites() -> None:
    from apps.ocr.refine import refine_ocr_markdown

    markdown = "raw markdown"
    openrouter = AsyncMock(
        return_value=("A short topic.\nterm -> canonical", _provider_meta())
    )
    meter = AsyncMock()

    with (
        patch("apps.ocr.refine.call_openrouter", openrouter),
        patch("apps.ocr.refine.finance.check_quota", AsyncMock(return_value=0)),
        patch("apps.ocr.refine.finance.meter_cost", meter),
    ):
        text, meta = await refine_ocr_markdown(
            markdown,
            user_id="u1",
            workspace_id=None,
            task_uid="t1",
        )

    assert text == markdown
    assert meta["skipped"] == "insufficient_quota"
    assert openrouter.await_count == 1
    meter.assert_not_awaited()


@pytest.mark.unit
async def test_openrouter_error_returns_original_markdown() -> None:
    from apps.ocr.refine import refine_ocr_markdown

    markdown = "raw markdown"

    with patch(
        "apps.ocr.refine.call_openrouter",
        AsyncMock(side_effect=RuntimeError("provider failed")),
    ):
        text, meta = await refine_ocr_markdown(
            markdown,
            user_id="u1",
            workspace_id=None,
            task_uid="t1",
        )

    assert text == markdown
    assert meta["error"] == "RuntimeError"


@pytest.mark.unit
async def test_success_stitches_chunks_and_meters_separately() -> None:
    from apps.ocr.refine import Settings, refine_model_chain, refine_ocr_markdown

    task = SimpleNamespace(usage_amount=1.0)
    openrouter = AsyncMock(
        side_effect=[
            ("A short topic.\nterm -> canonical", _provider_meta()),
            ("first-refined", _provider_meta(tokens=4)),
            ("second-refined", _provider_meta(tokens=6)),
        ]
    )
    metered = SimpleNamespace(amount=2.5, uid="refine-usage")
    meter = AsyncMock(return_value=metered)

    with (
        patch.object(Settings, "ocr_refine_chunk_max_chars", 6),
        patch("apps.ocr.refine.call_openrouter", openrouter),
        patch("apps.ocr.refine.finance.check_quota", AsyncMock(return_value=100)),
        patch("apps.ocr.refine.finance.meter_cost", meter),
    ):
        text, meta = await refine_ocr_markdown(
            "aaaaa\n\nbbbbb",
            user_id="u1",
            workspace_id="w1",
            task_uid="t1",
        )

    assert text == "first-refined\n\nsecond-refined"
    assert meta["enabled"] is True
    assert meta["model"] == refine_model_chain().models[0]
    assert meta["chunk_count"] == 2
    assert meta["briefing"] == "A short topic."
    assert isinstance(meta["duration_ms"], int)
    assert meta["instruction_applied"] is False
    assert meta["usage_amount"] == pytest.approx(2.5)
    assert task.usage_amount == pytest.approx(1.0)
    assert meter.await_args.kwargs["meta_data"]["service"] == "ocr_refine"
    assert meter.await_args.kwargs["meta_data"]["task_uid"] == "t1"


def _di_task(*, refine: str | None) -> SimpleNamespace:
    fields = {
        "uid": "t1",
        "user_id": "u1",
        "tenant_id": "tenant1",
        "workspace_id": None,
        "meta_data": {"user_prompt": "POISON_USER_PROMPT"},
        "ocr_instruction": "Amin is Amir everywhere",
        "save_report": AsyncMock(),
        "result": None,
        "task_status": None,
        "usage_amount": None,
        "usage_id": None,
        "provider_meta": None,
    }
    if refine is not None:
        fields["ocr_refine"] = refine
    return SimpleNamespace(**fields)


async def _run_di(
    tmp_path: Path, *, task: SimpleNamespace, refined: str
) -> tuple[SimpleNamespace, AsyncMock, AsyncMock, AsyncMock, MagicMock]:
    from apps.ocr import services as svc
    from apps.ocr.schemas import OcrEngineType

    asset_path = tmp_path / "asset.png"
    asset_path.write_bytes(b"img")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    result = SimpleNamespace(
        markdown="raw-md",
        assets=[SimpleNamespace(path=str(asset_path), rel_path="assets/asset.png")],
        output_dir=out_dir,
        stats={},
    )
    di = MagicMock()
    di.process = AsyncMock(return_value=result)
    di.cleanup = MagicMock()
    di.output_dir = tmp_path / "di"
    refine_mock = AsyncMock(
        return_value=(
            refined,
            {"enabled": True, "chunk_count": 1, "usage_amount": 9.9},
        )
    )
    emit_mock = AsyncMock(side_effect=["raw-art", "refined-art"])
    rewrite_mock = MagicMock(side_effect=lambda markdown, _url_map: markdown)
    page_usage = SimpleNamespace(amount=1.0, uid="usage1")

    async def _read_in_loop(func, *args):
        return func(*args)

    with (
        patch("apps.ocr.pipeline.renderer.count_pdf_bytes", return_value=1),
        patch("apps.ocr.services.finance.check_quota", AsyncMock(return_value=10)),
        patch(
            "apps.ocr.document_intelligence.DocumentIntelligencePipeline",
            return_value=di,
        ),
        patch("apps.ocr.document_intelligence.summarize_stats", return_value={}),
        patch(
            "apps.ocr.document_intelligence.renderers.markdown.rewrite_asset_links",
            rewrite_mock,
        ),
        patch("utils.integrations.media.upload_file", AsyncMock(return_value="cdn")),
        patch("apps.ocr.services.asyncio.to_thread", side_effect=_read_in_loop),
        patch("apps.ocr.services.refine_ocr_markdown", refine_mock),
        patch("apps.ocr.services._emit_markdown_artifact", emit_mock),
        patch(
            "apps.ocr.services._docx_url_via_converter",
            AsyncMock(return_value="docx-url"),
        ) as converter_mock,
        patch("apps.ocr.services.checkpoint_store.clear", AsyncMock()),
        patch("apps.ocr.services.finance.estimate_ocr_cost", return_value=1.0),
        patch(
            "apps.ocr.services.finance.meter_cost",
            AsyncMock(return_value=page_usage),
        ),
        patch("apps.ocr.services.texttools.normalize_text", side_effect=lambda s: s),
    ):
        output = await svc._process_with_document_intelligence(
            task,
            BytesIO(b"%PDF"),
            "application/pdf",
            OcrEngineType.document_intelligence,
        )
    return output, refine_mock, emit_mock, converter_mock, rewrite_mock


@pytest.mark.unit
async def test_di_refine_uses_refined_artifact_and_raw_docx(tmp_path: Path) -> None:
    task = _di_task(refine="on")

    output, refine_mock, emit_mock, converter_mock, rewrite_mock = await _run_di(
        tmp_path, task=task, refined="refined-md"
    )

    refine_mock.assert_awaited_once_with(
        "raw-md",
        instruction="Amin is Amir everywhere",
        user_id="u1",
        workspace_id=None,
        task_uid="t1",
    )
    assert "POISON_USER_PROMPT" not in str(refine_mock.await_args)
    assert emit_mock.await_args_list[0].args[1] == "raw-md"
    assert emit_mock.await_args_list[1].args[1] == "refined-md"
    converter_mock.assert_awaited_once_with(
        artifact_id="raw-art",
        user_id="u1",
        tenant_id="tenant1",
        workspace_id=None,
    )
    assert output.result == "refined-md"
    assert output.usage_amount == pytest.approx(1.0)
    assert output.provider_meta["artifact_id"] == "refined-art"
    assert output.provider_meta["refine"]["raw_artifact_id"] == "raw-art"
    assert rewrite_mock.call_count == 2


@pytest.mark.unit
async def test_di_refine_off_keeps_single_artifact_and_rewrite(tmp_path: Path) -> None:
    task = _di_task(refine=None)

    with patch("apps.ocr.refine.Settings.ocr_refine", False):
        output, refine_mock, emit_mock, _converter, rewrite_mock = await _run_di(
            tmp_path, task=task, refined="unused"
        )

    refine_mock.assert_not_awaited()
    emit_mock.assert_awaited_once_with(task, "raw-md")
    assert rewrite_mock.call_count == 1
    assert output.provider_meta.get("refine", {}).get("enabled") is not True
