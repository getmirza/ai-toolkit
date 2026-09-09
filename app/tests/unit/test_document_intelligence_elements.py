"""Unit tests for apps.ocr.document_intelligence.elements."""

from unittest.mock import AsyncMock, patch

import pytest
from PIL import Image

from apps.ocr.document_intelligence.elements import (
    ElementProcessor,
    ProcessedElement,
    _split_caption_description,
)
from apps.ocr.document_intelligence.layout import LayoutElement, LayoutType


@pytest.mark.document_intelligence
class TestSplitCaptionDescription:
    r"""
    A VLM's free-text response must never leak into the caption when it
    doesn't follow the requested "caption: ...\ndescription: ..." format
    -- caption renders as real visible text, description becomes image
    alt text, so an unparsed response must fall back to description-only.
    """

    def test_well_formed_response_splits_both_parts(self) -> None:
        text = "caption: Figure 1\ndescription: A scatter plot of two groups."
        caption, description = _split_caption_description(text)
        assert caption == "Figure 1"
        assert description == "A scatter plot of two groups."

    def test_capitalized_labels_still_split(self) -> None:
        """
        Regression: a previous version matched "description:" against
        a lowercased copy but sliced the original-cased text with it, so
        an actual "Description:" response silently failed to split."""
        text = "Caption: Figure 1\nDescription: A scatter plot of two groups."
        caption, description = _split_caption_description(text)
        assert caption == "Figure 1"
        assert description == "A scatter plot of two groups."

    def test_unparseable_response_becomes_description_only(self) -> None:
        """
        Regression: this exact free-text shape used to make caption
        AND description both equal the full text, which visibly leaked
        the whole alt-text-style blob into the document body via the
        (legitimately-rendered) caption field."""
        text = "A scatter plot showing two distinct groups of data points."
        caption, description = _split_caption_description(text)
        assert caption == ""
        assert description == text

    def test_caption_without_description_becomes_description_only(self) -> None:
        text = "caption: only a caption label, no description marker"
        caption, description = _split_caption_description(text)
        assert caption == ""
        assert description == text

    def test_description_before_caption_becomes_description_only(self) -> None:
        """
        Out-of-order labels aren't a format this parses -- treat as
        unparseable rather than guessing."""
        text = "description: the real description\ncaption: a label"
        caption, description = _split_caption_description(text)
        assert caption == ""
        assert description == text

    def test_overlong_caption_folds_into_description(self) -> None:
        """
        Regression: the VLM labeled a full sentence as "caption:"
        (technically valid format, but not a real caption) -- it must
        still not render as visible text just because it followed the
        two-field format the prompt asked for."""
        text = (
            "caption: A scatter plot showing two distinct classes of data "
            "points separated by a horizontal line.\n"
            "description: A 2D coordinate system with two clusters."
        )
        caption, description = _split_caption_description(text)
        assert caption == ""
        assert "scatter plot" in description
        assert "coordinate system" in description

    def test_short_caption_with_colon_still_counts_as_short(self) -> None:
        text = "caption: شکل ۱: داده‌های سوال\ndescription: a chart."
        caption, description = _split_caption_description(text)
        assert caption == "شکل ۱: داده‌های سوال"
        assert description == "a chart."


def _elem(elem_type: LayoutType) -> LayoutElement:
    return LayoutElement(
        id="p0001_e0001",
        page_id="p0001",
        page_number=1,
        type=elem_type,
        bbox=(0, 0, 100, 100),
        padded_bbox=(0, 0, 100, 100),
        confidence=0.9,
    )


@pytest.mark.document_intelligence
class TestDigitNormalization:
    """
    Regression: the VLM inconsistently emits Arabic-Indic digits
    instead of Persian ones, most often for 4/5/6 whose glyphs
    genuinely differ between the two scripts -- every handler that
    produces reader-visible text must normalize digits before they
    reach the rendered document.
    """

    @pytest.fixture
    def crop(self) -> Image.Image:
        return Image.new("RGB", (10, 10))

    async def test_process_text_normalizes_digits(self, crop: Image.Image) -> None:
        processor = ElementProcessor(vlm_model="test-model")
        processor._vlm_call = AsyncMock(return_value="سال ٤٥٦")

        result = await processor._process_text(crop, _elem(LayoutType.paragraph))

        assert result.text == "سال ۴۵۶"

    async def test_process_table_normalizes_digits_without_touching_markup(
        self, crop: Image.Image
    ) -> None:
        processor = ElementProcessor(vlm_model="test-model")
        processor._vlm_call = AsyncMock(
            return_value="<table><tr><td>٤</td><td>٦</td></tr></table>"
        )

        result = await processor._process_table(crop, _elem(LayoutType.table))

        assert result.html == "<table><tr><td>۴</td><td>۶</td></tr></table>"
        assert result.text == result.html

    async def test_process_figure_normalizes_digits_in_caption_and_description(
        self, crop: Image.Image
    ) -> None:
        processor = ElementProcessor(vlm_model="test-model")
        processor._vlm_call = AsyncMock(
            return_value="caption: شکل ٤\ndescription: نمودار سال ٥٦."
        )

        result = await processor._process_figure(crop, _elem(LayoutType.figure))

        assert result.caption == "شکل ۴"
        assert result.description == "نمودار سال ۵۶."

    async def test_process_chart_normalizes_title_and_description_only(
        self, crop: Image.Image
    ) -> None:
        processor = ElementProcessor(vlm_model="test-model")
        processor._vlm_call = AsyncMock(
            return_value=(
                '{"chart_type": "bar", "title": "نمودار ٤",'
                ' "description": "داده سال ٥٦.",'
                ' "data": [{"label": "٤", "value": 4}]}'
            )
        )

        result = await processor._process_chart(crop, _elem(LayoutType.chart))

        assert result.caption == "نمودار ۴"
        assert result.description == "داده سال ۵۶."
        # chart_data's own numeric payload is left untouched so exact
        # values (used for e.g. plotting) aren't altered.
        assert result.chart_data["data"][0]["label"] == "٤"


@pytest.mark.document_intelligence
class TestVlmCallRetry:
    """
    Tests for ElementProcessor._vlm_call's retry behavior.

    Regression: a single transient failure (rate limit, network blip)
    on any one of potentially thousands of VLM calls across a large
    document used to kill the entire multi-hour job with nothing
    salvaged -- there was no retry at all.
    """

    @pytest.fixture
    def crop(self) -> Image.Image:
        return Image.new("RGB", (10, 10))

    async def test_retries_transient_failure_and_succeeds(
        self, crop: Image.Image, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "apps.ocr.document_intelligence.elements.asyncio.sleep", AsyncMock()
        )
        client = AsyncMock()
        client.complete_chat_json = AsyncMock(
            side_effect=[
                RuntimeError("rate limited"),
                {"choices": [{"message": {"content": "ok"}}], "usage": {}},
            ]
        )
        processor = ElementProcessor(vlm_model="test-model", openrouter_client=client)

        result = await processor._vlm_call(crop, "sys", "user")

        assert result == "ok"
        assert client.complete_chat_json.await_count == 2

    async def test_raises_after_exhausting_retries(
        self, crop: Image.Image, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "apps.ocr.document_intelligence.elements.asyncio.sleep", AsyncMock()
        )
        client = AsyncMock()
        client.complete_chat_json = AsyncMock(side_effect=RuntimeError("still down"))
        processor = ElementProcessor(vlm_model="test-model", openrouter_client=client)

        with pytest.raises(RuntimeError, match="still down"):
            await processor._vlm_call(crop, "sys", "user")

        assert client.complete_chat_json.await_count == 3

    async def test_backoff_delay_increases_between_retries(
        self, crop: Image.Image, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sleep_mock = AsyncMock()
        monkeypatch.setattr(
            "apps.ocr.document_intelligence.elements.asyncio.sleep", sleep_mock
        )
        client = AsyncMock()
        client.complete_chat_json = AsyncMock(
            side_effect=[
                RuntimeError("e1"),
                RuntimeError("e2"),
                {"choices": [{"message": {"content": "ok"}}], "usage": {}},
            ]
        )
        processor = ElementProcessor(vlm_model="test-model", openrouter_client=client)

        await processor._vlm_call(crop, "sys", "user")

        delays = [call.args[0] for call in sleep_mock.await_args_list]
        assert delays == [2.0, 4.0]

    async def test_retries_none_content_and_succeeds(
        self, crop: Image.Image, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Regression: a VLM response whose message.content is None used to
        crash with AttributeError on .strip() (or ValueError) -- it must
        instead count as a transient failure and retry."""
        monkeypatch.setattr(
            "apps.ocr.document_intelligence.elements.asyncio.sleep", AsyncMock()
        )
        client = AsyncMock()
        client.complete_chat_json = AsyncMock(
            side_effect=[
                {"choices": [{"message": {"content": None}}], "usage": {}},
                {"choices": [{"message": {"content": "good text"}}], "usage": {}},
            ]
        )
        processor = ElementProcessor(vlm_model="test-model", openrouter_client=client)

        result = await processor._vlm_call(crop, "sys", "user")

        assert result == "good text"
        assert client.complete_chat_json.await_count == 2

    async def test_retries_blank_content_and_succeeds(
        self, crop: Image.Image, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "apps.ocr.document_intelligence.elements.asyncio.sleep", AsyncMock()
        )
        client = AsyncMock()
        client.complete_chat_json = AsyncMock(
            side_effect=[
                {"choices": [{"message": {"content": ""}}], "usage": {}},
                {"choices": [{"message": {"content": "good text"}}], "usage": {}},
            ]
        )
        processor = ElementProcessor(vlm_model="test-model", openrouter_client=client)

        result = await processor._vlm_call(crop, "sys", "user")

        assert result == "good text"
        assert client.complete_chat_json.await_count == 2

    async def test_raises_after_empty_content_on_all_attempts(
        self, crop: Image.Image, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Empty content on every attempt must exhaust retries exactly like a
        persistent transport failure, then raise ValueError."""
        monkeypatch.setattr(
            "apps.ocr.document_intelligence.elements.asyncio.sleep", AsyncMock()
        )
        client = AsyncMock()
        client.complete_chat_json = AsyncMock(
            return_value={"choices": [{"message": {"content": None}}], "usage": {}}
        )
        processor = ElementProcessor(vlm_model="test-model", openrouter_client=client)

        with pytest.raises(ValueError, match="empty content"):
            await processor._vlm_call(crop, "sys", "user")

        assert client.complete_chat_json.await_count == 3


@pytest.mark.document_intelligence
class TestProcessRoutingAndStats:
    @pytest.fixture
    def crop(self) -> Image.Image:
        return Image.new("RGB", (10, 10))

    async def test_process_routes_chart_code_and_unknown(
        self, crop: Image.Image
    ) -> None:
        processor = ElementProcessor(vlm_model="test-model")
        processor._process_chart = AsyncMock(return_value=ProcessedElement(text="c"))
        processor._process_code = AsyncMock(return_value=ProcessedElement(text="k"))
        processor._process_text = AsyncMock(return_value=ProcessedElement(text="t"))

        chart = await processor.process(_elem(LayoutType.chart), crop)
        code = await processor.process(_elem(LayoutType.code), crop)
        unknown = await processor.process(_elem(LayoutType.unknown), crop)

        assert chart.text == "c"
        assert code.text == "k"
        assert unknown.text == "t"
        processor._process_chart.assert_awaited_once()
        processor._process_code.assert_awaited_once()
        processor._process_text.assert_awaited_once()

    async def test_process_code_extracts_source(self, crop: Image.Image) -> None:
        processor = ElementProcessor(vlm_model="test-model")
        processor._vlm_call = AsyncMock(return_value="def f():\n    return 1")

        result = await processor._process_code(crop, _elem(LayoutType.code))
        assert "def f" in result.text

    async def test_process_chart_falls_back_when_json_is_invalid(
        self, crop: Image.Image
    ) -> None:
        processor = ElementProcessor(vlm_model="test-model")
        processor._vlm_call = AsyncMock(side_effect=["not-json", "plain chart"])

        result = await processor._process_chart(crop, _elem(LayoutType.chart))

        assert result.chart_data is not None
        assert result.chart_data["chart_type"] == "unknown"
        assert result.description == "plain chart"
        assert processor._vlm_call.await_count == 2

    async def test_vlm_call_sets_response_format_without_injected_client(
        self, crop: Image.Image
    ) -> None:
        processor = ElementProcessor(vlm_model="test-model")
        payload = {
            "choices": [{"message": {"content": '{"ok": true}'}}],
            "usage": {"total_tokens": 3},
        }
        with patch(
            "utils.integrations.openrouter.complete_chat_json",
            new_callable=AsyncMock,
            return_value=payload,
        ) as complete:
            text = await processor._vlm_call(
                crop,
                "sys",
                "user",
                response_format={"type": "json_object"},
            )

        assert text == '{"ok": true}'
        body = complete.await_args.args[0]
        assert body["response_format"] == {"type": "json_object"}

    def test_log_stats_skips_empty_and_groups_by_type(self) -> None:
        processor = ElementProcessor(vlm_model="test-model")
        processor.log_stats()
        processor.stats = [
            {"type": "paragraph", "duration": 1.0},
            {"type": "paragraph", "duration": 3.0},
            {"type": "table", "duration": 2.0},
        ]
        with patch(
            "apps.ocr.document_intelligence.elements.logger.info"
        ) as log_info:
            processor.log_stats()
        messages = " ".join(str(call.args) for call in log_info.call_args_list)
        assert "paragraph" in messages
        assert "table" in messages
