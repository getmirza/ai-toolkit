"""Page mode of the Document Intelligence pipeline: one VLM call per page."""

from io import BytesIO
from unittest.mock import patch

import pymupdf
import pytest
from PIL import Image

from apps.ocr.document_intelligence.layout import LayoutDetector, LayoutType
from apps.ocr.document_intelligence.page_reader import (
    PageReader,
    collapse_repetition,
    normalize_bullets,
)
from apps.ocr.document_intelligence.pipeline import DocumentIntelligencePipeline

PAGE_MD = (
    "# گزارش ماهانه\n\n"
    "این یک متن آزمایشی است که باید بدون ترجمه بماند.\n\n"
    "| ستون | مقدار |\n|---|---|\n| الف | ۱ |\n"
)


class FakeClient:
    """complete_chat_json-shaped client that records every request."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.bodies: list[dict] = []

    async def complete_chat_json(self, body: dict) -> dict:
        self.bodies.append(body)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return {
            "model": "fake-vlm",
            "choices": [{"message": {"content": reply}}],
            "usage": {"total_tokens": 42},
        }


def _pdf(pages: int) -> BytesIO:
    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page(width=300, height=400)
    buf = BytesIO(doc.tobytes())
    doc.close()
    return buf


@pytest.mark.unit
def test_collapse_repetition_cuts_dot_leaders_and_repeated_lines() -> None:
    looped = "فهرست\n- فصل یک " + "." * 5000 + " ۱\n" + "تکرار\n" * 50 + "پایان"
    out = collapse_repetition(looped)
    assert "." * 9 not in out
    assert out.count("تکرار") == 2
    assert out.endswith("پایان")
    assert collapse_repetition("سطر\n\nسطر\nدیگر") == "سطر\n\nسطر\nدیگر"
    kept = "شماره حساب 0000000000123 |----------------------|"
    assert collapse_repetition(kept) == kept


@pytest.mark.unit
def test_bullet_glyphs_become_markdown_bullets() -> None:
    text = "• یک\n  ● دو\n– سه\nمتن – با خط تیره\n•بدون فاصله"
    assert normalize_bullets(text) == (
        "- یک\n  - دو\n- سه\nمتن – با خط تیره\n•بدون فاصله"
    )


@pytest.mark.document_intelligence
async def test_page_mode_keeps_glyph_bullets_as_a_list() -> None:
    client = FakeClient(["# عنوان\n\n• مورد اول\n• مورد دوم\n\nپاراگراف."])
    pipe = DocumentIntelligencePipeline(
        mode="page", page_models=["m1"], openrouter_client=client
    )
    result = await pipe.process(_pdf(1), "doc.pdf")
    pipe.cleanup()
    assert "- مورد اول\n- مورد دوم" in result.markdown
    assert "# عنوان" in result.markdown


@pytest.mark.unit
async def test_page_reader_sends_one_downscaled_image_and_keeps_text() -> None:
    client = FakeClient([PAGE_MD])
    reader = PageReader(["m1", "m2"], client=client, max_side=500)
    reading = await reader.read(Image.new("RGB", (2480, 3508), "white"))
    assert reading.markdown == PAGE_MD.strip()
    assert reading.tokens == 42
    (body,) = client.bodies
    content = body["messages"][0]["content"]
    url = content[1]["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    import base64

    img = Image.open(BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert max(img.size) == 500
    assert "do not translate" in content[0]["text"]


@pytest.mark.unit
async def test_page_reader_retries_empty_content() -> None:
    client = FakeClient(["", "متن"])
    with patch("apps.ocr.document_intelligence.elements._VLM_RETRY_BACKOFF_SECONDS", 0):
        reading = await PageReader(["m1"], client=client).read(
            Image.new("RGB", (50, 50))
        )
    assert reading.markdown == "متن"
    assert len(client.bodies) == 2


class FinishedEmptyClient(FakeClient):
    """The real reply for a photo sticker: ended normally ("stop"), no text."""

    async def complete_chat_json(self, body: dict) -> dict:
        self.bodies.append(body)
        return {
            "model": "fake-vlm",
            "choices": [{"message": {"content": None}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 1279},
        }


@pytest.mark.unit
async def test_page_reader_takes_a_finished_empty_reply_as_no_text() -> None:
    # AI-TOOLKIT-3E: the prompt says "output nothing" for a picture with no
    # text; the reader retried that answer and then failed the page.
    client = FinishedEmptyClient([""])
    with patch("apps.ocr.document_intelligence.elements._VLM_RETRY_BACKOFF_SECONDS", 0):
        reading = await PageReader(["m1"], client=client).read(
            Image.new("RGB", (50, 50))
        )
    assert reading.markdown == ""
    assert len(client.bodies) == 1


@pytest.mark.document_intelligence
async def test_page_mode_one_call_per_page_and_no_layout_model() -> None:
    client = FakeClient([PAGE_MD])
    pipe = DocumentIntelligencePipeline(
        mode="page", page_models=["m1"], openrouter_client=client
    )
    with patch.object(
        LayoutDetector, "detect", side_effect=AssertionError("layout used")
    ):
        result = await pipe.process(_pdf(3), "doc.pdf")
    pipe.cleanup()
    assert len(client.bodies) == 3
    assert "گزارش ماهانه" in result.markdown
    assert "| الف | ۱ |" in result.markdown
    assert result.docx_bytes[:2] == b"PK"
    pages = result.document_ast.pages
    assert [p.page_number for p in pages] == [1, 2, 3]
    assert all(n.page_number == p.page_number for p in pages for n in p.nodes)
    assert any(n.type == LayoutType.table for n in pages[0].nodes)
    assert result.stats.pages[0].elements[0]["type"] == "page"
    assert pipe.model_label == "m1"


@pytest.mark.document_intelligence
async def test_page_mode_failed_page_is_isolated() -> None:
    class FailSecond(FakeClient):
        calls = 0

        async def complete_chat_json(self, body: dict) -> dict:
            self.calls += 1
            if self.calls in (2, 3, 4):  # page 2 and its two retries
                error = RuntimeError("upstream down")
                raise error
            return await super().complete_chat_json(body)

    client = FailSecond([PAGE_MD])
    pipe = DocumentIntelligencePipeline(
        mode="page",
        page_models=["m1"],
        openrouter_client=client,
        max_concurrent_pages=1,
    )
    with patch("apps.ocr.document_intelligence.elements._VLM_RETRY_BACKOFF_SECONDS", 0):
        result = await pipe.process(_pdf(3), "doc.pdf")
    pipe.cleanup()
    # Page 2 fails its first attempt without stopping pages 1 and 3; the
    # second pass (_retry_failed_pages) then reads it.
    assert [p.failed for p in result.stats.pages] == [False, False, False]
    assert result.markdown.count("گزارش ماهانه") == 3
    assert client.calls == 6  # 3 pages, 2 retries on page 2, its second pass


@pytest.mark.unit
def test_element_mode_stays_the_default() -> None:
    pipe = DocumentIntelligencePipeline()
    try:
        assert pipe.mode == "element"
        assert pipe.page_reader is None
    finally:
        pipe.cleanup()
