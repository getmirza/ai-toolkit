"""Page-mode marker lines: pictures, running header and footer."""

import zipfile
from io import BytesIO

import pymupdf
import pytest
from docx import Document

from apps.ocr.document_intelligence.layout import LayoutType
from apps.ocr.document_intelligence.page_markers import placeholder, split_markers
from apps.ocr.document_intelligence.pipeline import DocumentIntelligencePipeline

MARKED_PAGE = (
    "@header: شرکت آرکان — گزارش داخلی\n"
    "# گزارش فصل تابستان\n\n"
    "متن اول گزارش.\n\n"
    "@picture: 300,100,600,900\n"
    "نمودار ۱: سفارش‌ها\n\n"
    "متن پایانی.\n"
    "@footer: صفحه {PAGE}\n"
)


class FakeClient:
    """complete_chat_json-shaped client that returns one fixed page."""

    def __init__(self, reply: str) -> None:
        self.reply = reply

    async def complete_chat_json(self, body: dict) -> dict:
        return {
            "model": "fake-vlm",
            "choices": [{"message": {"content": self.reply}}],
            "usage": {"total_tokens": 42},
        }


def _pdf() -> BytesIO:
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=400)
    page.draw_rect(pymupdf.Rect(40, 130, 260, 230), color=(0, 0, 1), fill=(0, 0, 1))
    buf = BytesIO(doc.tobytes())
    doc.close()
    return buf


@pytest.mark.unit
def test_split_markers_takes_out_pictures_header_and_footer() -> None:
    marked = split_markers(MARKED_PAGE)
    assert marked.headers == ["شرکت آرکان — گزارش داخلی"]
    assert marked.footers == ["صفحه {PAGE}"]
    assert len(marked.pictures) == 1
    box = marked.pictures[0]
    assert (box.top, box.left, box.bottom, box.right) == (0.3, 0.1, 0.6, 0.9)
    assert "@" not in marked.markdown
    # The picture keeps its place: after the first paragraph, before its caption.
    body = marked.markdown
    assert body.index("متن اول") < body.index(placeholder(0)) < body.index("نمودار ۱")


@pytest.mark.unit
def test_split_markers_drops_broken_boxes_and_empty_regions() -> None:
    marked = split_markers("@picture: 10,10,10,500\n@picture: a,b\n@header:\nمتن")
    assert marked.pictures == []
    assert marked.headers == []
    # A line that only looks like a marker is text.
    assert "@picture: a,b" in marked.markdown


@pytest.mark.unit
async def test_page_mode_places_picture_and_promotes_marked_header_footer() -> None:
    pipe = DocumentIntelligencePipeline(
        mode="page", page_models=["m1"], openrouter_client=FakeClient(MARKED_PAGE)
    )
    result = await pipe.process(_pdf(), "doc.pdf")
    try:
        nodes = result.document_ast.pages[0].nodes
        types = [n.type for n in nodes]
        assert LayoutType.figure in types
        figure = nodes[types.index(LayoutType.figure)]
        assert figure.asset_path
        # The figure sits between the paragraph before it and its caption.
        texts = [n.text for n in nodes]
        assert texts.index("متن اول گزارش.") < types.index(LayoutType.figure)
        assert not any(placeholder(0) in t for t in texts)

        doc = Document(BytesIO(result.docx_bytes))
        section = doc.sections[0]
        assert "شرکت آرکان" in section.header.paragraphs[0].text
        footer_xml = section.footer._element.xml
        assert "PAGE" in footer_xml and "صفحه" in footer_xml
        body_text = "\n".join(p.text for p in doc.paragraphs)
        assert "شرکت آرکان" not in body_text  # header lives in the header part only
        package = zipfile.ZipFile(BytesIO(result.docx_bytes))
        assert any(n.startswith("word/media/") for n in package.namelist())
    finally:
        pipe.cleanup()
