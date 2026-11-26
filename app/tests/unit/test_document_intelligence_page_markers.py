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


# A model sometimes wraps its whole answer in a code fence ("```bubble",
# "```text"). Seen 2026-11-01 on 3 of 21 pages of a real webtoon: the page
# became one code block, its pictures were never placed and "MIRZAPICTURE0"
# was printed as text in the Word file.
FENCED_PAGE = (
    "```text\n"
    "@picture: 0,0,400,1000\n"
    "PHEW...\n"
    "@picture: 500,0,900,1000\n"
    "NOW I UNDERSTAND.\n"
    "```\n"
)


@pytest.mark.unit
@pytest.mark.parametrize("tag", ["", "text", "bubble", "markdown"])
def test_a_fence_around_marker_lines_is_not_code(tag: str) -> None:
    marked = split_markers(FENCED_PAGE.replace("```text", f"```{tag}"))
    assert len(marked.pictures) == 2
    assert "```" not in marked.markdown
    assert "PHEW..." in marked.markdown


@pytest.mark.unit
def test_a_real_code_block_on_the_page_stays_code() -> None:
    page = "Run this:\n\n```python\nprint('@picture: 1,2,3,4')\nx = 1\n```\n"
    marked = split_markers(page)
    assert marked.markdown.count("```") == 2
    assert not marked.pictures


@pytest.mark.unit
async def test_fenced_comic_answer_places_its_pictures_in_word() -> None:
    pipe = DocumentIntelligencePipeline(
        mode="comic", page_models=["m1"], openrouter_client=FakeClient(FENCED_PAGE)
    )
    result = await pipe.process(_pdf(), "comic.pdf")
    try:
        nodes = result.document_ast.pages[0].nodes
        assert [n.type for n in nodes].count(LayoutType.figure) == 2
        assert LayoutType.code not in [n.type for n in nodes]
        body = "\n".join(
            p.text for p in Document(BytesIO(result.docx_bytes)).paragraphs
        )
        assert "MIRZAPICTURE" not in body
        assert "PHEW..." in body and "NOW I UNDERSTAND." in body
    finally:
        pipe.cleanup()


@pytest.mark.unit
def test_a_cut_off_fence_around_markers_does_not_swallow_the_page() -> None:
    marked = split_markers("```text\n@picture: 0,0,400,1000\nPHEW...\n")
    assert len(marked.pictures) == 1
    assert "```" not in marked.markdown


@pytest.mark.unit
def test_code_after_a_fenced_page_stays_code() -> None:
    page = FENCED_PAGE + "\nThen run:\n\n```python\nx = 1\n```\n"
    marked = split_markers(page)
    assert len(marked.pictures) == 2
    assert marked.markdown.count("```") == 2
    assert marked.markdown.index("PHEW...") < marked.markdown.index("```python")


@pytest.mark.unit
@pytest.mark.parametrize("tag", ["text", "markdown", "md"])
def test_a_page_wrapped_as_plain_text_is_unwrapped(tag: str) -> None:
    marked = split_markers(f"```{tag}\n# Title\n\nFirst paragraph.\n```\n")
    assert "```" not in marked.markdown
    assert marked.markdown.startswith("# Title")


@pytest.mark.unit
@pytest.mark.parametrize(
    "page",
    [
        "```python\nx = 1\nprint(x)\n```\n",
        "```\nx = 1\n```\n",
        "```text\nintro\n```python\nx = 1\n```\nend\n```\n",
    ],
)
def test_a_code_page_keeps_its_fence(page: str) -> None:
    assert split_markers(page).markdown.count("```") == page.count("```")


# 2026-11-26, production page-mode output of a 16-page Persian procedure:
# the model wrote picture boxes inside table cells, inside a footer line and
# wrapped in emphasis, and every one of them reached the user as raw text.
def test_a_picture_line_wrapped_in_emphasis_is_a_picture() -> None:
    page = split_markers("متن.\n\n*@picture: 14,102,53,338*\n\nپایان.")
    assert "@picture" not in page.markdown
    assert len(page.pictures) == 1


def test_a_picture_box_inside_a_table_cell_or_footer_is_removed() -> None:
    page = split_markers(
        "| امضا | @picture: 663, 255, 786, 312 | مدیر |\n"
        "| --- | --- | --- |\n\n"
        "کد سند: ICE | محل مهر اعتبار: @picture: 875,243,908,291 | صفحه ۳\n"
    )
    assert "@picture" not in page.markdown
    assert "| امضا |  | مدیر |" in page.markdown
    assert "محل مهر اعتبار:" in page.markdown


def test_saved_ocr_text_links_figures_on_the_public_media_host(monkeypatch) -> None:
    # The same output linked its figures as http://media:8000/..., a host only
    # the containers can reach.
    from apps.ocr import services
    from server.config import Settings

    monkeypatch.setattr(Settings, "media_base_url", "http://media:8000/api/media/v1")
    monkeypatch.setattr(
        Settings, "media_public_base_url", "https://getmirza.ir/api/media/v1/"
    )
    text = "متن\n\n![](http://media:8000/api/media/v1/f/01a2-x)\n"
    assert services.public_media_links(text) == (
        "متن\n\n![](https://getmirza.ir/api/media/v1/f/01a2-x)\n"
    )
