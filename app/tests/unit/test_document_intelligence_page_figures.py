"""Page mode pictures found by a layout model and labelled on the page image."""

import asyncio
import logging
import time
from io import BytesIO

import pymupdf
import pytest
from PIL import Image

from apps.ocr.document_intelligence.layout import LayoutType
from apps.ocr.document_intelligence.page_figures import (
    PictureFinder,
    draw_tags,
    pick_pictures,
    tags_to_markers,
)
from apps.ocr.document_intelligence.page_markers import PictureBox
from apps.ocr.document_intelligence.pipeline import DocumentIntelligencePipeline

BOX_A = PictureBox(left=0.1, top=0.2, right=0.5, bottom=0.4)
BOX_B = PictureBox(left=0.2, top=0.6, right=0.9, bottom=0.8)


class FakeClient:
    """complete_chat_json-shaped client that records every request."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.bodies: list[dict] = []

    async def complete_chat_json(self, body: dict) -> dict:
        self.bodies.append(body)
        return {
            "model": "fake-vlm",
            "choices": [{"message": {"content": self.reply}}],
            "usage": {"total_tokens": 42},
        }


class FakeFinder:
    """PictureFinder-shaped stub: fixed pictures, or an error."""

    def __init__(
        self, pictures: list[PictureBox], error: Exception | None = None
    ) -> None:
        self.pictures = pictures
        self.error = error
        self.calls = 0

    async def find(self, image: Image.Image) -> list[PictureBox]:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.pictures


def _pdf() -> BytesIO:
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=400)
    page.draw_rect(pymupdf.Rect(40, 130, 260, 230), color=(0, 0, 1), fill=(0, 0, 1))
    buf = BytesIO(doc.tobytes())
    doc.close()
    return buf


def _prompt_of(body: dict) -> str:
    return body["messages"][0]["content"][0]["text"]


def _red_pixels(image: Image.Image) -> int:
    colors = image.convert("RGB").getcolors(maxcolors=1 << 24) or []
    return sum(count for count, color in colors if color == (255, 0, 0))


# ── picking pictures out of the layout model's boxes ─────────────────────────


@pytest.mark.unit
def test_pick_pictures_keeps_confident_large_pictures_top_to_bottom() -> None:
    raw = [
        {"label": "chart", "score": 0.9, "coordinate": [100, 600, 900, 800]},
        {"label": "image", "score": 0.8, "coordinate": [100, 100, 500, 300]},
        {"label": "text", "score": 0.99, "coordinate": [0, 0, 1000, 50]},
        {"label": "seal", "score": 0.4, "coordinate": [0, 0, 500, 500]},  # unsure
        {"label": "image", "score": 0.9, "coordinate": [0, 0, 50, 50]},  # tiny
    ]
    pictures = pick_pictures(raw, width=1000, height=1000)
    assert pictures == [
        PictureBox(left=0.1, top=0.1, right=0.5, bottom=0.3),
        PictureBox(left=0.1, top=0.6, right=0.9, bottom=0.8),
    ]


# ── drawing the labels ───────────────────────────────────────────────────────


@pytest.mark.unit
def test_draw_tags_frames_every_picture_on_a_copy() -> None:
    page = Image.new("RGB", (1000, 1400), "white")
    tagged = draw_tags(page, [BOX_A, BOX_B])
    assert tagged is not page
    assert _red_pixels(page) == 0  # the original stays clean for cropping
    # Each picture gets a red frame: its four corners are red.
    for box in (BOX_A, BOX_B):
        for x, y in (
            (box.left, box.top),
            (box.right, box.top),
            (box.left, box.bottom),
            (box.right, box.bottom),
        ):
            px = tagged.getpixel((int(x * 1000), int(y * 1400)))
            assert px == (255, 0, 0)
    # The inside of a picture (away from its label tag) stays visible.
    assert tagged.getpixel((450, 500)) == (255, 255, 255)


@pytest.mark.unit
def test_draw_tags_shrinks_to_max_side() -> None:
    tagged = draw_tags(Image.new("RGB", (2480, 3508), "white"), [BOX_A], 2000)
    assert max(tagged.size) == 2000


# ── labels back to picture markers ───────────────────────────────────────────


@pytest.mark.unit
def test_a_label_line_becomes_a_picture_marker_with_the_layout_box() -> None:
    result = tags_to_markers(
        "متن اول\n[[FIG 1]]\nزیرنویس\n**[[FIG 2]]**\nپایان", [BOX_A, BOX_B]
    )
    assert result.markdown == (
        "متن اول\n@picture: 200,100,400,500\nزیرنویس\n@picture: 600,200,800,900\nپایان"
    )
    assert (result.placed, result.missing, result.unknown) == (2, 0, 0)


@pytest.mark.unit
def test_an_omitted_label_is_appended_at_the_end_of_the_page() -> None:
    result = tags_to_markers("[[FIG 2]]\nمتن", [BOX_A, BOX_B])
    assert (
        result.markdown == "@picture: 600,200,800,900\nمتن\n\n@picture: 200,100,400,500"
    )
    assert (result.placed, result.missing) == (1, 1)


@pytest.mark.unit
def test_unknown_inline_and_repeated_labels_leave_no_text() -> None:
    result = tags_to_markers(
        "[[FIG 7]]\nدر متن [[FIG 1]] آمده\n| a | [[ fig 2 ]] |\n[[FIG 2]]\n[[FIG 2]]",
        [BOX_A, BOX_B],
    )
    assert "FIG" not in result.markdown.upper()
    assert "در متن  آمده" in result.markdown
    # FIG 2 is placed once on its own line; inline FIG 1 is appended at the end.
    assert result.markdown.count("@picture: 600,200,800,900") == 1
    assert result.markdown.endswith("@picture: 200,100,400,500")
    assert (result.placed, result.missing, result.unknown) == (1, 1, 1)


# ── the pipeline ─────────────────────────────────────────────────────────────


REPLY = "# عنوان\n\nمتن اول.\n\n[[FIG 1]]\n\nمتن پایانی [[FIG 9]].\n"


@pytest.mark.unit
async def test_page_with_pictures_is_read_with_labels_and_gets_a_figure() -> None:
    client = FakeClient(REPLY)
    finder = FakeFinder([BOX_A])
    pipe = DocumentIntelligencePipeline(
        mode="page", page_models=["m1"], openrouter_client=client, picture_finder=finder
    )
    try:
        result = await pipe.process(_pdf(), "doc.pdf")
        assert finder.calls == 1
        assert "[[FIG 1]]" in _prompt_of(client.bodies[0])
        nodes = result.document_ast.pages[0].nodes
        types = [n.type for n in nodes]
        assert types.count(LayoutType.figure) == 1
        texts = [n.text for n in nodes]
        assert texts.index("متن اول.") < types.index(LayoutType.figure)
        for marker in ("[[FIG", "@picture", "@header", "@footer", "MIRZAPICTURE"):
            assert marker not in result.markdown
    finally:
        pipe.cleanup()


@pytest.mark.unit
async def test_page_without_pictures_uses_the_plain_prompt() -> None:
    client = FakeClient("متن ساده.")
    pipe = DocumentIntelligencePipeline(
        mode="page",
        page_models=["m1"],
        openrouter_client=client,
        picture_finder=FakeFinder([]),
    )
    try:
        result = await pipe.process(_pdf(), "doc.pdf")
        prompt = _prompt_of(client.bodies[0])
        assert "[[FIG" not in prompt
        assert "@picture" not in prompt and "@header" not in prompt
        assert "متن ساده." in result.markdown
    finally:
        pipe.cleanup()


@pytest.mark.unit
async def test_layout_failure_falls_back_to_the_plain_prompt(caplog) -> None:
    client = FakeClient("متن ساده.")
    pipe = DocumentIntelligencePipeline(
        mode="page",
        page_models=["m1"],
        openrouter_client=client,
        picture_finder=FakeFinder([], error=RuntimeError("paddle broke")),
    )
    try:
        with caplog.at_level(logging.WARNING):
            result = await pipe.process(_pdf(), "doc.pdf")
        assert not result.stats.pages[0].failed
        assert "[[FIG" not in _prompt_of(client.bodies[0])
        assert "متن ساده." in result.markdown
        assert any("fallback=True" in r.getMessage() for r in caplog.records)
    finally:
        pipe.cleanup()


@pytest.mark.unit
async def test_comic_mode_never_looks_for_pictures() -> None:
    finder = FakeFinder([BOX_A])
    pipe = DocumentIntelligencePipeline(
        mode="comic",
        page_models=["m1"],
        openrouter_client=FakeClient("@picture: 0,0,500,1000\nHI"),
        picture_finder=finder,
    )
    try:
        await pipe.process(_pdf(), "doc.pdf")
        assert finder.calls == 0
    finally:
        pipe.cleanup()


# ── the finder itself ────────────────────────────────────────────────────────


@pytest.mark.unit
async def test_finder_times_out_instead_of_holding_the_page() -> None:
    def slow(_: Image.Image) -> list[dict]:
        time.sleep(0.5)
        return []

    finder = PictureFinder(predict=slow, timeout_s=0.05)
    with pytest.raises(asyncio.TimeoutError):
        await finder.find(Image.new("RGB", (100, 100), "white"))


@pytest.mark.unit
async def test_finder_returns_picked_pictures() -> None:
    def predict(_: Image.Image) -> list[dict]:
        return [{"label": "image", "score": 0.9, "coordinate": [10, 20, 60, 80]}]

    finder = PictureFinder(predict=predict, timeout_s=5)
    pictures = await finder.find(Image.new("RGB", (100, 100), "white"))
    assert pictures == [PictureBox(left=0.1, top=0.2, right=0.6, bottom=0.8)]


@pytest.mark.unit
async def test_finder_reads_a_shrunk_page_and_keeps_fractions() -> None:
    seen: list[tuple[int, int]] = []

    def predict(image: Image.Image) -> list[dict]:
        seen.append(image.size)
        w, h = image.size
        box = [0.1 * w, 0.2 * h, 0.6 * w, 0.8 * h]
        return [{"label": "image", "score": 0.9, "coordinate": box}]

    finder = PictureFinder(predict=predict, timeout_s=5, max_side=1600)
    pictures = await finder.find(Image.new("RGB", (2480, 3508), "white"))
    assert max(seen[0]) == 1600
    [box] = pictures
    assert box.left == pytest.approx(0.1, abs=1e-3)
    assert box.bottom == pytest.approx(0.8, abs=1e-3)


@pytest.mark.unit
async def test_finder_runs_pages_side_by_side_with_two_workers() -> None:
    def slow(_: Image.Image) -> list[dict]:
        time.sleep(0.3)
        return []

    finder = PictureFinder(predict=slow, timeout_s=5, workers=2)
    page = Image.new("RGB", (100, 100), "white")
    t0 = time.monotonic()
    await asyncio.gather(finder.find(page), finder.find(page))
    assert time.monotonic() - t0 < 0.55


@pytest.mark.unit
async def test_breaker_stops_calling_a_broken_model_after_three_failures(
    caplog,
) -> None:
    calls = 0

    def broken(_: Image.Image) -> list[dict]:
        nonlocal calls
        calls += 1
        raise RuntimeError

    finder = PictureFinder(predict=broken, timeout_s=5)
    page = Image.new("RGB", (100, 100), "white")
    with caplog.at_level(logging.WARNING):
        for _ in range(5):
            with pytest.raises(Exception):  # ruff: ignore[assert-raises-exception] -- any error falls back
                await finder.find(page)
    assert calls == 3
    opened = [r for r in caplog.records if "breaker" in r.getMessage()]
    assert len(opened) == 1


@pytest.mark.unit
async def test_a_tagging_error_falls_back_to_the_plain_prompt(monkeypatch) -> None:
    from apps.ocr.document_intelligence import pipeline as pipeline_module

    def broken(*_: object, **__: object) -> Image.Image:
        raise OSError

    monkeypatch.setattr(pipeline_module, "draw_tags", broken)
    client = FakeClient("متن ساده.")
    pipe = DocumentIntelligencePipeline(
        mode="page",
        page_models=["m1"],
        openrouter_client=client,
        picture_finder=FakeFinder([BOX_A]),
    )
    try:
        result = await pipe.process(_pdf(), "doc.pdf")
        assert not result.stats.pages[0].failed
        assert "[[FIG" not in _prompt_of(client.bodies[0])
        assert "متن ساده." in result.markdown
        assert LayoutType.figure not in [
            n.type for n in result.document_ast.pages[0].nodes
        ]
    finally:
        pipe.cleanup()


@pytest.mark.unit
@pytest.mark.parametrize(
    "line",
    ["[FIG 1]", "**[[FIG 1]]**", "## [[FIG 1]]", "- [[FIG 1]]", "1. [[FIG 1]]"],
)
def test_label_variants_become_a_marker_with_no_empty_heading_or_bullet(
    line: str,
) -> None:
    result = tags_to_markers(f"متن\n{line}\nپایان", [BOX_A])
    assert result.markdown == "متن\n@picture: 200,100,400,500\nپایان"
    assert result.placed == 1


@pytest.mark.unit
def test_a_heading_with_a_label_and_text_keeps_its_text() -> None:
    result = tags_to_markers("## [[FIG 1]] نمودار فروش", [BOX_A])
    assert result.markdown == "@picture: 200,100,400,500\n## نمودار فروش"


@pytest.mark.unit
def test_pick_pictures_drops_a_box_mostly_inside_another() -> None:
    raw = [
        {"label": "image", "score": 0.9, "coordinate": [100, 100, 900, 900]},
        {"label": "chart", "score": 0.8, "coordinate": [150, 150, 500, 500]},
        {"label": "image", "score": 0.8, "coordinate": [800, 800, 1000, 1000]},
    ]
    pictures = pick_pictures(raw, width=1000, height=1000)
    # The chart sits inside the big image; the corner one is only 25% inside.
    assert pictures == [
        PictureBox(left=0.1, top=0.1, right=0.9, bottom=0.9),
        PictureBox(left=0.8, top=0.8, right=1.0, bottom=1.0),
    ]


@pytest.mark.unit
async def test_queue_timeouts_do_not_pause_layout() -> None:
    # A burst of pages waiting for a busy model is load, not a broken model:
    # measured 2026-12-10, counting timeouts paused layout on a cold start and
    # 53 of 60 pages lost their pictures.
    def slow(_: Image.Image) -> list[dict]:
        time.sleep(0.1)
        return []

    finder = PictureFinder(predict=slow, timeout_s=0.02)
    page = Image.new("RGB", (100, 100), "white")
    for _ in range(4):
        with pytest.raises(TimeoutError):
            await finder.find(page)
