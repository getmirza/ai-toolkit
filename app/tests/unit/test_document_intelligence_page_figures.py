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
    LayoutBusyError,
    PictureFinder,
    draw_tags,
    pdf_pictures,
    pick_pictures,
    tags_to_markers,
)
from apps.ocr.document_intelligence.page_markers import PictureBox
from apps.ocr.document_intelligence.pipeline import DocumentIntelligencePipeline


@pytest.fixture(autouse=True)
def _ocr_loggers_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    # The session ``db`` fixture runs Settings.config_logger(); its dictConfig
    # disables loggers created before it (these modules, imported at
    # collection), so caplog saw nothing once a db test had run first.
    for name in (
        "apps.ocr.document_intelligence.pipeline",
        "apps.ocr.document_intelligence.page_figures",
    ):
        monkeypatch.setattr(logging.getLogger(name), "disabled", False)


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


def _png(width: int, height: int, color: str = "gray") -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _scan_pdf() -> BytesIO:
    """Return a scanned page: one picture covering the whole page."""
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=400)
    page.insert_image(page.rect, stream=_png(300, 400, "white"))
    buf = BytesIO(doc.tobytes())
    doc.close()
    return buf


def _digital_pdf(*rects: tuple[float, float, float, float]) -> BytesIO:
    """Return a digital page: text, plus one embedded picture per rectangle."""
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=400)
    page.insert_text((20, 30), "Report text", fontsize=12)
    for rect in rects:
        page.insert_image(
            pymupdf.Rect(*rect), stream=_png(50, 50), keep_proportion=False
        )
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
        result = await pipe.process(_scan_pdf(), "doc.pdf")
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
            result = await pipe.process(_scan_pdf(), "doc.pdf")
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
        result = await pipe.process(_scan_pdf(), "doc.pdf")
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


# ── pictures from the PDF itself ─────────────────────────────────────────────


def _rounded(box: PictureBox) -> tuple[float, ...]:
    return tuple(round(v, 3) for v in (box.left, box.top, box.right, box.bottom))


def _first_page(buf: BytesIO) -> pymupdf.Page:
    return pymupdf.open(stream=buf.getvalue(), filetype="pdf")[0]


@pytest.mark.unit
def test_digital_page_pictures_come_from_the_pdf() -> None:
    page = _first_page(_digital_pdf((30, 200, 270, 300), (30, 60, 150, 160)))
    pictures = pdf_pictures(page)
    assert pictures is not None
    assert [round(p.top, 2) for p in pictures] == [0.15, 0.5]  # top to bottom
    assert _rounded(pictures[1]) == (0.1, 0.5, 0.9, 0.75)


@pytest.mark.unit
def test_digital_page_drops_tiny_and_nested_pictures() -> None:
    page = _first_page(
        _digital_pdf((30, 100, 270, 300), (40, 110, 100, 170), (0, 0, 10, 10))
    )
    assert [_rounded(p) for p in pdf_pictures(page) or []] == [(0.1, 0.25, 0.9, 0.75)]


@pytest.mark.unit
def test_digital_page_without_pictures_has_none() -> None:
    assert pdf_pictures(_first_page(_digital_pdf())) == []


@pytest.mark.unit
def test_a_page_that_is_one_big_image_is_a_scan() -> None:
    assert pdf_pictures(_first_page(_scan_pdf())) is None


@pytest.mark.unit
async def test_digital_pdf_is_tagged_from_the_pdf_without_the_layout_model() -> None:
    client = FakeClient("متن.\n\n[[FIG 1]]\n")
    finder = FakeFinder([BOX_B])
    pipe = DocumentIntelligencePipeline(
        mode="page", page_models=["m1"], openrouter_client=client, picture_finder=finder
    )
    try:
        result = await pipe.process(_digital_pdf((30, 200, 270, 300)), "doc.pdf")
        assert finder.calls == 0
        assert "[[FIG 1]]" in _prompt_of(client.bodies[0])
        nodes = result.document_ast.pages[0].nodes
        assert [n.type for n in nodes].count(LayoutType.figure) == 1
        assert "[[FIG" not in result.markdown and "@picture" not in result.markdown
    finally:
        pipe.cleanup()


@pytest.mark.unit
async def test_scanned_pdf_page_uses_the_layout_model() -> None:
    finder = FakeFinder([])
    pipe = DocumentIntelligencePipeline(
        mode="page",
        page_models=["m1"],
        openrouter_client=FakeClient("متن."),
        picture_finder=finder,
    )
    try:
        await pipe.process(_scan_pdf(), "doc.pdf")
        assert finder.calls == 1
    finally:
        pipe.cleanup()


# ── a busy layout queue ──────────────────────────────────────────────────────


@pytest.mark.unit
async def test_a_page_that_would_wait_too_long_skips_layout_at_once() -> None:
    def slow(_: Image.Image) -> list[dict]:
        time.sleep(0.3)
        return []

    finder = PictureFinder(predict=slow, timeout_s=5, max_wait_s=0.1)
    page = Image.new("RGB", (100, 100), "white")
    await finder.find(page)  # one page measured: ~0.3 s a page
    first = asyncio.ensure_future(finder.find(page))
    await asyncio.sleep(0.01)
    t0 = time.monotonic()
    with pytest.raises(LayoutBusyError):
        await finder.find(page)  # would wait ~0.3 s > 0.1 s
    assert time.monotonic() - t0 < 0.05
    await first


@pytest.mark.unit
async def test_a_page_that_waited_past_the_limit_in_the_queue_is_skipped() -> None:
    def slow(_: Image.Image) -> list[dict]:
        time.sleep(0.3)
        return []

    calls = 0

    def counted(image: Image.Image) -> list[dict]:
        nonlocal calls
        calls += 1
        return slow(image)

    finder = PictureFinder(predict=counted, timeout_s=5, max_wait_s=0.1)
    page = Image.new("RGB", (100, 100), "white")
    # No page measured yet, so the estimate lets both in; the second one
    # finds the worker busy for 0.3 s and is skipped when it starts.
    results = await asyncio.gather(
        finder.find(page), finder.find(page), return_exceptions=True
    )
    assert isinstance(results[1], LayoutBusyError)
    assert calls == 1


@pytest.mark.unit
async def test_busy_skips_do_not_pause_layout() -> None:
    finder = PictureFinder(predict=lambda _: [], timeout_s=5, max_wait_s=0.5)
    finder._seconds_per_page = 1.0
    finder._in_flight = 5
    page = Image.new("RGB", (100, 100), "white")
    for _ in range(4):
        with pytest.raises(LayoutBusyError):
            await finder.find(page)
    finder._in_flight = 0
    assert await finder.find(page) == []


@pytest.mark.unit
async def test_busy_layout_is_logged_with_its_reason(caplog) -> None:
    client = FakeClient("متن ساده.")
    pipe = DocumentIntelligencePipeline(
        mode="page",
        page_models=["m1"],
        openrouter_client=client,
        picture_finder=FakeFinder([], error=LayoutBusyError("queue full")),
    )
    try:
        with caplog.at_level(logging.INFO):
            result = await pipe.process(_scan_pdf(), "doc.pdf")
        assert not result.stats.pages[0].failed
        assert any(
            "fallback=True" in r.getMessage() and "reason=busy" in r.getMessage()
            for r in caplog.records
        )
    finally:
        pipe.cleanup()


@pytest.mark.unit
@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_rotated_digital_page_boxes_match_the_rendered_page(rotation: int) -> None:
    buf = BytesIO()
    Image.new("RGB", (50, 50), (255, 0, 0)).save(buf, format="PNG")
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=400)
    page.insert_image(
        pymupdf.Rect(30, 60, 150, 160), stream=buf.getvalue(), keep_proportion=False
    )
    page.set_rotation(rotation)
    pixmap = page.get_pixmap(dpi=72)
    rendered = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    red = [
        (x, y)
        for y in range(rendered.height)
        for x in range(rendered.width)
        if rendered.getpixel((x, y)) == (255, 0, 0)
    ]
    xs, ys = [x for x, _ in red], [y for _, y in red]
    seen = (
        min(xs) / rendered.width,
        min(ys) / rendered.height,
        (max(xs) + 1) / rendered.width,
        (max(ys) + 1) / rendered.height,
    )
    [box] = pdf_pictures(page) or []
    assert (box.left, box.top, box.right, box.bottom) == pytest.approx(seen, abs=0.01)
