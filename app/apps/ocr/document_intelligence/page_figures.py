"""
Page mode pictures: found by a layout model, labelled on the page image.

The page model used to place pictures itself, writing "@picture: box" lines
and the running header and footer. Those instructions cost transcription
quality: on the 33-page OCR bench (2026-12) the plain transcription prompt
(prompts/page.prompt) had a character error of 0.088 against 0.169 for the
prompt with markers. So pictures now come from a layout model
(PP-DocLayoutV4): each picture gets a red frame and a "[[FIG n]]" tag on the
copy of the page sent to the model, and prompts/page_figures.prompt asks the
model to write the label at the picture's place. The picture stays visible,
so text inside a screenshot is still read (covering pictures with gray boxes
lost that text). Measured: error 0.085 and 8 of 8 labels placed.

Each label line then becomes the "@picture:" marker page_markers.py already
understands, with the layout model's box, so cropping and Word output are
unchanged. Layout is an aid, never a requirement: on any error or timeout the
page is read with the plain prompt and simply has no pictures.
"""

from __future__ import annotations

import asyncio
import logging
import re
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

from .page_markers import PictureBox

logger = logging.getLogger(__name__)

LAYOUT_MODEL = "PP-DocLayoutV4"
# Layout labels that are pictures; score and size limits as measured.
PICTURE_LABELS = frozenset({"image", "chart", "header_image", "footer_image", "seal"})
MIN_SCORE = 0.5
MIN_AREA = 0.01  # share of the page
# A box this much inside a bigger picture is part of it (a chart in a photo).
MAX_NESTED = 0.8
# A PDF picture covering more of the page than this is a scan or a background.
MAX_PAGE_COVER = 0.8

_RED = (255, 0, 0)
# Tag size as measured: a 36 px label and a 4 px frame on a 2339 px tall page.
_LABEL_SHARE = 36 / 2339
_FRAME_SHARE = 4 / 2339

# "[[FIG 1]]", also written "[FIG 1]".
_TAG = r"\[\[?\s*FIG\s*(\d+)\s*\]\]?"
_TAG_RE = re.compile(_TAG, re.IGNORECASE)
# A label at the start of a line, maybe after a heading, bullet or number
# mark, maybe in emphasis, maybe followed by text.
_LEADING_TAG_RE = re.compile(
    r"^\s*(#{1,6}\s+|[-*+]\s+|\d+[.)]\s+|>\s*)?[\s*_]*" + _TAG + r"[\s*_]*(.*)$",
    re.IGNORECASE,
)

# One layout result box: {"label", "score", "coordinate": [x0, y0, x1, y1]}.
RawBox = dict
Predict = Callable[[Image.Image], list[RawBox]]


def tag(number: int) -> str:
    """Return the label drawn on picture ``number`` (1-based)."""
    return f"[[FIG {number}]]"


def pick_pictures(raw: Sequence[RawBox], width: int, height: int) -> list[PictureBox]:
    """
    Keep confident, not tiny picture boxes, as page fractions.

    Numbered top to bottom, then right to left (the order a Persian reader
    meets them), so "[[FIG 1]]" is the first picture on the page.
    """
    picked: list[tuple[float, float, PictureBox]] = []
    for box in raw:
        if box.get("label") not in PICTURE_LABELS or float(box["score"]) < MIN_SCORE:
            continue
        x0, y0, x1, y1 = (float(v) for v in box["coordinate"][:4])
        if (x1 - x0) * (y1 - y0) <= MIN_AREA * width * height:
            continue
        picture = PictureBox(
            left=max(0.0, x0 / width),
            top=max(0.0, y0 / height),
            right=min(1.0, x1 / width),
            bottom=min(1.0, y1 / height),
        )
        picked.append((y0, -x1, picture))
    picked = [p for p in picked if not _nested(p[2], [q[2] for q in picked])]
    picked.sort(key=lambda item: (item[0], item[1]))
    return [picture for _, _, picture in picked]


def _area(box: PictureBox) -> float:
    return max(0.0, box.right - box.left) * max(0.0, box.bottom - box.top)


def _nested(box: PictureBox, others: Sequence[PictureBox]) -> bool:
    """Tell whether ``box`` lies mostly inside a bigger box of ``others``."""
    for other in others:
        if other is box or _area(other) <= _area(box):
            continue
        inside = PictureBox(
            left=max(box.left, other.left),
            top=max(box.top, other.top),
            right=min(box.right, other.right),
            bottom=min(box.bottom, other.bottom),
        )
        if _area(inside) > MAX_NESTED * _area(box):
            return True
    return False


def pdf_pictures(page: pymupdf.Page) -> list[PictureBox] | None:
    """
    Return a digital PDF page's pictures from the PDF itself; None for a scan.

    The pictures a PDF embeds are exact and cost no model. A page with one
    picture over MAX_PAGE_COVER of it is a scan (or a full-page background):
    None, so the caller asks the layout model instead. Drawings made of
    vector lines (most charts in Word files) are not pictures here.
    """
    area = page.rect
    raw: list[RawBox] = []
    for info in page.get_image_info():
        box = (pymupdf.Rect(info["bbox"]) * page.rotation_matrix) & area
        if box.is_empty:
            continue
        if box.width * box.height > MAX_PAGE_COVER * area.width * area.height:
            return None
        raw.append({
            "label": "image",
            "score": 1.0,
            "coordinate": [
                box.x0 - area.x0,
                box.y0 - area.y0,
                box.x1 - area.x0,
                box.y1 - area.y0,
            ],
        })
    return pick_pictures(raw, area.width, area.height)


def draw_tags(
    image: Image.Image, pictures: Sequence[PictureBox], max_side: int | None = None
) -> Image.Image:
    """Return a copy of the page with each picture framed and labelled."""
    page = image.convert("RGB")  # always a new image; the original stays clean
    if max_side and max(page.size) > max_side:
        page.thumbnail((max_side, max_side))
    width, height = page.size
    side = max(width, height)
    font = ImageFont.load_default(size=max(12, round(side * _LABEL_SHARE)))
    frame = max(2, round(side * _FRAME_SHARE))
    pad_x, pad_y = frame * 2, frame
    draw = ImageDraw.Draw(page)
    for number, box in enumerate(pictures, 1):
        x0, y0 = box.left * width, box.top * height
        x1, y1 = box.right * width, box.bottom * height
        label = tag(number)
        _, _, text_w, text_h = draw.textbbox((0, 0), label, font=font)
        draw.rectangle([x0, y0, x1, y1], outline=_RED, width=frame)
        draw.rectangle(
            [x0, y0, x0 + text_w + 2 * pad_x, y0 + text_h + 3 * pad_y], fill=_RED
        )
        draw.text((x0 + pad_x, y0 + pad_y), label, fill=(255, 255, 255), font=font)
    return page


def _marker(box: PictureBox) -> str:
    ymin, xmin, ymax, xmax = (
        round(v * 1000) for v in (box.top, box.left, box.bottom, box.right)
    )
    return f"@picture: {ymin},{xmin},{ymax},{xmax}"


@dataclass
class TaggedPage:
    """A transcription with its picture labels turned into picture markers."""

    markdown: str
    placed: int = 0  # labels the model wrote at a picture's place
    missing: int = 0  # pictures whose label was left out (appended at the end)
    unknown: int = 0  # labels with no such picture (dropped)


def tags_to_markers(text: str, pictures: Sequence[PictureBox]) -> TaggedPage:
    """
    Replace "[[FIG n]]" labels with "@picture:" marker lines.

    A label that starts a line becomes the marker of picture n (the first time
    only). A label inside other text (a table cell, a sentence) cannot hold a
    picture there and is removed. Labels with no such picture are removed.
    Pictures whose label was not placed are appended at the end of the page,
    so no detected picture is lost.
    """
    result = TaggedPage(markdown="")
    placed: set[int] = set()

    def _known(number: int) -> bool:
        if 1 <= number <= len(pictures):
            return True
        result.unknown += 1
        return False

    def _drop(match: re.Match[str]) -> str:
        _known(int(match.group(1)))
        return ""

    lines: list[str] = []
    for line in text.split("\n"):
        leading = _LEADING_TAG_RE.match(line)
        if leading:
            mark, number = leading.group(1) or "", int(leading.group(2))
            if _known(number) and number not in placed:
                placed.add(number)
                lines.append(_marker(pictures[number - 1]))
            rest = _TAG_RE.sub(_drop, leading.group(3)).strip()
            if rest:  # a heading or bullet with no text left is dropped
                lines.append(mark + rest)
            continue
        lines.append(_TAG_RE.sub(_drop, line))
    missing = [box for n, box in enumerate(pictures, 1) if n not in placed]
    markdown = "\n".join(lines).rstrip()
    if missing:
        markdown += "\n\n" + "\n".join(_marker(box) for box in missing)
    result.markdown = markdown
    result.placed = len(placed)
    result.missing = len(missing)
    return result


# ── the layout model ─────────────────────────────────────────────────────────

# The PaddleX predictor is not safe for concurrent calls on one instance (see
# pipeline._detect_layout), so each worker thread loads its own model.
_local = threading.local()


def _load_model() -> object:
    """Load this thread's PP-DocLayoutV4 (baked into the image; see Dockerfile)."""
    model = getattr(_local, "model", None)
    if model is None:
        from paddleocr import LayoutDetection

        from server.config import Settings

        model = LayoutDetection(
            model_name=LAYOUT_MODEL,
            enable_mkldnn=False,
            cpu_threads=Settings.ocr_page_layout_threads,
        )
        _local.model = model
    return model


def _predict_with_model(image: Image.Image) -> list[RawBox]:
    """Run PP-DocLayoutV4 on one page image."""
    model = _load_model()
    bgr = np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])
    result = next(iter(model.predict(bgr, batch_size=1)), None)  # type: ignore[attr-defined]
    if result is None:
        return []
    payload = result.json
    if callable(payload):
        payload = payload()
    return list(payload["res"]["boxes"])


class FindsPictures(Protocol):
    """What the pipeline needs from a picture finder."""

    async def find(self, image: Image.Image) -> list[PictureBox]:
        """Return the page's pictures; raise on failure or timeout."""
        ...


class LayoutPausedError(RuntimeError):
    """The layout model failed again and again and is paused for a while."""


class LayoutBusyError(RuntimeError):
    """The page would wait too long behind other pages for the layout model."""


class PictureFinder:
    """
    Find a page's pictures off the event loop, within a time limit.

    ``workers`` pages are read side by side, each worker with its own model.
    After ``max_failures`` model errors in a row the finder pauses for
    ``pause_s``: pages are read without pictures at once instead of calling
    a broken model again. Timeouts do not count: a page that waited too long
    behind others means load, not a broken model (counting them paused layout
    on a cold start and 53 of 60 pages lost their pictures).

    A page that would wait more than ``max_wait_s`` behind other pages skips
    layout: at once when the measured time per page says so, else when a
    worker picks it up too late. Measured 2026-12-10: three 20-page scans at
    once left most pages waiting the full time limit for nothing.
    """

    def __init__(
        self,
        predict: Predict | None = None,
        timeout_s: float = 20.0,
        workers: int = 1,
        max_side: int | None = None,
        max_failures: int = 3,
        pause_s: float = 600.0,
        max_wait_s: float | None = None,
    ) -> None:
        """Keep the predictor (PP-DocLayoutV4 by default) and the limits."""
        self._predict = predict or _predict_with_model
        self.timeout_s = timeout_s
        self.max_side = max_side
        self.max_failures = max_failures
        self.pause_s = pause_s
        self.max_wait_s = timeout_s if max_wait_s is None else max_wait_s
        self.workers = max(1, workers)
        self._failures = 0
        self._paused_until = 0.0
        self._in_flight = 0  # pages queued or being read
        self._seconds_per_page: float | None = None  # measured, smoothed
        self._executor = ThreadPoolExecutor(
            max_workers=self.workers, thread_name_prefix="ocr-page-layout"
        )

    async def find(self, image: Image.Image) -> list[PictureBox]:
        """Return the page's pictures; raise on error, timeout or pause."""
        now = time.monotonic()
        if now < self._paused_until:
            error = LayoutPausedError("layout paused after repeated failures")
            raise error
        if self._expected_wait() > self.max_wait_s:
            error = LayoutBusyError("layout queue would take too long")
            raise error
        loop = asyncio.get_running_loop()
        self._in_flight += 1
        try:
            work = loop.run_in_executor(
                self._executor,
                self._run,
                image,
                now + min(self.max_wait_s, self.timeout_s),
            )
            pictures = await asyncio.wait_for(work, self.timeout_s)
        except (TimeoutError, LayoutBusyError):
            raise
        except Exception:
            self._failed()
            raise
        finally:
            self._in_flight -= 1
        self._failures = 0
        return pictures

    def _expected_wait(self) -> float:
        """Seconds a new page would wait for a free worker, as measured so far."""
        ahead = self._in_flight - self.workers + 1
        if ahead <= 0 or self._seconds_per_page is None:
            return 0.0
        return ahead / self.workers * self._seconds_per_page

    def warm_up(self, count: int) -> None:
        """Start loading the model in ``count`` workers; a failure only logs."""
        for _ in range(count):
            self._executor.submit(_load_model).add_done_callback(_log_load_failure)

    def _failed(self) -> None:
        self._failures += 1
        if self._failures >= self.max_failures:
            self._failures = 0
            self._paused_until = time.monotonic() + self.pause_s
            logger.warning(
                "ocr.page_figures breaker open: layout paused for %ds after %d "
                "failures in a row",
                round(self.pause_s),
                self.max_failures,
            )

    def _run(self, image: Image.Image, start_by: float) -> list[PictureBox]:
        # A page that waited too long behind others is read without layout.
        started = time.monotonic()
        if started > start_by:
            error = LayoutBusyError("page waited past the layout wait limit")
            raise error
        try:
            return self._read(image)
        finally:
            took = time.monotonic() - started
            last = self._seconds_per_page
            self._seconds_per_page = took if last is None else 0.7 * last + 0.3 * took

    def _read(self, image: Image.Image) -> list[PictureBox]:
        page = image
        if self.max_side and max(image.size) > self.max_side:
            # Boxes are page fractions, so a smaller copy gives the same crops.
            page = image.convert("RGB")
            page.thumbnail((self.max_side, self.max_side))
        return pick_pictures(self._predict(page), page.width, page.height)


_shared: PictureFinder | None = None


def shared_finder() -> PictureFinder:
    """Return the process-wide finder with the configured limits."""
    global _shared
    if _shared is None:
        from server.config import Settings

        _shared = PictureFinder(
            timeout_s=Settings.ocr_page_layout_timeout_s,
            workers=Settings.ocr_page_layout_workers,
            max_side=Settings.ocr_page_layout_max_side,
            max_wait_s=Settings.ocr_page_layout_max_wait_s,
        )
        # Start loading now, so the first pages wait less of their time limit.
        _shared.warm_up(Settings.ocr_page_layout_workers)
    return _shared


def _log_load_failure(future: Future[object]) -> None:
    error = future.exception()
    if error is not None:
        logger.warning(
            "ocr.page_figures layout model preload failed error=%s",
            type(error).__name__,
        )


async def preload_layout() -> None:  # ruff: ignore[unused-async] -- startup hooks are async
    """
    Start loading the layout model at service start, without waiting for it.

    The first pages after a deploy then find it ready. A failure only logs;
    pages fall back to the plain prompt as on any layout failure.
    """
    from server.config import Settings

    if Settings.ocr_di_mode in ("page", "native") and Settings.ocr_page_figures:
        try:
            shared_finder()
        except Exception as exc:
            logger.warning(
                "ocr.page_figures layout preload failed error=%s", type(exc).__name__
            )
