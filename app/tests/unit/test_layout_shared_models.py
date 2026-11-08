"""
Layout models must be loaded once per process, not once per OCR task.

2026-11-08 (AI-TOOLKIT-19): a user sent 22 photos at once. Each OCR task
built its own LayoutDetector, which loaded its own copy of both PP-DocLayout
models -- ~44 model copies -- and the container ran out of memory, was
killed, resumed all 22 tasks and was killed again until the restart guard
ended every task with ``interrupted_repeatedly``.
"""

import asyncio
import sys
import threading
import time
import types
from unittest.mock import MagicMock

import pytest
from PIL import Image

from apps.ocr.document_intelligence import layout
from apps.ocr.document_intelligence.layout import LayoutDetector
from apps.ocr.document_intelligence.pipeline import DocumentIntelligencePipeline


@pytest.fixture
def fake_paddleocr(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Stand in for paddleocr.LayoutDetection and start with an empty cache."""
    constructor = MagicMock(name="LayoutDetection")
    module = types.ModuleType("paddleocr")
    module.LayoutDetection = constructor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "paddleocr", module)
    monkeypatch.setattr(layout, "_SHARED_MODELS", {}, raising=False)
    return constructor


def test_detectors_share_one_copy_of_each_model(fake_paddleocr: MagicMock) -> None:
    detectors = [LayoutDetector() for _ in range(22)]
    try:
        for detector in detectors:
            for name in layout.MODEL_NAMES:
                detector._get_model(name)
    finally:
        for detector in detectors:
            detector.cleanup()

    loaded = sorted(call.kwargs["model_name"] for call in fake_paddleocr.call_args_list)
    assert loaded == sorted(layout.MODEL_NAMES)


def test_concurrent_first_use_loads_each_model_once(
    fake_paddleocr: MagicMock,
) -> None:
    def slow_load(**_kwargs: object) -> MagicMock:
        time.sleep(0.05)  # widen the race window between threads
        return MagicMock()

    fake_paddleocr.side_effect = slow_load
    detectors = [LayoutDetector() for _ in range(8)]
    threads = [
        threading.Thread(target=d._get_model, args=(layout.MODEL_NAMES[0],))
        for d in detectors
    ]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        for detector in detectors:
            detector.cleanup()

    assert fake_paddleocr.call_count == 1


async def test_layout_detection_takes_turns_across_documents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The shared model is not thread-safe, so two tasks must not run it at once."""
    running = 0
    peak = 0
    guard = threading.Lock()

    def fake_detect(_self: LayoutDetector, _image: Image.Image, _page: object) -> list:
        nonlocal running, peak
        with guard:
            running += 1
            peak = max(peak, running)
        time.sleep(0.05)
        with guard:
            running -= 1
        return []

    monkeypatch.setattr(LayoutDetector, "detect", fake_detect)
    pipelines = [DocumentIntelligencePipeline(dpi=100) for _ in range(4)]
    page = MagicMock(image=Image.new("RGB", (10, 10)))
    try:
        await asyncio.gather(*(p._detect_layout(page) for p in pipelines))
    finally:
        for p in pipelines:
            p.cleanup()

    assert peak == 1
