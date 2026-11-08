"""
Layout models must be loaded once per process, not once per OCR task.

2026-11-08: a user sent a 22-photo album. Each OCR task built its own
DocumentPipeline -> LayoutDetector -> two fresh Paddle layout models
(~600 MB together), so 22 tasks needed ~13 GB against a 6 GB container
limit. The kernel killed the service three times in ten minutes and all
22 tasks ended as ``interrupted_repeatedly``.
"""

from __future__ import annotations

import sys
import types
from typing import ClassVar

import pytest
from PIL import Image

from apps.ocr.pipeline import layout_detector as ld


class _FakeResult:
    def json(self) -> dict:
        return {"res": {"boxes": []}}


class _FakeLayoutDetection:
    created: ClassVar[list[str]] = []

    def __init__(self, model_name: str, **_: object) -> None:
        type(self).created.append(model_name)

    def predict(self, _source: str) -> list[_FakeResult]:
        return [_FakeResult()]


@pytest.fixture
def fake_paddleocr(monkeypatch: pytest.MonkeyPatch) -> type[_FakeLayoutDetection]:
    _FakeLayoutDetection.created = []
    module = types.ModuleType("paddleocr")
    module.LayoutDetection = _FakeLayoutDetection  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "paddleocr", module)
    monkeypatch.setattr(ld, "_SHARED_MODELS", {}, raising=False)
    return _FakeLayoutDetection


def test_many_detectors_share_one_copy_of_each_model(
    fake_paddleocr: type[_FakeLayoutDetection],
) -> None:
    image = Image.new("RGB", (32, 32), "white")

    # One LayoutDetector per OCR task, like the 22-photo album.
    for _ in range(22):
        ld.LayoutDetector().detect(image, page_number=1)

    assert sorted(fake_paddleocr.created) == [ld.MODEL_V2, ld.MODEL_V3]
