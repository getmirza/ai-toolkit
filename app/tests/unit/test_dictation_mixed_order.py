"""Preserve spoken English order inside Persian dictation."""

from types import SimpleNamespace

import pytest

from apps.dictation import services

SOURCE = (
    "سلام بچه ها لطفا اول open the file بعد save the document و در آخر "
    "send it to the team تا بتونیم کار رو امروز تموم کنیم و گزارش رو فردا بفرستیم"
)


@pytest.mark.parametrize(
    "bad",
    [
        SOURCE.replace("open the file", "file the open"),
        SOURCE.replace(
            "open the file بعد save the document", "save the document بعد open the file"
        ),
    ],
)
def test_mixed_cleanup_rejects_reordered_english(bad: str) -> None:
    task = SimpleNamespace(uid="test", result=bad, provider_meta={})
    assert services.part_failure(SOURCE, bad, {}) == services.CLEANUP_DROPPED
    assert services.output_failure(None, SOURCE, task) == services.CLEANUP_DROPPED


def test_punctuation_and_case_are_allowed() -> None:
    result = SOURCE.replace("open the file", "Open the file،") + "."
    assert services.part_failure(SOURCE, result, {}) is None
