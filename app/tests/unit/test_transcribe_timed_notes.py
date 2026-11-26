"""Section times in notes: valid markers become times, no marker survives."""

import pytest

from apps.transcribe.timed_notes import apply_times, format_time, numbered_transcript

SEGMENTS = [
    {"start": 0.0, "text": "سلام"},
    {"start": 65.4, "text": "بخش دوم"},
    {"start": 3725.0, "text": "بخش سوم"},
]


@pytest.mark.unit
class TestTimedNotes:
    def test_numbered_transcript(self) -> None:
        assert numbered_transcript(SEGMENTS) == "⟦1⟧ سلام\n⟦2⟧ بخش دوم\n⟦3⟧ بخش سوم"
        assert numbered_transcript(None) is None
        assert numbered_transcript([{"start": 1.0, "text": "  "}]) is None

    def test_format_time(self) -> None:
        assert format_time(65.4) == "1:05"
        assert format_time(3725) == "1:02:05"

    def test_valid_markers_become_times(self) -> None:
        notes = "# عنوان ⟦1⟧\n## الف ⟦2⟧\nمتن\n### ب ⟦3⟧"
        assert apply_times(notes, SEGMENTS) == (
            "# عنوان\n## الف (1:05)\nمتن\n### ب (1:02:05)"
        )

    def test_bad_markers_lose_time_and_are_removed(self) -> None:
        notes = "## الف ⟦2⟧\n## ب ⟦1⟧\n## ج ⟦99⟧\nمتن ⟦2⟧ و ⟦ x"
        result = apply_times(notes, SEGMENTS)
        assert result == "## الف (1:05)\n## ب\n## ج\nمتن  و  x"
        assert "⟦" not in result and "⟧" not in result

    def test_no_segments_only_cleans(self) -> None:
        assert apply_times("## الف ⟦2⟧", None) == "## الف"


@pytest.mark.unit
async def test_structuring_sends_numbered_lines_and_returns_times() -> None:
    from unittest.mock import AsyncMock, MagicMock, patch

    from apps.transcribe.auto_structure import maybe_structure_long_transcript
    from server.config import Settings

    task = MagicMock()
    task.uid = "tr-1"
    task.audio_duration_seconds = 3600.0
    task.is_free_fallback = False
    task.meta_data = {}
    task.segments = SEGMENTS
    run = AsyncMock(return_value={"structured_notes": "# ت\n## الف ⟦2⟧"})
    with (
        patch.object(Settings, "transcribe_auto_structure_enabled", True),
        patch("apps.transcribe.auto_structure._run_structure_prompt", run),
    ):
        extras = await maybe_structure_long_transcript(task, "متن")

    assert run.await_args.args[1].startswith("⟦1⟧ سلام")
    assert extras["structured_notes"] == "# ت\n## الف (1:05)"
