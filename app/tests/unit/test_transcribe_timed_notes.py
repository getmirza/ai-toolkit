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


@pytest.mark.unit
class TestTimedSourceSegments:
    async def _run(self, source: object, content: str = "x" * 20, **kw: object):
        from unittest.mock import AsyncMock, patch

        from apps.transcribe.timed_notes import timed_source_segments

        with (
            patch(
                "apps.transcribe.models.TranscribeTask.find_one",
                AsyncMock(return_value=source),
            ),
            patch(
                "apps.youtube.models.YoutubeTranscriptTask.find_one",
                AsyncMock(return_value=kw.get("youtube")),
            ),
        ):
            return await timed_source_segments(
                kw.get("prompt", "structure"),
                kw.get("meta", {"timed_source_uid": "t1"}),
                "u1",
                content,
            )

    def _source(self, user: str = "u1") -> object:
        from types import SimpleNamespace

        return SimpleNamespace(user_id=user, segments=SEGMENTS)

    async def test_same_user_similar_text_gets_segments(self) -> None:
        assert await self._run(self._source()) == SEGMENTS

    async def test_other_user_other_prompt_or_other_text_get_none(self) -> None:
        assert await self._run(self._source("u2")) is None
        assert await self._run(self._source(), prompt="summarize") is None
        assert await self._run(self._source(), meta={}) is None
        assert await self._run(self._source(), content="x" * 500) is None
        assert await self._run(None) is None

    async def test_youtube_link_gets_segments_from_its_subtitle_cues(self) -> None:
        from types import SimpleNamespace

        cues = [
            {"start_ms": 80, "end_ms": 2879, "text": "x" * 10},
            {"start_ms": 95000, "end_ms": 99000, "text": "y" * 10},
        ]
        youtube = SimpleNamespace(user_id="u1", subtitle_cues=cues)
        got = await self._run(None, youtube=youtube)
        assert got == [
            {"start": 0.08, "text": "x" * 10},
            {"start": 95.0, "text": "y" * 10},
        ]
        # Another user's link, or a text that is no longer the cues, gets none.
        other = SimpleNamespace(user_id="u2", subtitle_cues=cues)
        assert await self._run(None, youtube=other) is None
        assert await self._run(None, youtube=youtube, content="x" * 500) is None
        no_cues = SimpleNamespace(user_id="u1", subtitle_cues=None)
        assert await self._run(None, youtube=no_cues) is None


def test_outline_list_lines_get_times_and_no_marker_is_left() -> None:
    segments = [{"start": 0, "text": "a"}, {"start": 95, "text": "b"}, {"start": 3700, "text": "c"}]
    raw = "- اول ⟦1⟧\n- دوم ⟦2⟧\n- سوم ⟦3⟧"
    out = apply_times(raw, segments)
    assert out == "- اول (0:00)\n- دوم (1:35)\n- سوم (1:01:40)"
    assert "⟦" not in out
