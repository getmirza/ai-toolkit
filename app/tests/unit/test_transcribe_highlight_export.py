"""Unit tests for the highlight video (cut of a user's video at its key moments)."""

import math
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from apps.transcribe import highlight_export
from apps.transcribe.audio_export import AudioExportError
from apps.transcribe.timed_notes import apply_times
from server.config import Settings
from utils.billing import finance

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg is not installed",
)


@pytest.mark.unit
class TestPlanClips:
    def test_a_moment_runs_from_its_start_to_its_end_with_a_little_room(self) -> None:
        assert highlight_export.plan_clips([(100.0, 130.0)], 600) == [(99.6, 130.4)]

    def test_the_length_comes_from_the_moment_not_from_a_rule(self) -> None:
        short = highlight_export.plan_clips([(100.0, 106.0)], 600)
        long = highlight_export.plan_clips([(100.0, 160.0)], 600)
        assert short[0][1] - short[0][0] < 8
        assert long[0][1] - long[0][0] > 60

    def test_clips_that_touch_are_one_clip(self) -> None:
        assert highlight_export.plan_clips([(10.0, 30.0), (30.1, 50.0)], 600) == [
            (9.6, 50.4)
        ]

    def test_a_moment_without_an_end_gets_a_fallback_span(self) -> None:
        (start, end), = highlight_export.plan_clips([(10.0, None)], 600)
        assert 15 < end - start < 25

    def test_moments_outside_the_video_and_bad_numbers_are_dropped(self) -> None:
        moments = [(-5.0, 9.0), (900.0, 910.0), (math.nan, 5.0), (10.0, math.nan)]
        clips = highlight_export.plan_clips(moments, 600)
        assert len(clips) == 1 and clips[0][0] == 9.6

    def test_a_clip_too_short_to_watch_is_dropped(self) -> None:
        assert highlight_export.plan_clips([(10.0, 10.5)], 600) == []

    def test_the_end_never_passes_the_video(self) -> None:
        assert highlight_export.plan_clips([(590.0, 700.0)], 600)[0][1] == 600

    def test_an_over_long_reel_loses_its_longest_clips_not_its_ending(self) -> None:
        moments = [(i * 400.0, i * 400.0 + 100.0) for i in range(1, 11)]
        moments[2] = (800.0, 920.0)  # the longest
        limit = 700.0
        with patch.object(highlight_export, "max_reel_seconds", lambda: limit):
            clips = highlight_export.plan_clips(moments, 5000)
        assert sum(e - s for s, e in clips) <= limit
        assert clips[-1][0] > 3900  # the last moment is still there
        assert not any(s < 801 < e for s, e in clips)  # the longest is gone

    def test_touching_moments_never_become_one_endless_clip(self) -> None:
        clips = highlight_export.plan_clips([(0.0, 400.0), (400.1, 800.0)], 2000)
        assert all(e - s <= highlight_export.MAX_JOINED_CLIP_SECONDS + 1 for s, e in clips)

    def test_a_long_clip_dropped_for_size_never_leaves_a_sliver(self) -> None:
        clips = highlight_export.plan_clips(
            [(0.0, 1000.0), (1500.0, 1503.0)], 3000
        )
        assert sum(e - s for s, e in clips) > 100

    def test_the_bit_rate_follows_the_length_so_the_reel_always_fits(self) -> None:
        for seconds in (60, 300, 900):
            height, kbps = highlight_export.choose_encoding(seconds)
            size = (kbps + highlight_export.AUDIO_KBPS) * 1000 / 8 * seconds
            assert size <= Settings.highlight_clip_max_bytes
        assert highlight_export.choose_encoding(60)[1] == 1500
        with patch.object(Settings, "highlight_clip_max_bytes", 300 * 1024 * 1024):
            assert highlight_export.choose_encoding(4000)[0] == 480
        assert highlight_export.choose_encoding(120)[0] == 720

    def test_the_longest_reel_comes_from_the_size_limit_and_still_fits(self) -> None:
        longest = highlight_export.max_reel_seconds()
        assert longest > Settings.highlight_clip_max_source_seconds  # never the limit
        kbps = highlight_export.choose_encoding(longest)[1]
        size = (kbps + highlight_export.AUDIO_KBPS) * 1000 / 8 * longest
        assert size <= Settings.highlight_clip_max_bytes

    def test_a_single_moment_is_never_longer_than_the_safety_cap(self) -> None:
        (start, end), = highlight_export.plan_clips([(10.0, 5000.0)], 6000)
        assert end - start <= highlight_export.MAX_CLIP_SECONDS + 1

    def test_request_numbers_are_cleaned(self) -> None:
        items = [
            {"start": 5, "end": 9},
            {"start": 5, "end": None},
            {"start": math.inf, "end": 3},
            {"start": "x"},
        ]
        assert highlight_export.moments_from_request(items) == [
            (5.0, 9.0),
            (5.0, None),
        ]


@pytest.mark.unit
class TestMomentTextHasSpans:
    SEGMENTS = [
        {"start": 0.0, "end": 5.0, "text": "a"},
        {"start": 10.0, "end": 14.0, "text": "b"},
        {"start": 20.0, "end": 31.0, "text": "c"},
        {"start": 40.0, "text": "d"},
    ]

    def test_two_markers_become_a_span_ending_where_the_last_line_ends(self) -> None:
        out = apply_times("- نکته ⟦2⟧⟦3⟧", self.SEGMENTS, spans=True)
        assert out == "- نکته (0:10 – 0:31)"

    def test_one_marker_stays_a_single_time(self) -> None:
        assert apply_times("- نکته ⟦2⟧", self.SEGMENTS, spans=True) == "- نکته (0:10)"

    def test_the_last_line_without_an_end_gets_a_few_seconds(self) -> None:
        assert apply_times("- نکته ⟦4⟧⟦4⟧", self.SEGMENTS, spans=True) == "- نکته (0:40 – 0:43)"

    def test_other_prompts_keep_one_time_per_line(self) -> None:
        notes = "## عنوان ⟦2⟧ ⟦4⟧\n## بعدی ⟦3⟧"
        assert apply_times(notes, self.SEGMENTS) == "## عنوان (0:10)\n## بعدی (0:20)"

    def test_an_end_marker_is_never_taken_as_the_next_start(self) -> None:
        text = "- الف ⟦1⟧⟦3⟧\n- ب ⟦2⟧⟦4⟧"
        out = apply_times(text, self.SEGMENTS, spans=True)
        assert out == "- الف (0:00 – 0:31)\n- ب"

    def test_an_end_before_the_start_is_not_a_span(self) -> None:
        assert apply_times("- نکته ⟦3⟧⟦1⟧", self.SEGMENTS, spans=True) == "- نکته (0:20)"


@pytest.mark.unit
class TestPrice:
    def test_the_floor_is_one_coin(self) -> None:
        assert finance.estimate_highlight_clip_cost(0.5) == 1.0
        assert finance.estimate_highlight_clip_cost(10) == 1.0

    def test_a_long_video_costs_a_tenth_of_a_coin_a_minute(self) -> None:
        assert finance.estimate_highlight_clip_cost(60) == 6.0


@pytest.mark.unit
class TestAllowList:
    def test_only_listed_users_or_everyone(self) -> None:
        with patch.object(Settings, "highlight_clip_users", "u1, u2"):
            assert highlight_export.is_allowed("u1")
            assert not highlight_export.is_allowed("u3")
            assert not highlight_export.is_allowed(None)
        with patch.object(Settings, "highlight_clip_users", "*"):
            assert highlight_export.is_allowed("anyone")
        with patch.object(Settings, "highlight_clip_users", ""):
            assert not highlight_export.is_allowed("u1")

    async def test_a_user_not_listed_is_refused_before_any_work(self) -> None:
        task = SimpleNamespace(uid="t", user_id="u9", file_url="http://media:8000/f")
        with (
            patch.object(Settings, "highlight_clip_users", "u1"),
            patch.object(highlight_export, "_fetch_to_file", AsyncMock()) as fetch,
            pytest.raises(AudioExportError) as err,
        ):
            await highlight_export.export_highlight_clip(task, [(10.0, 20.0)])
        assert err.value.code == "not_allowed"
        fetch.assert_not_awaited()


def _video(path: Path, seconds: int, *, audio: bool = True, size: str = "320x180",
           pix: str = "yuv420p") -> Path:
    command = [
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
        f"testsrc=duration={seconds}:size={size}:rate=10",
    ]  # fmt: skip
    if audio:
        command += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}"]
    command += ["-c:v", "libx264", "-pix_fmt", pix, str(path)]
    subprocess.run(command, check=True)  # noqa: S603
    return path


def _probe(path: Path, entries: str) -> list[str]:
    out = subprocess.run(  # noqa: S603
        ["ffprobe", "-v", "error", "-show_entries", entries, "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip().replace("\n", ",").split(",")


@pytest.mark.unit
@needs_ffmpeg
class TestCutWithFfmpeg:
    async def test_the_reel_is_as_long_as_its_clips_and_plays_anywhere(
        self, tmp_path
    ) -> None:
        src = _video(tmp_path / "s.mp4", 120)
        dst = tmp_path / "o.mp4"
        clips = highlight_export.plan_clips([(10.0, 25.0), (60.0, 100.0)], 120)
        await highlight_export._cut_file(src, clips, dst)
        length = float(_probe(dst, "format=duration")[0])
        expected = sum(e - s for s, e in clips)
        assert abs(length - expected) < 1.5
        assert "yuv420p" in _probe(dst, "stream=pix_fmt")

    async def test_an_odd_sized_source_becomes_plain_even_video(self, tmp_path) -> None:
        src = _video(tmp_path / "odd.mp4", 30, size="426x241", pix="yuv444p")
        dst = tmp_path / "o.mp4"
        await highlight_export._cut_file(src, [(5.0, 15.0)], dst)
        fields = _probe(dst, "stream=pix_fmt,height")
        assert "yuv420p" in fields
        assert int(next(f for f in fields if f.isdigit())) % 2 == 0

    async def test_a_video_without_sound_is_cut_too(self, tmp_path) -> None:
        src = _video(tmp_path / "mute.mp4", 30, audio=False)
        dst = tmp_path / "o.mp4"
        await highlight_export._cut_file(src, [(5.0, 15.0)], dst)
        assert dst.stat().st_size > 0

    async def test_audio_only_is_refused(self, tmp_path) -> None:
        audio = tmp_path / "a.mp3"
        subprocess.run(  # noqa: S603
            [
                "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                "sine=frequency=440:duration=5", str(audio),
            ],  # fmt: skip
            check=True,
        )
        assert not await highlight_export._has_video(audio)


def _task() -> SimpleNamespace:
    return SimpleNamespace(
        uid="t1", user_id="u1", workspace_id=None, file_url="http://media:8000/f/1"
    )


@pytest.mark.unit
@needs_ffmpeg
class TestExport:
    def _patches(self, source: Path, *, quota: float = 100.0):
        async def fetch(url: str, path: Path) -> None:
            shutil.copy(source, path)

        return (
            patch.object(Settings, "highlight_clip_users", "u1"),
            patch.object(highlight_export, "is_media_url", return_value=True),
            patch.object(highlight_export, "_check_rate", AsyncMock()),
            patch.object(highlight_export, "_fetch_to_file", fetch),
            patch.object(finance, "check_quota", AsyncMock(return_value=quota)),
            patch.object(
                highlight_export, "upload_file", AsyncMock(return_value="http://m/o")
            ),
            patch.object(highlight_export, "wait_until_readable", AsyncMock()),
        )

    async def test_the_cut_is_billed_once_by_source_minutes(self, tmp_path) -> None:
        src = _video(tmp_path / "s.mp4", 90)
        meter = AsyncMock(return_value=SimpleNamespace(amount=1.0))
        patches = self._patches(src)
        with (
            patches[0], patches[1], patches[2], patches[3], patches[4],
            patches[5], patches[6],
            patch.object(finance, "meter_cost", meter),
        ):  # fmt: skip
            clip = await highlight_export.export_highlight_clip(
                _task(), [(10.0, 25.0), (50.0, 70.0)]
            )
        assert clip.clips == 2 and clip.usage_amount == 1.0
        assert clip.url == "http://m/o"
        args = meter.await_args
        assert args.args[:2] == ("u1", finance.estimate_highlight_clip_cost(1.5))
        assert args.kwargs["idempotency_key"].startswith("highlight_clip:t1:")

    async def test_the_reel_goes_to_storage_from_disk_not_from_memory(
        self, tmp_path
    ) -> None:
        src = _video(tmp_path / "s.mp4", 60)
        seen: dict[str, object] = {}

        async def upload(file, **kwargs):
            seen["type"] = type(file).__name__
            seen["head"] = file.read(12)
            return "http://m/o"

        patches = self._patches(src)
        with (
            patches[0], patches[1], patches[2], patches[3], patches[4],
            patch.object(highlight_export, "upload_file", upload),
            patches[6],
            patch.object(finance, "meter_cost", AsyncMock(return_value=None)),
        ):  # fmt: skip
            clip = await highlight_export.export_highlight_clip(_task(), [(10.0, 25.0)])
        assert seen["type"] == "BufferedReader"
        assert b"ftyp" in seen["head"]
        assert clip.size_bytes > 0

    async def test_no_credit_for_the_cheapest_cut_means_no_download(self) -> None:
        fetch = AsyncMock()
        with (
            patch.object(Settings, "highlight_clip_users", "u1"),
            patch.object(highlight_export, "is_media_url", return_value=True),
            patch.object(highlight_export, "_fetch_to_file", fetch),
            patch.object(finance, "check_quota", AsyncMock(return_value=0.1)),
            pytest.raises(AudioExportError) as err,
        ):
            await highlight_export.export_highlight_clip(_task(), [(10.0, 25.0)])
        assert err.value.code == "insufficient_quota"
        fetch.assert_not_awaited()

    async def test_a_user_without_credit_gets_no_cut_and_no_charge(
        self, tmp_path
    ) -> None:
        src = _video(tmp_path / "s.mp4", 60)
        meter = AsyncMock()
        patches = self._patches(src, quota=0.5)
        with (
            patches[0], patches[1], patches[2], patches[3], patches[4],
            patches[5], patches[6],
            patch.object(finance, "meter_cost", meter),
            patch.object(highlight_export, "_cut_file", AsyncMock()) as cut,
            pytest.raises(AudioExportError) as err,
        ):  # fmt: skip
            await highlight_export.export_highlight_clip(_task(), [(10.0, 25.0)])
        assert err.value.code == "insufficient_quota"
        cut.assert_not_awaited()
        meter.assert_not_awaited()

    async def test_a_source_over_the_cap_is_refused_before_pricing(
        self, tmp_path
    ) -> None:
        src = _video(tmp_path / "s.mp4", 20)
        patches = self._patches(src)
        with (
            patches[0], patches[1], patches[2], patches[3], patches[4],
            patches[5], patches[6],
            patch.object(Settings, "highlight_clip_max_source_seconds", 5),
            pytest.raises(AudioExportError) as err,
        ):  # fmt: skip
            await highlight_export.export_highlight_clip(_task(), [(3.0, 4.0)])
        assert err.value.code == "source_too_long"

    async def test_moments_outside_the_video_make_no_reel(self, tmp_path) -> None:
        src = _video(tmp_path / "s.mp4", 20)
        patches = self._patches(src)
        with (
            patches[0], patches[1], patches[2], patches[3], patches[4],
            patches[5], patches[6],
            pytest.raises(AudioExportError) as err,
        ):  # fmt: skip
            await highlight_export.export_highlight_clip(_task(), [(999.0, 1000.0)])
        assert err.value.code == "no_moments"


@pytest.mark.unit
class TestReelOffsets:
    def test_each_moment_starts_where_its_clip_sits_in_the_reel(self) -> None:
        moments = [(10.0, 20.0), (100.0, 130.0), (500.0, 510.0)]
        clips = highlight_export.plan_clips(moments, 600)
        offsets = highlight_export.reel_offsets(moments, clips)
        assert offsets[0] == 0.4  # clip starts 0.4 s before the moment
        assert offsets[1] == pytest.approx(10.8 + 0.4, abs=0.2)
        assert offsets[2] > offsets[1]

    def test_a_dropped_moment_has_no_offset(self) -> None:
        moments = [(10.0, 20.0), (900.0, 910.0)]
        clips = highlight_export.plan_clips(moments, 600)
        assert highlight_export.reel_offsets(moments, clips)[1] is None
