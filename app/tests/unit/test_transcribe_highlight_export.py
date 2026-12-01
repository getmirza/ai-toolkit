"""Unit tests for the highlight video (cut of a user's video at its key moments)."""

import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from apps.transcribe import highlight_export
from apps.transcribe.audio_export import AudioExportError
from server.config import Settings

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg is not installed",
)


@pytest.mark.unit
class TestPlanClips:
    def test_each_moment_runs_a_fixed_time_with_a_short_lead(self) -> None:
        assert highlight_export.plan_clips([100.0], 600) == [(99.5, 118.0)]

    def test_a_clip_stops_at_the_next_moment_and_at_the_end(self) -> None:
        assert highlight_export.plan_clips([10, 20, 595], 600) == [
            (9.5, 19.5),
            (19.5, 38.0),
            (594.5, 600.0),
        ]

    def test_times_outside_the_video_and_duplicates_are_dropped(self) -> None:
        assert highlight_export.plan_clips([-5, 10, 10, 900], 600) == [(9.5, 28.0)]

    def test_a_clip_too_short_to_watch_is_dropped(self) -> None:
        assert highlight_export.plan_clips([599.5], 600) == []

    def test_at_most_eight_moments(self) -> None:
        times = [i * 60.0 for i in range(1, 20)]
        assert len(highlight_export.plan_clips(times, 3600)) == 8

    def test_two_clips_never_replay_the_joint(self) -> None:
        clips = highlight_export.plan_clips([10, 12, 40], 600)
        for (_, end), (start, _) in zip(clips, clips[1:], strict=False):
            assert end <= start

    def test_the_filter_makes_even_sizes_and_plain_pixels(self) -> None:
        graph = highlight_export.filter_graph([(1.0, 3.0)])
        assert "trunc(ih/2)*2" in graph
        assert "format=yuv420p" in graph

    def test_the_filter_joins_every_clip_in_order(self) -> None:
        graph = highlight_export.filter_graph([(1.0, 3.0), (5.0, 9.0)])
        assert "trim=start=1.0:end=3.0" in graph
        assert "atrim=start=5.0:end=9.0" in graph
        assert graph.endswith("[v0][a0][v1][a1]concat=n=2:v=1:a=1[v][a]")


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
            patch.object(
                highlight_export, "_fetch_media_bytes", AsyncMock()
            ) as fetch,
            pytest.raises(AudioExportError) as err,
        ):
            await highlight_export.export_highlight_clip(task, [10.0])
        assert err.value.code == "not_allowed"
        fetch.assert_not_awaited()


def _video(path: str, seconds: int, *, audio: bool = True) -> bytes:
    command = [
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
        f"testsrc=duration={seconds}:size=320x180:rate=10",
    ]  # fmt: skip
    if audio:
        command += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}"]
    command += ["-c:v", "libx264", "-pix_fmt", "yuv420p", path]
    subprocess.run(command, check=True)  # noqa: S603
    return open(path, "rb").read()  # noqa: SIM115


@pytest.mark.unit
@needs_ffmpeg
class TestCutWithFfmpeg:
    async def test_the_cut_is_a_video_as_long_as_its_clips(self, tmp_path) -> None:
        source = _video(str(tmp_path / "s.mp4"), 60)
        data, duration, clips = await highlight_export.cut(source, [10.0, 40.0])
        assert clips == 2
        assert 30 < duration < 40  # two clips of about 18 s
        out = tmp_path / "o.mp4"
        out.write_bytes(data)
        probed = subprocess.run(  # noqa: S603
            [
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "csv=p=0", str(out),
            ],  # fmt: skip
            capture_output=True,
            text=True,
            check=True,
        )
        assert abs(float(probed.stdout) - duration) < 2

    async def test_a_source_over_the_cap_and_a_missing_video_are_refused(
        self, tmp_path
    ) -> None:
        long_source = _video(str(tmp_path / "s.mp4"), 20)
        with patch.object(Settings, "highlight_clip_max_source_seconds", 5):
            with pytest.raises(AudioExportError) as err:
                await highlight_export.cut(long_source, [3.0])
            assert err.value.code == "source_too_long"
        with pytest.raises(AudioExportError) as err:
            await highlight_export.cut(long_source, [999.0])
        assert err.value.code == "no_moments"
        audio_only = tmp_path / "a.mp3"
        subprocess.run(  # noqa: S603
            [
                "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                "sine=frequency=440:duration=5", str(audio_only),
            ],  # fmt: skip
            check=True,
        )
        with pytest.raises(AudioExportError) as err:
            await highlight_export.cut(audio_only.read_bytes(), [1.0])
        assert err.value.code == "not_video"


@pytest.mark.unit
@needs_ffmpeg
async def test_an_odd_sized_source_is_cut_to_plain_playable_video(tmp_path) -> None:
    src = tmp_path / "odd.mp4"
    subprocess.run(  # noqa: S603
        [
            "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
            "testsrc=duration=30:size=426x241:rate=10",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=30",
            "-c:v", "libx264", "-pix_fmt", "yuv444p", str(src),
        ],  # fmt: skip
        check=True,
    )
    data, _, clips = await highlight_export.cut(src.read_bytes(), [5.0])
    assert clips == 1
    out = tmp_path / "o.mp4"
    out.write_bytes(data)
    probed = subprocess.run(  # noqa: S603
        [
            "ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
            "stream=pix_fmt,height", "-of", "csv=p=0", str(out),
        ],  # fmt: skip
        capture_output=True,
        text=True,
        check=True,
    )
    fields = probed.stdout.strip().split(",")
    assert "yuv420p" in fields
    assert int(next(f for f in fields if f.isdigit())) % 2 == 0
