"""Unit tests for the subtitled video (a user's video with subtitles burned in)."""

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from apps.transcribe import subtitle_video_export as export
from apps.transcribe.audio_export import AudioExportError
from apps.transcribe.subtitle_export import SubtitleExport, SubtitleExportError
from utils.billing import finance

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg is not installed",
)
SRT = "1\n00:00:00,000 --> 00:00:02,500\nسلام دنیا، این یک آزمون است\n"


def _task() -> SimpleNamespace:
    return SimpleNamespace(
        uid="t1", user_id="u1", workspace_id=None, file_url="http://media:8000/f"
    )


def _black_video(path: Path, seconds: int = 3) -> Path:
    subprocess.run(  # noqa: S603
        [
            "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
            f"color=c=black:duration={seconds}:size=640x360:rate=10",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-shortest", str(path),
        ],
        check=True,
    )  # fmt: skip
    return path


def _brightest_bottom_pixel(path: Path, at: float) -> int:
    """Return the brightest grey value in the lower third of the frame at ``at``."""
    raw = subprocess.run(  # noqa: S603
        [
            "ffmpeg", "-v", "error", "-ss", str(at), "-i", str(path),
            "-frames:v", "1", "-vf", "crop=iw:ih/3:0:ih*2/3,format=gray",
            "-f", "rawvideo", "-",
        ],
        capture_output=True,
        check=True,
    ).stdout  # fmt: skip
    return max(raw)


@pytest.mark.unit
class TestPrice:
    def test_one_minute_costs_one_point_two_coins_with_a_floor_of_one(self) -> None:
        assert finance.estimate_subtitle_video_cost(10) == 12.0
        assert finance.estimate_subtitle_video_cost(1) == 1.2
        assert finance.estimate_subtitle_video_cost(0.05) == 1.0


@pytest.mark.unit
class TestFilter:
    def test_the_filter_scales_draws_the_file_and_gives_plain_pixels(self) -> None:
        filtergraph = export.build_video_filter(720, Path("/tmp/x/subtitles.srt"))
        assert filtergraph.startswith("scale=-2:'min(720,")
        assert "subtitles=/tmp/x/subtitles.srt:force_style='" in filtergraph
        assert "FontName=Vazirmatn" in filtergraph
        # Direction is taken from each line, or Persian punctuation jumps sides.
        assert "Encoding=-1" in filtergraph
        assert filtergraph.endswith("format=yuv420p")


@pytest.mark.unit
class TestRefusals:
    async def test_a_source_that_is_not_our_media_is_refused_before_any_work(
        self,
    ) -> None:
        task = SimpleNamespace(uid="t", user_id="u1", file_url="https://evil.test/v")
        with (
            patch.object(export, "export_subtitles", AsyncMock()) as lines,
            pytest.raises(AudioExportError) as err,
        ):
            await export.export_subtitle_video(task, None)
        assert err.value.code == "unsupported_source"
        lines.assert_not_awaited()

    async def test_an_unknown_language_is_refused(self) -> None:
        with (
            patch.object(export, "is_media_url", return_value=True),
            pytest.raises(AudioExportError) as err,
        ):
            await export.export_subtitle_video(_task(), "xx")
        assert err.value.code == "unsupported_language"

    async def test_no_credit_for_the_cheapest_video_means_no_translation_no_download(
        self,
    ) -> None:
        lines, fetch = AsyncMock(), AsyncMock()
        with (
            patch.object(export, "is_media_url", return_value=True),
            patch.object(export, "export_subtitles", lines),
            patch.object(export, "_fetch_to_file", fetch),
            patch.object(finance, "check_quota", AsyncMock(return_value=0.1)),
            pytest.raises(AudioExportError) as err,
        ):
            await export.export_subtitle_video(_task(), "en")
        assert err.value.code == "insufficient_quota"
        lines.assert_not_awaited()
        fetch.assert_not_awaited()

    async def test_a_task_without_timed_lines_gets_the_subtitle_code(self) -> None:
        with (
            patch.object(export, "is_media_url", return_value=True),
            patch.object(export, "_check_rate", AsyncMock()),
            patch.object(finance, "check_quota", AsyncMock(return_value=100.0)),
            patch.object(
                export,
                "export_subtitles",
                AsyncMock(side_effect=SubtitleExportError("no_timestamps")),
            ),
            pytest.raises(AudioExportError) as err,
        ):
            await export.export_subtitle_video(_task(), None)
        assert err.value.code == "no_timestamps"


@pytest.mark.unit
@needs_ffmpeg
class TestBurnWithFfmpeg:
    def _patches(self, source: Path, *, quota: float = 100.0):
        async def fetch(url: str, path: Path) -> None:
            shutil.copy(source, path)

        return (
            patch.object(export, "is_media_url", return_value=True),
            patch.object(export, "_check_rate", AsyncMock()),
            patch.object(export, "_fetch_to_file", fetch),
            patch.object(finance, "check_quota", AsyncMock(return_value=quota)),
            patch.object(
                export,
                "export_subtitles",
                AsyncMock(return_value=SubtitleExport("a.srt", SRT, "orig", 1)),
            ),
            patch.object(export, "upload_file", AsyncMock(return_value="http://m/o")),
            patch.object(export, "wait_until_readable", AsyncMock()),
        )

    async def test_the_subtitles_are_on_the_picture_and_billed_once(
        self, tmp_path
    ) -> None:
        src = _black_video(tmp_path / "s.mp4")
        meter = AsyncMock(return_value=SimpleNamespace(amount=1.0))
        seen: dict[str, Path] = {}

        async def upload(file, **kwargs):
            out = tmp_path / "out.mp4"
            out.write_bytes(file.read())
            seen["out"] = out
            return "http://m/o"

        patches = self._patches(src)
        with (
            patches[0], patches[1], patches[2], patches[3], patches[4],
            patch.object(export, "upload_file", upload),
            patches[6],
            patch.object(finance, "meter_cost", meter),
        ):  # fmt: skip
            video = await export.export_subtitle_video(_task(), None)
        assert video.url == "http://m/o" and video.usage_amount == 1.0
        assert video.filename == "subtitled_t1.orig.mp4"
        # The source is black: a bright pixel low in the frame is the text.
        assert _brightest_bottom_pixel(seen["out"], 1.0) > 200
        assert _brightest_bottom_pixel(seen["out"], 2.9) < 40  # after the cue
        args = meter.await_args
        assert args.args[:2] == ("u1", finance.estimate_subtitle_video_cost(0.05))
        assert args.kwargs["idempotency_key"].startswith("subtitle_video:t1:")

    async def test_a_file_without_picture_is_refused_and_not_charged(
        self, tmp_path
    ) -> None:
        audio = tmp_path / "a.mp3"
        subprocess.run(  # noqa: S603
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
             "sine=frequency=440:duration=2", str(audio)],
            check=True,
        )  # fmt: skip
        meter = AsyncMock()
        patches = self._patches(audio)
        with (
            patches[0], patches[1], patches[2], patches[3], patches[4],
            patches[5], patches[6],
            patch.object(finance, "meter_cost", meter),
            pytest.raises(AudioExportError) as err,
        ):  # fmt: skip
            await export.export_subtitle_video(_task(), None)
        assert err.value.code == "not_video"
        meter.assert_not_awaited()

    async def test_a_video_too_big_for_the_limit_is_refused_and_not_charged(
        self, tmp_path
    ) -> None:
        src = _black_video(tmp_path / "s.mp4")
        meter = AsyncMock()
        patches = self._patches(src)
        with (
            patches[0], patches[1], patches[2], patches[3], patches[4],
            patches[5], patches[6],
            patch.object(export.Settings, "highlight_clip_max_bytes", 100),
            patch.object(finance, "meter_cost", meter),
            pytest.raises(AudioExportError) as err,
        ):  # fmt: skip
            await export.export_subtitle_video(_task(), None)
        assert err.value.code == "too_large"
        meter.assert_not_awaited()

    async def test_a_source_over_the_cap_is_refused_before_any_encode(
        self, tmp_path
    ) -> None:
        src = _black_video(tmp_path / "s.mp4")
        meter, burn = AsyncMock(), AsyncMock()
        patches = self._patches(src)
        with (
            patches[0], patches[1], patches[2], patches[3], patches[4],
            patches[5], patches[6],
            patch.object(export, "MAX_SOURCE_SECONDS", 1),
            patch.object(export, "_burn", burn),
            patch.object(finance, "meter_cost", meter),
            pytest.raises(AudioExportError) as err,
        ):  # fmt: skip
            await export.export_subtitle_video(_task(), None)
        assert err.value.code == "source_too_long"
        burn.assert_not_awaited()
        meter.assert_not_awaited()


def _linked(**meta: object) -> SimpleNamespace:
    return SimpleNamespace(
        uid="t2", user_id="u1", workspace_id=None,
        file_url="http://media:8000/audio", meta_data=meta,
    )  # fmt: skip


@pytest.mark.unit
class TestVideoSources:
    """Where the picture comes from: our file, else the post it was taken from."""

    def test_an_uploaded_video_kept_before_the_swap_comes_first(self) -> None:
        task = _linked(video_source_url="http://media:8000/original")
        with patch.object(export, "is_media_url", lambda u: "media:8000" in u):
            found = export._video_sources(task)
        assert found == [
            ("media", "http://media:8000/original"),
            ("media", "http://media:8000/audio"),
        ]

    def test_an_x_or_instagram_post_is_a_source_and_youtube_is_not(self) -> None:
        x = "https://x.com/u/status/123"
        task = _linked(source_url=x + "?s=20", origin_url="https://youtu.be/abcdefghijk")
        with patch.object(export, "is_media_url", lambda u: "media:8000" in u):
            found = export._video_sources(task)
            reel = export._video_sources(
                _linked(origin_url="https://instagram.com/reel/AbC/")
            )
        assert found == [
            ("media", "http://media:8000/audio"),
            ("social", x + "?s=20"),
        ]
        assert ("social", "https://instagram.com/reel/AbC/") in reel

    async def test_a_link_task_burns_the_downloaded_post_not_the_sound(
        self, tmp_path
    ) -> None:
        video = _black_video(tmp_path / "post.mp4")
        sound = tmp_path / "sound.mp3"
        subprocess.run(  # noqa: S603
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
             "sine=frequency=440:duration=2", str(sound)],
            check=True,
        )  # fmt: skip

        async def fetch(url, dst):
            dst.write_bytes(sound.read_bytes())

        async def social(url, dst, **kwargs):
            dst.write_bytes(video.read_bytes())

        sources = [("media", "http://media:8000/audio"), ("social", "https://x.com/u/status/1")]
        with (
            patch.object(export, "_fetch_to_file", fetch),
            patch.object(export, "download_social_video", social),
        ):
            await export._fetch_video(sources, tmp_path / "src")
        assert await export._has_video(tmp_path / "src")

    async def test_a_post_over_the_size_cap_is_refused(self, tmp_path) -> None:
        async def social(url, dst, **kwargs):
            raise export.XMediaDownloadError("source_too_large")

        with (
            patch.object(export, "download_social_video", social),
            pytest.raises(AudioExportError) as err,
        ):
            await export._fetch_video([("social", "https://x.com/u/status/1")], tmp_path / "s")
        assert err.value.code == "source_too_large"

    async def test_a_post_that_cannot_be_fetched_is_unavailable(self, tmp_path) -> None:
        async def social(url, dst, **kwargs):
            raise export.XMediaDownloadError("social_video_unavailable")

        with (
            patch.object(export, "download_social_video", social),
            pytest.raises(AudioExportError) as err,
        ):
            await export._fetch_video([("social", "https://x.com/u/status/1")], tmp_path / "s")
        assert err.value.code == "source_unavailable"


@pytest.mark.unit
class TestRememberVideoSource:
    def _task(self, url, meta=None):
        return SimpleNamespace(file_url=url, meta_data=meta)

    def test_records_once_and_never_overwrites_on_retry(self) -> None:
        from apps.transcribe.services import _remember_video_source

        task = self._task("http://media:8000/v")
        _remember_video_source(task)
        task.file_url = "http://media:8000/audio"
        _remember_video_source(task)
        assert task.meta_data["video_source_url"] == "http://media:8000/v"

    @pytest.mark.parametrize("url", [None, "data:video/mp4;base64,AAAA", "x" * 3000])
    def test_ignores_values_that_are_not_a_short_http_url(self, url) -> None:
        from apps.transcribe.services import _remember_video_source

        task = self._task(url)
        _remember_video_source(task)
        assert task.meta_data is None


@pytest.mark.unit
class TestSocialDownload:
    async def test_a_hls_stream_over_the_cap_is_stopped_by_the_hook(self, tmp_path) -> None:
        from apps.transcribe import x_media

        class FakeYDL:
            def __init__(self, options):
                self.hook = options["progress_hooks"][0]

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def download(self, urls):
                self.hook({"downloaded_bytes": 999})

        with (
            patch("yt_dlp.YoutubeDL", FakeYDL),
            pytest.raises(x_media.XMediaDownloadError, match="source_too_large"),
        ):
            await x_media.download_social_video(
                "https://x.com/u/status/1", tmp_path / "v", cobalt_url="", max_bytes=100
            )

    async def test_a_cobalt_failure_falls_back_to_yt_dlp(self, tmp_path) -> None:
        from apps.transcribe import x_media

        calls = []
        with (
            patch.object(x_media, "_cobalt_video_to_file", AsyncMock(side_effect=x_media.XMediaDownloadError("media_not_found"))),
            patch.object(x_media, "_yt_dlp_video_to_file", lambda *a: calls.append(a) or (tmp_path / "v").write_bytes(b"x")),
        ):
            await x_media.download_social_video(
                "https://x.com/u/status/1", tmp_path / "v", cobalt_url="http://c", max_bytes=100
            )
        assert calls
