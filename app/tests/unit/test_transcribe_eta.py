"""Unit tests for transcription time estimates."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from apps.transcribe import eta
from apps.transcribe.eta import Estimate

NOW = datetime(2026, 10, 16, 12, 0, tzinfo=UTC)


@pytest.mark.unit
class TestEstimate:
    """Calibrated on 391 completed tasks (2026-09..10), see eta.py."""

    def test_short_file_is_a_few_seconds(self) -> None:
        result = eta.estimate(duration_s=20)

        assert 5 <= result.seconds <= 10
        assert result.low <= result.seconds <= result.high
        assert result.basis == "duration"

    @pytest.mark.parametrize(
        ("duration_s", "p50", "p90"),
        [(60, 8, 11), (300, 13, 22), (1200, 81, 131), (3000, 167, 277)],
    )
    def test_covers_observed_wall_times(
        self, duration_s: float, p50: int, p90: int
    ) -> None:
        """The range must contain the measured median and sit near the p90."""
        result = eta.estimate(duration_s=duration_s)

        assert result.low <= p50 <= result.high
        assert result.seconds >= p50
        assert result.high >= p90 * 0.9

    def test_longer_audio_never_estimates_shorter(self) -> None:
        values = [eta.estimate(duration_s=d).seconds for d in (10, 60, 600, 3600)]

        assert values == sorted(values)

    def test_unknown_duration_uses_typical_and_widens_the_range(self) -> None:
        known = eta.estimate(duration_s=eta.TYPICAL_DURATION_S)
        unknown = eta.estimate(duration_s=0)

        assert unknown.seconds == known.seconds
        assert unknown.basis == "typical_duration"
        assert unknown.high - unknown.low > known.high - known.low

    def test_social_video_adds_download_time(self) -> None:
        plain = eta.estimate(duration_s=4500)
        social = eta.estimate(duration_s=4500, social=True)

        # Measured: 68-83 min X videos took 11-13 min end to end.
        assert 600 <= social.seconds <= 900
        assert social.seconds > plain.seconds
        assert social.basis == "duration+social"

    def test_queue_wait_is_added(self) -> None:
        idle = eta.estimate(duration_s=60)
        queued = eta.estimate(duration_s=60, queue_wait_s=45)

        assert queued.seconds == idle.seconds + 45
        assert queued.low == idle.low + 45

    def test_negative_inputs_are_clamped(self) -> None:
        result = eta.estimate(duration_s=-5, queue_wait_s=-9)

        assert result.seconds > 0

    def test_huge_duration_stays_finite(self) -> None:
        assert eta.estimate(duration_s=10**9).seconds < 10**8


@pytest.mark.unit
class TestAttach:
    async def test_sets_fields_with_completion_time(self) -> None:
        task = MagicMock()
        task.audio_duration = 60.0
        task.file_url = "https://example.com/a.mp3"

        with patch.object(eta, "_queue_wait_seconds", AsyncMock(return_value=0.0)):
            await eta.attach(task, now=NOW)

        assert task.estimated_seconds > 0
        low, high = task.estimated_range_seconds
        assert low <= task.estimated_seconds <= high
        assert task.estimated_completion_at.timestamp() == pytest.approx(
            NOW.timestamp() + task.estimated_seconds
        )

    async def test_detects_social_links(self) -> None:
        task = MagicMock()
        task.audio_duration = 4500.0
        task.file_url = "https://x.com/someone/status/123456"

        with patch.object(eta, "_queue_wait_seconds", AsyncMock(return_value=0.0)):
            await eta.attach(task, now=NOW)

        assert task.estimated_seconds >= 600

    async def test_never_breaks_task_creation(self) -> None:
        task = MagicMock()
        task.audio_duration = 60.0
        task.file_url = "https://example.com/a.mp3"
        task.estimated_seconds = None

        with patch.object(
            eta, "_queue_wait_seconds", AsyncMock(side_effect=RuntimeError("redis"))
        ):
            await eta.attach(task, now=NOW)

        assert task.estimated_seconds is not None  # falls back to no queue wait


@pytest.mark.unit
class TestQueueWait:
    async def test_zero_when_queue_is_off(self) -> None:
        with patch.object(eta.Settings, "transcribe_queue_enabled", False):
            assert await eta._queue_wait_seconds() == pytest.approx(0.0)

    async def test_uses_depth_and_recent_run_time(self) -> None:
        worker = MagicMock()
        worker.estimate_wait_seconds = MagicMock(return_value=12.0)

        with (
            patch.object(eta.Settings, "transcribe_queue_enabled", True),
            patch.object(eta, "get_redis", return_value=MagicMock()),
            patch.object(eta.job_queue, "depth", AsyncMock(return_value=7)),
            patch.object(eta.queue_worker, "get_worker", return_value=worker),
        ):
            assert await eta._queue_wait_seconds() == pytest.approx(12.0)

        worker.estimate_wait_seconds.assert_called_once_with(8)

    async def test_unknown_run_time_means_no_wait(self) -> None:
        worker = MagicMock()
        worker.estimate_wait_seconds = MagicMock(return_value=None)

        with (
            patch.object(eta.Settings, "transcribe_queue_enabled", True),
            patch.object(eta, "get_redis", return_value=MagicMock()),
            patch.object(eta.job_queue, "depth", AsyncMock(return_value=3)),
            patch.object(eta.queue_worker, "get_worker", return_value=worker),
        ):
            assert await eta._queue_wait_seconds() == pytest.approx(0.0)


@pytest.mark.unit
class TestLogAccuracy:
    def test_logs_estimate_next_to_real_time(self) -> None:
        task = MagicMock()
        task.uid = "t1"
        task.estimated_seconds = 30
        task.estimate_basis = "duration"
        task.created_at = datetime(2026, 10, 16, 11, 59, 0, tzinfo=UTC)

        with patch.object(eta.logger, "info") as info:
            eta.log_accuracy(task, now=NOW)

        info.assert_called_once()
        template, *args = info.call_args.args
        assert "estimated_s=%s actual_s=%.0f" in template
        assert args[-2:] == [30, 60.0] or tuple(args[-2:]) == (30, 60.0)

    def test_silent_without_an_estimate(self) -> None:
        task = MagicMock()
        task.estimated_seconds = None

        with patch.object(eta.logger, "info") as info:
            eta.log_accuracy(task, now=NOW)

        info.assert_not_called()


def test_estimate_is_a_frozen_value() -> None:
    value = Estimate(seconds=10, low=5, high=20, basis="duration")

    with pytest.raises(AttributeError):
        value.seconds = 1  # type: ignore[misc]
