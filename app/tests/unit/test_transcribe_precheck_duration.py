"""
The coin pre-check must know how long the audio is (2027-01-02).

A Bale file arrives with no duration; it was priced as one minute, so 3.8 coins
passed the check for a 13 minute file and the real 16 coin charge was refused.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from apps.transcribe import services

URL = "https://getmirza.ir/api/media/v1/f/uid/voice.m4a"


def _task(duration: float = 0.0, url: str = URL) -> MagicMock:
    task = MagicMock()
    task.file_url = url
    task.audio_duration_seconds = duration or None
    type(task).audio_duration = property(lambda t: t.audio_duration_seconds or 0.0)
    return task


async def _estimate(task: MagicMock, probe: MagicMock) -> float:
    with (
        patch.object(
            services, "internal_media_url", lambda url: url if "/f/" in url else None
        ),
        patch.object(services, "wait_until_readable", AsyncMock()),
        patch.object(services.chunker, "_get_audio_duration_ms", probe),
        patch.object(services.batch_price, "transcription_cost", lambda _t, cost: cost),
        patch.object(services.finance, "check_quota", AsyncMock(return_value=3.78)),
        patch.object(
            services.finance,
            "estimate_transcribe_cost",
            lambda *, minutes, provider: minutes * 1.2,
        ),
    ):
        _quota, cost = await services._quota_for_transcription(task, "soniox")
    return cost


@pytest.mark.unit
async def test_unknown_duration_is_measured_before_the_check() -> None:
    task = _task()
    cost = await _estimate(task, MagicMock(return_value=801_705))
    assert cost == pytest.approx(16.03, abs=0.01)
    assert task.audio_duration_seconds == pytest.approx(801.705)


@pytest.mark.unit
async def test_known_duration_is_not_measured_again() -> None:
    probe = MagicMock()
    assert await _estimate(_task(duration=120), probe) == pytest.approx(2.4)
    probe.assert_not_called()


@pytest.mark.unit
@pytest.mark.parametrize("url", [URL, "https://example.com/a.mp3"])
async def test_unmeasurable_file_keeps_the_one_minute_floor(url: str) -> None:
    probe = MagicMock(side_effect=RuntimeError("ffprobe failed"))
    assert await _estimate(_task(url=url), probe) == pytest.approx(1.2)
