"""Unknown durations must not become numeric promises to users."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from apps.transcribe import eta
from apps.transcribe.estimate_routes import transcribe_estimate


@pytest.mark.parametrize("duration", [0, None, -1, False, "60"])
async def test_unknown_duration_has_no_public_estimate(duration: object) -> None:
    task = SimpleNamespace(audio_duration=duration)
    with patch.object(eta, "estimate_now", AsyncMock()) as estimate:
        await eta.attach(task)
    assert task.estimated_seconds is None
    assert task.estimated_range_seconds is None
    estimate.assert_not_awaited()


async def test_estimate_endpoint_does_not_guess_unknown_duration() -> None:
    result = await transcribe_estimate(audio_seconds=0, source_url=None, _user=None)
    assert result["estimated_seconds"] is None
    assert result["basis"] == "unknown_duration"
