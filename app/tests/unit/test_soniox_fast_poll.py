"""
Soniox file transcription through /openai/v1/audio/transcriptions must answer fast.

Owner report 2026-11-22 (T3 Code dictation through Mirza): a 5-second clip took
12.7 s with soniox/stt-async-v5. Soniox had it ready in about 2 s; the endpoint
only checked every 10 s. Realtime Soniox models also returned 500 here instead of
a clear 400.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from soniox.types import TranscriptionJobStatus

from apps.openai_compat import audio as aud


def _soniox(statuses: list[object]) -> MagicMock:
    soniox = MagicMock()
    soniox.get_transcription_job_async = AsyncMock(
        side_effect=[SimpleNamespace(status=status) for status in statuses]
    )
    return soniox


@pytest.mark.asyncio
async def test_short_job_is_checked_quickly_then_backs_off() -> None:
    pending = TranscriptionJobStatus.PROCESSING
    soniox = _soniox([pending, pending, pending, TranscriptionJobStatus.COMPLETED])
    sleep = AsyncMock()
    with (
        patch.object(aud.transcribe_services, "get_soniox_client", return_value=soniox),
        patch.object(aud.Settings, "transcribe_poll_interval_seconds", 10),
        patch.object(aud.asyncio, "sleep", sleep),
    ):
        result = await aud._poll_transcription("job")

    assert result.status == TranscriptionJobStatus.COMPLETED
    assert [call.args[0] for call in sleep.await_args_list] == [0.25, 0.5, 1.0]


@pytest.mark.asyncio
async def test_long_job_settles_at_the_interval_and_keeps_its_time_limit() -> None:
    soniox = MagicMock()
    soniox.get_transcription_job_async = AsyncMock(
        return_value=SimpleNamespace(status=TranscriptionJobStatus.PROCESSING)
    )
    sleep = AsyncMock()
    with (
        patch.object(aud.transcribe_services, "get_soniox_client", return_value=soniox),
        patch.object(aud.Settings, "transcribe_poll_interval_seconds", 2),
        patch.object(aud.asyncio, "sleep", sleep),
        pytest.raises(BaseHTTPException) as raised,
    ):
        await aud._poll_transcription("job")

    delays = [call.args[0] for call in sleep.await_args_list]
    assert raised.value.status_code == 504
    assert max(delays) == 2
    assert delays[-5:] == [2] * 5
    # Same limit as before: 120 intervals of waiting.
    assert 240 <= sum(delays) < 242


@pytest.mark.asyncio
async def test_realtime_soniox_model_is_a_clear_400_before_upload() -> None:
    soniox = MagicMock()
    soniox.transcribe_file_async = AsyncMock()
    with (
        patch.object(aud, "_require_transcription_model", AsyncMock()),
        patch.object(aud.transcribe_services, "get_soniox_client", return_value=soniox),
        pytest.raises(BaseHTTPException) as raised,
    ):
        await aud.create_transcription(
            b"RIFF....WAVE",
            filename="dictation.wav",
            user_id="u1",
            model="soniox/stt-rt-v5",
        )

    assert raised.value.status_code == 400
    assert "stt-async-v5" in str(raised.value.detail)
    soniox.transcribe_file_async.assert_not_called()
