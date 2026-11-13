"""Unit tests for transcription services."""

from io import BytesIO
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.transcribe.schemas import (
    ChunkMetadata,
    TranscribeTaskBase64Schema,
    TranscribeTaskSchema,
)
from apps.transcribe.services import (
    SOURCE_READY_ATTEMPTS,
    SOURCE_READY_DELAY_S,
    _combine_chunk_texts,
    _prepare_x_video,
    save_error,
    save_result,
)


def _transcribe_task(**overrides: object) -> TranscribeTaskSchema:
    data: dict[str, object] = {
        "uid": "task_123",
        "user_id": "user_123",
        "tenant_id": "tenant_123",
        "file_url": "https://example.com/audio.mp3",
    }
    data.update(overrides)
    return TranscribeTaskSchema(**data)


@pytest.mark.unit
class TestTranscribeAudioDuration:
    """Tests for TranscribeTaskSchema audio_duration property."""

    def test_uses_explicit_audio_duration_seconds(self) -> None:
        """audio_duration should prefer explicit client-provided seconds."""
        task = _transcribe_task(audio_duration_seconds=12.5)

        assert task.audio_duration == pytest.approx(12.5)

    def test_uses_provider_meta_duration(self) -> None:
        """audio_duration should use persisted provider usage metadata."""
        task = _transcribe_task(
            provider_meta={"usage": {"audio_duration_seconds": 30}},
        )

        assert task.audio_duration == 30

    def test_uses_chunk_end_time(self) -> None:
        """audio_duration should derive seconds from chunk metadata."""
        task = _transcribe_task(
            chunks=[
                ChunkMetadata(chunk_id=0, start_ms=0, end_ms=1000, file_path="a.wav"),
                ChunkMetadata(
                    chunk_id=1,
                    start_ms=1000,
                    end_ms=2500,
                    file_path="b.wav",
                ),
            ],
        )

        assert task.audio_duration == pytest.approx(2.5)

    def test_unknown_duration_is_zero(self) -> None:
        """audio_duration should not guess when no metadata is available."""
        task = _transcribe_task()

        assert task.audio_duration == pytest.approx(0.0)


@pytest.mark.unit
class TestXVideoPreparation:
    async def test_resolves_x_url_before_soniox(self) -> None:
        from apps.transcribe.x_media import XAudio

        task = _transcribe_task(
            file_url="https://x.com/example/status/123456789",
            user_id="user-1",
            workspace_id="workspace-1",
        )
        audio = XAudio(content=b"ID3 audio", filename="x_video.mp3")

        with (
            patch(
                "apps.transcribe.services.download_x_audio",
                new=AsyncMock(return_value=audio),
            ),
            patch(
                "apps.transcribe.services.upload_file",
                new=AsyncMock(return_value="https://media.test/f/audio-1"),
            ) as upload,
            patch(
                "apps.transcribe.services.wait_until_readable",
                new=AsyncMock(),
            ) as wait_readable,
        ):
            await _prepare_x_video(task)

        assert task.file_url == "https://media.test/f/audio-1"
        upload.assert_awaited_once()
        wait_readable.assert_awaited_once_with("https://media.test/f/audio-1")

    async def test_extract_video_audio_before_soniox(self) -> None:
        from io import BytesIO

        from apps.transcribe.services import _prepare_video_audio

        task = MagicMock()
        task.uid = "task_video_1"
        task.file_url = "https://media.test/f/sample.mp4"
        task.user_id = "user-1"
        task.workspace_id = "workspace-1"
        task.meta_data = {"content_type": "video", "file_name_hint": "sample.mp4"}
        task.file_content = AsyncMock(return_value=BytesIO(b"fake-video-bytes"))
        task.update_and_emit = AsyncMock()

        with (
            patch(
                "apps.transcribe.services.extract_audio_from_video_bytes",
                new=AsyncMock(return_value=b"fake-audio-bytes"),
            ),
            patch(
                "apps.transcribe.services.upload_file",
                new=AsyncMock(return_value="https://media.test/f/extracted-audio.m4a"),
            ) as upload,
            patch(
                "apps.transcribe.services.wait_until_readable",
                new=AsyncMock(),
            ) as wait_readable,
        ):
            await _prepare_video_audio(task)

        assert task.file_url == "https://media.test/f/extracted-audio.m4a"
        assert task.processing_phase == "video_audio_extraction"
        task.update_and_emit.assert_awaited_once_with(
            processing_phase="video_audio_extraction"
        )
        upload.assert_awaited_once()
        wait_readable.assert_awaited_once_with(
            "https://media.test/f/extracted-audio.m4a"
        )

    async def test_unreadable_extracted_audio_keeps_the_original_url(self) -> None:
        from io import BytesIO

        from apps.transcribe.services import MediaNotReadableError, _prepare_video_audio

        task = MagicMock()
        task.uid = "task_video_2"
        task.file_url = "https://media.test/f/sample.mp4"
        task.user_id = "user-1"
        task.workspace_id = None
        task.meta_data = {"content_type": "video"}
        task.file_content = AsyncMock(return_value=BytesIO(b"fake-video-bytes"))
        task.update_and_emit = AsyncMock()
        unreadable = MediaNotReadableError(
            "https://media.test/f/audio.m4a",
            attempts=15,
            last_status=404,
            last_error=None,
        )

        with (
            patch(
                "apps.transcribe.services.extract_audio_from_video_bytes",
                new=AsyncMock(return_value=b"fake-audio-bytes"),
            ),
            patch(
                "apps.transcribe.services.upload_file",
                new=AsyncMock(return_value="https://media.test/f/audio.m4a"),
            ),
            patch(
                "apps.transcribe.services.wait_until_readable",
                new=AsyncMock(side_effect=unreadable),
            ),
            pytest.raises(MediaNotReadableError),
        ):
            await _prepare_video_audio(task)

        assert task.file_url == "https://media.test/f/sample.mp4"


def _http_client(statuses: list[int | Exception]) -> MagicMock:
    """Fake httpx.AsyncClient context manager answering ``statuses`` in order."""
    responses = iter(statuses)

    async def get(*_args: object, **_kwargs: object) -> MagicMock:
        status = next(responses)
        if isinstance(status, Exception):
            raise status
        return MagicMock(status_code=status)

    client = MagicMock()
    client.get = get
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    return client


@pytest.mark.unit
class TestWaitUntilReadable:
    """
    Source: 2026-10-16 Media log. Soniox's first GET of a just-uploaded X audio
    got 404 ("File download failed"); the same URL answered 200 seconds later.
    """

    async def test_waits_for_a_404_to_clear_before_returning(self) -> None:
        import httpx

        from apps.transcribe.services import wait_until_readable

        client = _http_client([404, httpx.ConnectError("x"), 200])
        with (
            patch("apps.transcribe.services.httpx.AsyncClient", return_value=client),
            patch("apps.transcribe.services.asyncio.sleep", new=AsyncMock()) as sleep,
        ):
            await wait_until_readable("http://media:8000/f/1")

        assert sleep.await_count == 2

    async def test_fails_closed_after_all_attempts(self) -> None:
        """
        Source: 2026-10-20 logs. After 5 failed reads it only warned and the
        unreadable URL still went to the STT provider (3 times that day).
        """
        from apps.transcribe.services import MediaNotReadableError, wait_until_readable

        client = _http_client([404] * 3)
        with (
            patch("apps.transcribe.services.httpx.AsyncClient", return_value=client),
            patch("apps.transcribe.services.asyncio.sleep", new=AsyncMock()),
            pytest.raises(MediaNotReadableError) as error,
        ):
            await wait_until_readable("http://media:8000/f/1?token=hide-me", attempts=3)

        assert error.value.attempts == 3
        assert error.value.last_status == 404
        assert error.value.url == "http://media:8000/f/1?[REDACTED]"
        assert "hide-me" not in str(error.value)

    async def test_fail_closed_reports_the_last_transport_error(self) -> None:
        import httpx

        from apps.transcribe.services import MediaNotReadableError, wait_until_readable

        client = _http_client([404, httpx.ConnectError("x")])
        with (
            patch("apps.transcribe.services.httpx.AsyncClient", return_value=client),
            patch("apps.transcribe.services.asyncio.sleep", new=AsyncMock()),
            pytest.raises(MediaNotReadableError) as error,
        ):
            await wait_until_readable("http://media:8000/f/1", attempts=2)

        assert error.value.last_status is None
        assert error.value.last_error == "ConnectError"

    async def test_readable_file_returns_without_sleeping(self) -> None:
        from apps.transcribe.services import wait_until_readable

        client = _http_client([206])
        with (
            patch("apps.transcribe.services.httpx.AsyncClient", return_value=client),
            patch("apps.transcribe.services.asyncio.sleep", new=AsyncMock()) as sleep,
        ):
            await wait_until_readable("http://media:8000/f/1")

        sleep.assert_not_awaited()


@pytest.mark.unit
class TestRecoveryPlan:
    def test_agent_plan_is_limited_to_known_providers(self) -> None:
        from apps.transcribe.recovery import _parse_plan

        plan = _parse_plan({
            "choices": [
                {
                    "message": {
                        "content": '{"providers":["unknown","yt-dlp"],"reason":"retry"}'
                    }
                }
            ]
        })

        assert plan.providers == ("yt-dlp",)
        assert plan.reason == "retry"


@pytest.mark.unit
class TestTranscribeBase64Schema:
    """Tests for base64 transcription upload schema conversion."""

    def test_to_create_schema_builds_data_url(self) -> None:
        """Base64 payloads should be converted to data URLs."""
        data = TranscribeTaskBase64Schema(
            content_base64="ZmFrZQ==",
            mime_type="audio/wav",
            audio_duration_seconds=1.5,
        )

        create_schema = data.to_create_schema()

        assert create_schema.file_url == "data:audio/wav;base64,ZmFrZQ=="
        assert create_schema.audio_duration_seconds == pytest.approx(1.5)


@pytest.mark.unit
class TestCombineChunkTexts:
    """Tests for _combine_chunk_texts function."""

    def test_combines_texts_in_order(self) -> None:
        """_combine_chunk_texts should combine texts ordered by start_ms."""
        from pathlib import Path

        from apps.transcribe.chunker_ffmpeg import AudioChunk, ChunkTranscriptionResult

        chunk1 = AudioChunk(
            chunk_id=0, start_ms=0, end_ms=5000, file_path=Path("c0.wav")
        )
        chunk2 = AudioChunk(
            chunk_id=1, start_ms=5000, end_ms=10000, file_path=Path("c1.wav")
        )

        result1 = ChunkTranscriptionResult(
            chunk=chunk2, job_id="job2", text="Second part"
        )
        result2 = ChunkTranscriptionResult(
            chunk=chunk1, job_id="job1", text="First part"
        )

        combined = _combine_chunk_texts([result1, result2])

        assert "First part" in combined
        assert "Second part" in combined
        # First part should come before second part
        assert combined.index("First part") < combined.index("Second part")

    def test_skips_empty_texts(self) -> None:
        """_combine_chunk_texts should skip empty chunk texts."""
        from pathlib import Path

        from apps.transcribe.chunker_ffmpeg import AudioChunk, ChunkTranscriptionResult

        chunk1 = AudioChunk(
            chunk_id=0, start_ms=0, end_ms=5000, file_path=Path("c0.wav")
        )
        chunk2 = AudioChunk(
            chunk_id=1, start_ms=5000, end_ms=10000, file_path=Path("c1.wav")
        )

        result1 = ChunkTranscriptionResult(chunk=chunk1, job_id="job1", text="")
        result2 = ChunkTranscriptionResult(
            chunk=chunk2, job_id="job2", text="Real text"
        )

        combined = _combine_chunk_texts([result1, result2])

        assert combined == "Real text"

    def test_returns_empty_string_for_all_empty(self) -> None:
        """_combine_chunk_texts should return empty string when all texts are empty."""
        from pathlib import Path

        from apps.transcribe.chunker_ffmpeg import AudioChunk, ChunkTranscriptionResult

        chunk = AudioChunk(
            chunk_id=0, start_ms=0, end_ms=5000, file_path=Path("c0.wav")
        )
        result = ChunkTranscriptionResult(chunk=chunk, job_id="job1", text="")

        combined = _combine_chunk_texts([result])

        assert combined == ""

    def test_returns_empty_string_for_empty_list(self) -> None:
        """_combine_chunk_texts should return empty string for empty list."""
        combined = _combine_chunk_texts([])
        assert combined == ""


@pytest.mark.unit
class TestSaveError:
    """Tests for transcription save_error function."""

    async def test_sets_error_status(self) -> None:
        """save_error should set task status to error."""
        task = MagicMock()
        task.update_and_emit = AsyncMock()

        with patch(
            "apps.transcribe.services.conditions.Conditions",
        ) as mock_conditions_cls:
            mock_conditions = MagicMock()
            mock_conditions.release_condition = AsyncMock()
            mock_conditions_cls.return_value = mock_conditions

            await save_error(task, "transcription failed")

        assert task.task_status == TaskStatusEnum.error
        task.update_and_emit.assert_awaited_once_with(
            task_report="transcription failed",
            log_type="error",
        )
        assert task.failure_stage == "transcription"
        assert task.failure_code == "transcription failed"
        assert task.provider_meta["failure"]["attempt"] == 1

    async def test_persists_soniox_404_as_structured_terminal_failure(self) -> None:
        task = MagicMock()
        task.uid = "404-task"
        task.meta_data = {"task_attempt": 2}
        task.provider = "soniox"
        task.transcription_job_id = "job-404"
        task.attempt_count = 2
        task.provider_meta = {}
        task.update_and_emit = AsyncMock()

        with patch("apps.transcribe.services.conditions.Conditions") as conditions_cls:
            conditions = MagicMock()
            conditions.release_condition = AsyncMock()
            conditions_cls.return_value = conditions
            await save_error(
                task,
                "Transcription job status is error",
                failure_stage="provider_download_or_transcription",
                failure_code="soniox_file_download_failed",
                error_message="File download failed: 404 Not Found",
            )

        assert task.task_status == TaskStatusEnum.error
        detail = task.provider_meta["failure"]
        assert detail["stage"] == "provider_download_or_transcription"
        assert detail["code"] == "soniox_file_download_failed"
        assert detail["detail"] == "File download failed: 404 Not Found"
        assert detail["attempt"] == 2

    async def test_releases_condition(self) -> None:
        """save_error should release the condition for the task."""
        task = MagicMock()
        task.uid = "task_123"
        task.update_and_emit = AsyncMock()

        with patch(
            "apps.transcribe.services.conditions.Conditions",
        ) as mock_conditions_cls:
            mock_conditions = MagicMock()
            mock_conditions.release_condition = AsyncMock()
            mock_conditions_cls.return_value = mock_conditions

            await save_error(task, "error")

        mock_conditions.release_condition.assert_called_once_with(task.uid)


@pytest.mark.unit
class TestSaveResult:
    """Tests for transcription save_result function."""

    async def test_sets_completed_status(self) -> None:
        """save_result should set task status to completed."""
        task = MagicMock()
        task.update_and_emit = AsyncMock()

        await save_result(task, "Transcribed text")

        assert task.task_status == TaskStatusEnum.completed

    async def test_normalizes_text(self) -> None:
        """save_result should normalize the result text."""
        task = MagicMock()
        task.update_and_emit = AsyncMock()

        await save_result(task, "  Text with spaces  ")

        assert task.result == "Text with spaces"

    async def test_saves_usage_info(self) -> None:
        """save_result should save usage amount and ID."""
        task = MagicMock()
        task.update_and_emit = AsyncMock()

        await save_result(task, "text", usage_amount=10.0, usage_id="usage_456")

        assert task.usage_amount == pytest.approx(10.0)
        assert task.usage_id == "usage_456"

    async def test_emits_webhook_after_result_is_stored(self) -> None:
        """save_result persists the result before the completion webhook emits."""
        task = MagicMock()
        task.update_and_emit = AsyncMock()

        await save_result(task, "Transcribed text")

        assert task.result == "Transcribed text"
        task.update_and_emit.assert_awaited_once_with(
            task_report="Task processed successfully",
        )


@pytest.mark.unit
class TestProcessTranscribe:
    """Tests for process_transcribe function."""

    async def test_returns_error_on_insufficient_quota(self) -> None:
        """process_transcribe should return error when quota is insufficient."""
        from apps.transcribe.services import process_transcribe

        task = MagicMock()
        task.uid = "task_123"
        task.user_id = "user_123"
        task.audio_duration = 10.0
        task.update_and_emit = AsyncMock()

        with (
            patch(
                "apps.transcribe.services.finance.check_quota",
                new_callable=AsyncMock,
                return_value=0,  # Insufficient quota
            ),
            patch(
                "apps.transcribe.services.conditions.Conditions",
            ) as mock_conditions_cls,
        ):
            mock_conditions = MagicMock()
            mock_conditions.release_condition = AsyncMock()
            mock_conditions_cls.return_value = mock_conditions

            result = await process_transcribe(task)

        assert result.task_status == TaskStatusEnum.error

    async def test_falls_back_to_single_job_on_chunk_failure(self) -> None:
        """process_transcribe should fall back to single job when chunking fails."""
        from apps.transcribe.services import process_transcribe

        task = MagicMock()
        task.uid = "task_123"
        task.user_id = "user_123"
        task.audio_duration = 10.0
        task.update_and_emit = AsyncMock()
        task.save = AsyncMock(return_value=task)

        with (
            patch(
                "apps.transcribe.services.finance.check_quota",
                new_callable=AsyncMock,
                return_value=100,
            ),
            patch("apps.transcribe.services.Settings") as mock_settings,
            patch(
                "apps.transcribe.services._process_chunked_transcribe",
                new_callable=AsyncMock,
                side_effect=RuntimeError("Chunking failed"),
            ),
            patch(
                "apps.transcribe.services._process_single_job",
                new_callable=AsyncMock,
                return_value=task,
            ) as mock_single,
        ):
            mock_settings.transcribe_enable_chunking = True
            mock_settings.transcribe_chunking_fallback_single = True

            await process_transcribe(task)

        mock_single.assert_called_once()

    async def test_does_not_fallback_when_disabled(self) -> None:
        """process_transcribe should not fall back when fallback is disabled."""
        from apps.transcribe.services import process_transcribe

        task = MagicMock()
        task.uid = "task_123"
        task.user_id = "user_123"
        task.audio_duration = 10.0
        task.update_and_emit = AsyncMock()

        with (
            patch(
                "apps.transcribe.services.finance.check_quota",
                new_callable=AsyncMock,
                return_value=100,
            ),
            patch("apps.transcribe.services.Settings") as mock_settings,
            patch(
                "apps.transcribe.services._process_chunked_transcribe",
                new_callable=AsyncMock,
                side_effect=RuntimeError("Chunking failed"),
            ),
            patch(
                "apps.transcribe.services.conditions.Conditions",
            ) as mock_conditions_cls,
        ):
            mock_settings.transcribe_enable_chunking = True
            mock_settings.transcribe_chunking_fallback_single = False
            mock_conditions = MagicMock()
            mock_conditions.release_condition = AsyncMock()
            mock_conditions_cls.return_value = mock_conditions

            result = await process_transcribe(task)

        assert result.task_status == TaskStatusEnum.error


@pytest.mark.unit
class TestTranscriptionQuotaAndMetering:
    """Tests for transcription quota checking and usage metering."""

    @pytest.fixture(autouse=True)
    def _soniox_wins_the_claim(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # These tasks are mocks, not stored rows; the hedge claim is covered
        # in test_transcribe_hedge.py.
        from apps.transcribe import hedge

        monkeypatch.setattr(hedge, "claim", AsyncMock(return_value=True))

    async def test_checks_quota_before_processing(self) -> None:
        """process_transcribe should check quota before starting transcription."""
        from apps.transcribe.services import process_transcribe

        task = MagicMock()
        task.uid = "task_123"
        task.user_id = "user_123"
        task.audio_duration = 10.0
        task.update_and_emit = AsyncMock()

        with (
            patch(
                "apps.transcribe.services.finance.check_quota",
                new_callable=AsyncMock,
                return_value=100,
            ) as mock_check_quota,
            patch("apps.transcribe.services.Settings") as mock_settings,
            patch(
                "apps.transcribe.services._process_single_job",
                new_callable=AsyncMock,
                return_value=task,
            ),
        ):
            mock_settings.transcribe_enable_chunking = False

            await process_transcribe(task)

        mock_check_quota.assert_called_once_with(
            task.user_id,
            pytest.approx(task.audio_duration / 60 * 1.2),
            raise_exception=False,
            workspace_id=task.workspace_id,
        )

    async def test_unknown_duration_reserves_one_minute_for_quota(self) -> None:
        """
        Source: 2026-10 DB, 164 of 699 tasks carry no audio_duration_seconds, so
        their pre-flight quota check estimated 0 and always passed. Unknown
        duration must reserve one minute.
        """
        from apps.transcribe.services import process_transcribe

        task = MagicMock()
        task.uid = "task_123"
        task.user_id = "user_123"
        task.audio_duration = 0.0
        task.file_url = "https://example.com/a.mp3"
        task.update_and_emit = AsyncMock()

        with (
            patch(
                "apps.transcribe.services.finance.check_quota",
                new_callable=AsyncMock,
                return_value=100,
            ) as mock_check_quota,
            patch("apps.transcribe.services.Settings") as mock_settings,
            patch(
                "apps.transcribe.services._process_single_job",
                new_callable=AsyncMock,
                return_value=task,
            ),
        ):
            mock_settings.transcribe_enable_chunking = False

            await process_transcribe(task)

        assert mock_check_quota.call_args.args[1] == pytest.approx(1.2)

    async def test_meters_usage_after_chunked_transcription(self) -> None:
        """Chunked transcription should meter usage after completion."""
        from pathlib import Path

        from apps.transcribe.chunker_ffmpeg import (
            AudioChunk,
            ChunkPlan,
            ChunkTranscriptionResult,
        )
        from apps.transcribe.services import _process_chunked_transcribe

        task = MagicMock()
        task.uid = "task_123"
        task.user_id = "user_123"
        task.file_url = "https://example.com/audio.mp3"
        task.update_and_emit = AsyncMock()
        task.save = AsyncMock(return_value=task)

        # Create mock chunks
        chunk1 = AudioChunk(
            chunk_id=0, start_ms=0, end_ms=5000, file_path=Path("c0.wav")
        )
        chunk2 = AudioChunk(
            chunk_id=1, start_ms=5000, end_ms=10000, file_path=Path("c1.wav")
        )

        chunk_plan = ChunkPlan(
            duration_ms=10000, chunks=[chunk1, chunk2], workspace=Path("test")
        )

        # Mock chunk results with costs
        result1 = ChunkTranscriptionResult(
            chunk=chunk1,
            job_id="job1",
            text="First part",
            audio_duration_ms=5000,
            transcription_cost=5.0,
        )
        result2 = ChunkTranscriptionResult(
            chunk=chunk2,
            job_id="job2",
            text="Second part",
            audio_duration_ms=5000,
            transcription_cost=5.0,
        )

        with (
            patch(
                "apps.transcribe.services.chunker.create_chunk_plan",
                new_callable=AsyncMock,
                return_value=chunk_plan,
            ),
            patch(
                "apps.transcribe.services._transcribe_chunks",
                new_callable=AsyncMock,
                return_value=[result1, result2],
            ),
            patch(
                "apps.transcribe.services.finance.meter_cost",
                new_callable=AsyncMock,
            ) as mock_meter,
            patch(
                "apps.transcribe.services.conditions.Conditions",
            ) as mock_conditions_cls,
        ):
            mock_conditions = MagicMock()
            mock_conditions.release_condition = AsyncMock()
            mock_conditions_cls.return_value = mock_conditions

            await _process_chunked_transcribe(task, sync=False)

        # Verify metering was called with total cost
        mock_meter.assert_called_once_with(
            task.user_id,
            10.0,
            meta_data={
                "service": "transcribe",
                "provider": "soniox",
                "chunks": 2,
                "task_uid": "task_123",
            },
            workspace_id=task.workspace_id,
        )

    async def test_meters_usage_after_webhook_processing(self) -> None:
        """Webhook processing should meter usage after transcription completion."""
        from soniox.types import TranscriptionJobStatus

        from apps.transcribe.services import process_transcription_webhook

        task = MagicMock()
        task.uid = "task_123"
        task.user_id = "user_123"
        task.transcription_job_id = "job_123"
        task.task_status = TaskStatusEnum.processing
        # The keyboard names its attempt; the charge must carry it.
        task.meta_data = {"attempt_id": "op-7"}
        task.update_and_emit = AsyncMock()
        task.save = AsyncMock(return_value=task)

        webhook_data = MagicMock()
        webhook_data.id = "job_123"
        webhook_data.status = TranscriptionJobStatus.COMPLETED

        mock_job_result = MagicMock()
        mock_job_result.audio_duration_ms = 60000  # 1 minute

        mock_transcript = MagicMock()
        mock_transcript.text = "Transcribed text"

        with (
            patch("apps.transcribe.services.Settings") as mock_settings,
            patch(
                "apps.transcribe.services.soniox.get_transcription_job_async",
                new_callable=AsyncMock,
                return_value=mock_job_result,
            ),
            patch(
                "apps.transcribe.services.soniox.get_transcription_result_async",
                new_callable=AsyncMock,
                return_value=mock_transcript,
            ),
            patch(
                "apps.transcribe.services.finance.meter_cost",
                new_callable=AsyncMock,
            ) as mock_meter,
            patch(
                "apps.transcribe.services.conditions.Conditions",
            ) as mock_conditions_cls,
        ):
            mock_settings.minutes_price = 10
            mock_conditions = MagicMock()
            mock_conditions.release_condition = AsyncMock()
            mock_conditions_cls.return_value = mock_conditions

            await process_transcription_webhook(task, webhook_data)

        # Verify metering was called
        mock_meter.assert_called_once()
        # Cost should be ceil((60000 / 60 / 1000) * 10) = 10
        assert mock_meter.call_args[0][1] == pytest.approx(1.2)
        assert mock_meter.call_args.kwargs["meta_data"]["attempt_id"] == "op-7"

    async def test_metering_failure_still_delivers_the_transcript(self) -> None:
        """
        Regression check.

        meter_cost failing (billing-service outage, or actual usage
        running over the pre-flight estimate) used to be treated as
        "payment_required" and threw away the already-produced
        transcript -- Soniox was already paid for the work by this
        point, so the result must still be delivered.
        """
        from soniox.types import TranscriptionJobStatus

        from apps.transcribe.services import process_transcription_webhook

        task = MagicMock()
        task.uid = "task_123"
        task.user_id = "user_123"
        task.transcription_job_id = "job_123"
        task.task_status = TaskStatusEnum.processing
        task.update_and_emit = AsyncMock()
        task.save = AsyncMock(return_value=task)

        webhook_data = MagicMock()
        webhook_data.id = "job_123"
        webhook_data.status = TranscriptionJobStatus.COMPLETED

        mock_job_result = MagicMock()
        mock_job_result.audio_duration_ms = 60000

        mock_transcript = MagicMock()
        mock_transcript.text = "Transcribed text"

        with (
            patch("apps.transcribe.services.Settings") as mock_settings,
            patch(
                "apps.transcribe.services.soniox.get_transcription_job_async",
                new_callable=AsyncMock,
                return_value=mock_job_result,
            ),
            patch(
                "apps.transcribe.services.soniox.get_transcription_result_async",
                new_callable=AsyncMock,
                return_value=mock_transcript,
            ),
            patch(
                "apps.transcribe.services.finance.meter_cost",
                new_callable=AsyncMock,
                side_effect=RuntimeError("billing service unreachable"),
            ),
            patch(
                "apps.transcribe.services.conditions.Conditions",
            ) as mock_conditions_cls,
        ):
            mock_settings.minutes_price = 10
            mock_conditions = MagicMock()
            mock_conditions.release_condition = AsyncMock()
            mock_conditions_cls.return_value = mock_conditions

            result = await process_transcription_webhook(task, webhook_data)

        assert result.task_status == TaskStatusEnum.completed
        assert result.result == "Transcribed text"
        assert result.usage_id is None


@pytest.mark.unit
class TestTranscriptionErrorHandling:
    """Tests for transcription error handling."""

    async def test_handles_transcription_job_failure(self) -> None:
        """process_transcribe should handle transcription job failures gracefully."""
        from soniox.types import TranscriptionJobStatus

        from apps.transcribe.services import _process_single_job

        task = MagicMock()
        task.uid = "task_123"
        task.user_id = "user_123"
        task.tenant_id = "tenant_123"
        task.file_url = "https://example.com/audio.mp3"
        task.transcription_job_id = "job_123"
        task.save = AsyncMock(return_value=task)
        task.update_and_emit = AsyncMock()

        mock_job = MagicMock()
        mock_job.id = "job_123"
        mock_job.status = TranscriptionJobStatus.ERROR
        mock_job.error_message = "Transcription failed"

        with (
            patch(
                "apps.transcribe.services.soniox.transcribe_url_async",
                new_callable=AsyncMock,
                return_value=mock_job,
            ),
            patch(
                "apps.transcribe.services.soniox.get_transcription_job_async",
                new_callable=AsyncMock,
                return_value=mock_job,
            ),
            patch(
                "apps.transcribe.services.conditions.Conditions",
            ) as mock_conditions_cls,
        ):
            mock_conditions = MagicMock()
            mock_conditions.wait_condition = AsyncMock()
            mock_conditions.release_condition = AsyncMock()
            mock_conditions_cls.return_value = mock_conditions

            result = await _process_single_job(task, sync=True)

        assert result.task_status == TaskStatusEnum.error

    async def test_gdrive_url_is_downloaded_and_uploaded_not_url_submitted(
        self,
    ) -> None:
        """
        Regression test: Soniox can't navigate Drive's virus-scan
        interstitial the way download_bytes() can, so handing it a raw
        Drive share link for URL-based transcription used to fail with
        "Invalid audio file" even once download_bytes() itself was fixed.
        gdrive URLs must be downloaded here and uploaded as bytes instead.
        """
        from io import BytesIO

        from apps.transcribe.services import _process_single_job

        task = MagicMock()
        task.uid = "task_123"
        task.file_url = "https://drive.google.com/file/d/abc123/view"
        task.file_content = AsyncMock(return_value=BytesIO(b"fake-video-bytes"))
        task.save = AsyncMock(return_value=task)

        mock_job = MagicMock()
        mock_job.id = "job_123"

        with (
            patch(
                "apps.transcribe.services.check_file_type",
                return_value="video/mp4",
            ),
            patch(
                "apps.transcribe.services.audio_extract.extract_speech_audio",
                new_callable=AsyncMock,
                return_value=BytesIO(b"speech-only-audio"),
            ) as mock_extract,
            patch(
                "apps.transcribe.services.soniox.transcribe_file_async",
                new_callable=AsyncMock,
                return_value=mock_job,
            ) as mock_transcribe_file,
            patch(
                "apps.transcribe.services.soniox.transcribe_url_async",
                new_callable=AsyncMock,
            ) as mock_transcribe_url,
        ):
            result = await _process_single_job(task, sync=False)

        # The video itself is never uploaded: only its extracted audio is.
        mock_extract.assert_awaited_once()
        mock_transcribe_file.assert_awaited_once()
        mock_transcribe_url.assert_not_awaited()
        assert mock_transcribe_file.await_args.args[0].endswith(".mp3")
        assert result.transcription_job_id == "job_123"

    @pytest.mark.parametrize(
        ("file_url", "submitted"),
        [
            (
                "http://media:8000/api/media/v1/f/abc123",
                "https://pub.example.com/api/media/v1/f/abc123",
            ),
            # Not our Media base: never rewritten, never fetched server-side.
            ("http://redis:6379/x", "http://redis:6379/x"),
        ],
    )
    async def test_internal_media_url_is_rewritten_to_public(
        self, file_url: str, submitted: str
    ) -> None:
        """
        Regression test: social-video tasks replace file_url with the internal
        Media URL (http://media:8000/...), which Soniox rejects with
        "Invalid url". Only the configured Media base is rewritten to its
        public URL; other hosts are passed through, never downloaded here (SSRF).
        """
        from apps.transcribe.services import _process_single_job

        task = MagicMock()
        task.uid = "task_123"
        task.file_url = file_url
        task.file_content = AsyncMock()
        task.save = AsyncMock(return_value=task)

        mock_job = MagicMock()
        mock_job.id = "job_internal"

        with (
            patch(
                "utils.integrations.media.Settings.media_base_url",
                "http://media:8000/api/media/v1",
            ),
            patch(
                "utils.integrations.media.Settings.media_public_base_url",
                "https://pub.example.com/api/media/v1/",
            ),
            patch(
                "apps.transcribe.services.soniox.transcribe_file_async",
                new_callable=AsyncMock,
            ) as mock_transcribe_file,
            patch(
                "apps.transcribe.services.soniox.transcribe_url_async",
                new_callable=AsyncMock,
                return_value=mock_job,
            ) as mock_transcribe_url,
            patch(
                "apps.transcribe.services.wait_until_readable", new=AsyncMock()
            ) as wait_readable,
        ):
            result = await _process_single_job(task, sync=False)

        assert mock_transcribe_url.await_args.args[0] == submitted
        mock_transcribe_file.assert_not_awaited()
        task.file_content.assert_not_awaited()
        assert result.transcription_job_id == "job_internal"
        # Only our own Media uploads are probed before the provider gets them,
        # and the probe goes to the internal base, not the public URL.
        if "/api/media/v1/f/" in submitted:
            wait_readable.assert_awaited_once_with(
                file_url,
                attempts=SOURCE_READY_ATTEMPTS,
                delay=SOURCE_READY_DELAY_S,
            )
        else:
            wait_readable.assert_not_awaited()

    async def test_unreadable_media_url_is_never_sent_to_soniox(self) -> None:
        from apps.transcribe.services import MediaNotReadableError, _process_single_job

        task = MagicMock()
        task.uid = "task_unreadable"
        task.file_url = "https://getmirza.ir/api/media/v1/f/abc123"
        unreadable = MediaNotReadableError(
            task.file_url, attempts=5, last_status=404, last_error=None
        )

        with (
            patch(
                "apps.transcribe.services.wait_until_readable",
                new=AsyncMock(side_effect=unreadable),
            ),
            patch(
                "apps.transcribe.services.soniox.transcribe_url_async",
                new_callable=AsyncMock,
            ) as mock_transcribe_url,
            patch(
                "apps.transcribe.services.save_error",
                new=AsyncMock(return_value=task),
            ) as save_error,
        ):
            result = await _process_single_job(task, sync=False)

        assert result is task
        mock_transcribe_url.assert_not_awaited()
        save_error.assert_awaited_once()
        assert save_error.await_args.args[1] == "media_unreadable"
        assert save_error.await_args.kwargs["failure_stage"] == "media"
        assert "last_status=404" in save_error.await_args.kwargs["error_message"]

    @pytest.mark.parametrize(
        "file_url",
        [
            "https://mirza.uln.me/api/media/v1/f/01a15945-3f85/1_303.mp3",
            "https://getmirza.ir/api/media/v1/f/01a15945-3f85/1_303.mp3",
            "http://media:8000/api/media/v1/f/01a15945-3f85/1_303.mp3",
        ],
    )
    async def test_late_bot_upload_is_waited_for_on_the_internal_url(
        self, file_url: str
    ) -> None:
        """
        Source: 2026-10-20 12:24 and 12:28. A mirza-bot mp3 (non-blocking
        upload) answered 404 to the first probe of its public URL; the other 4
        probes never reached Media (an edge answered them) and the probe gave
        up, while Soniox read the same file with 200 about 6 s after the
        upload. Probing the internal Media URL with a longer budget sees the
        file appear and hands the public URL to Soniox.
        """
        from apps.transcribe.services import _process_single_job

        probed: list[str] = []
        answers = iter([404, 404, 404, 206])

        async def get(url: str, **_kwargs: object) -> MagicMock:
            probed.append(url)
            return MagicMock(status_code=next(answers))

        client = MagicMock()
        client.get = get
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)

        task = MagicMock()
        task.uid = "task_late_upload"
        task.file_url = file_url
        task.save = AsyncMock(return_value=task)
        mock_job = MagicMock()
        mock_job.id = "job_late_upload"

        with (
            patch(
                "server.config.Settings.media_base_url",
                "http://media:8000/api/media/v1/",
            ),
            patch(
                "server.config.Settings.media_public_base_url",
                "https://getmirza.ir/api/media/v1/",
            ),
            patch("server.config.Settings.root_url", "mirza.uln.me"),
            patch("apps.transcribe.services.httpx.AsyncClient", return_value=client),
            patch("apps.transcribe.services.asyncio.sleep", new=AsyncMock()) as sleep,
            patch(
                "apps.transcribe.services.soniox.transcribe_url_async",
                new_callable=AsyncMock,
                return_value=mock_job,
            ) as mock_transcribe_url,
            patch(
                "apps.transcribe.services.save_error",
                new=AsyncMock(return_value=task),
            ) as save_error,
        ):
            result = await _process_single_job(task, sync=False)

        internal = "http://media:8000/api/media/v1/f/01a15945-3f85/1_303.mp3"
        assert probed == [internal] * 4
        assert sleep.await_count == 3
        sleep.assert_awaited_with(SOURCE_READY_DELAY_S)
        save_error.assert_not_awaited()
        mock_transcribe_url.assert_awaited_once()
        assert mock_transcribe_url.await_args.args[0] == (
            "https://mirza.uln.me/api/media/v1/f/01a15945-3f85/1_303.mp3"
        )
        assert result.transcription_job_id == "job_late_upload"

    def test_readiness_budget_covers_the_observed_write_latency(self) -> None:
        """The 2026-10-20 mp3s needed about 6 s; 5 x 1 s was not enough."""
        assert (SOURCE_READY_ATTEMPTS - 1) * SOURCE_READY_DELAY_S >= 20

    async def test_public_url_is_still_submitted_by_url(self) -> None:
        from apps.transcribe.services import _process_single_job

        task = MagicMock()
        task.uid = "task_123"
        task.file_url = "https://example.com/audio.mp3"
        task.save = AsyncMock(return_value=task)
        mock_job = MagicMock()
        mock_job.id = "job_public"

        with (
            patch(
                "apps.transcribe.services.soniox.transcribe_file_async",
                new_callable=AsyncMock,
            ) as mock_transcribe_file,
            patch(
                "apps.transcribe.services.soniox.transcribe_url_async",
                new_callable=AsyncMock,
                return_value=mock_job,
            ) as mock_transcribe_url,
        ):
            await _process_single_job(task, sync=False)

        mock_transcribe_url.assert_awaited_once()
        mock_transcribe_file.assert_not_awaited()

    async def test_handles_chunk_transcription_failure(self) -> None:
        """Chunked transcription should handle individual chunk failures."""
        from pathlib import Path

        from soniox.types import TranscriptionJobStatus

        from apps.transcribe.chunker_ffmpeg import AudioChunk, ChunkPlan
        from apps.transcribe.services import _transcribe_chunks

        task = MagicMock()
        task.uid = "task_123"

        chunk = AudioChunk(
            chunk_id=0, start_ms=0, end_ms=5000, file_path=Path("c0.wav")
        )
        chunk_plan = ChunkPlan(duration_ms=5000, chunks=[chunk], workspace=Path("test"))

        mock_job = MagicMock()
        mock_job.id = "job_123"
        mock_job.status = TranscriptionJobStatus.ERROR
        mock_job.error_message = "Chunk transcription failed"

        with (
            patch("apps.transcribe.services.Settings") as mock_settings,
            patch(
                "apps.transcribe.services.soniox.transcribe_file_async",
                new_callable=AsyncMock,
                return_value=mock_job,
            ),
            patch(
                "apps.transcribe.services._wait_for_job_completion",
                new_callable=AsyncMock,
                return_value=mock_job,
            ),
        ):
            mock_settings.transcribe_max_parallel_requests = 1
            mock_settings.soniox_async_model = "stt-async-v5"

            with pytest.raises(RuntimeError, match="Chunk 0 failed"):
                await _transcribe_chunks(task, chunk_plan)

    async def test_saves_error_message_on_failure(self) -> None:
        """Transcription errors should save descriptive error messages."""
        from apps.transcribe.services import save_error

        task = MagicMock()
        task.uid = "task_123"
        task.update_and_emit = AsyncMock()

        with patch(
            "apps.transcribe.services.conditions.Conditions",
        ) as mock_conditions_cls:
            mock_conditions = MagicMock()
            mock_conditions.release_condition = AsyncMock()
            mock_conditions_cls.return_value = mock_conditions

            await save_error(task, "transcription_job_failed")

        task.update_and_emit.assert_awaited_once_with(
            task_report="transcription_job_failed",
            log_type="error",
        )
        assert task.task_status == TaskStatusEnum.error

    async def test_handles_webhook_error_status(self) -> None:
        """Webhook processing should handle error status from transcription service."""
        from soniox.types import TranscriptionJobStatus

        from apps.transcribe.services import process_transcription_webhook

        task = MagicMock()
        task.uid = "task_123"
        task.user_id = "user_123"
        task.transcription_job_id = "job_123"
        task.update_and_emit = AsyncMock()

        webhook_data = MagicMock()
        webhook_data.id = "job_123"
        webhook_data.status = TranscriptionJobStatus.ERROR

        mock_job = MagicMock()
        mock_job.error_message = "Transcription service error"

        with (
            patch(
                "apps.transcribe.services.soniox.get_transcription_job_async",
                new_callable=AsyncMock,
                return_value=mock_job,
            ),
            patch(
                "apps.transcribe.services.conditions.Conditions",
            ) as mock_conditions_cls,
        ):
            mock_conditions = MagicMock()
            mock_conditions.release_condition = AsyncMock()
            mock_conditions_cls.return_value = mock_conditions

            result = await process_transcription_webhook(task, webhook_data)

        assert result.task_status == TaskStatusEnum.error

    async def test_handles_mismatched_job_id_in_webhook(self) -> None:
        """Webhook processing should reject webhooks with mismatched job IDs."""
        from soniox.types import TranscriptionJobStatus

        from apps.transcribe.services import process_transcription_webhook

        task = MagicMock()
        task.uid = "task_123"
        task.user_id = "user_123"
        task.transcription_job_id = "job_123"
        task.update_and_emit = AsyncMock()

        webhook_data = MagicMock()
        webhook_data.id = "different_job_456"
        webhook_data.status = TranscriptionJobStatus.COMPLETED

        mock_job = MagicMock()
        mock_job.error_message = None

        with (
            patch(
                "apps.transcribe.services.soniox.get_transcription_job_async",
                new_callable=AsyncMock,
                return_value=mock_job,
            ),
            patch(
                "apps.transcribe.services.conditions.Conditions",
            ) as mock_conditions_cls,
        ):
            mock_conditions = MagicMock()
            mock_conditions.release_condition = AsyncMock()
            mock_conditions_cls.return_value = mock_conditions

            result = await process_transcription_webhook(task, webhook_data)

        assert result.task_status == TaskStatusEnum.error
        task.update_and_emit.assert_awaited_once()


@pytest.mark.unit
class TestTranscribeFileContent:
    """Tests for TranscribeTaskSchemaCreate.file_content."""

    async def test_returns_cached_content(self) -> None:
        """file_content should return cached _file_content if set."""
        from io import BytesIO

        from apps.transcribe.schemas import TranscribeTaskSchemaCreate

        schema = TranscribeTaskSchemaCreate(file_url="https://example.com/a.mp3")
        cached = BytesIO(b"cached data")
        schema._file_content = cached

        result = await schema.file_content()
        assert result is cached

    async def test_decodes_base64_data_url(self, mock_audio_bytes: bytes) -> None:
        """file_content should decode base64-encoded data URLs."""
        import base64

        from apps.transcribe.schemas import TranscribeTaskSchemaCreate

        encoded = base64.b64encode(mock_audio_bytes).decode("utf-8")
        schema = TranscribeTaskSchemaCreate(file_url=f"data:audio/wav;base64,{encoded}")

        content = await schema.file_content()
        assert content.read() == mock_audio_bytes

    async def test_handles_invalid_base64(self) -> None:
        """file_content should not crash on invalid base64 data URLs."""
        from apps.transcribe.schemas import TranscribeTaskSchemaCreate

        schema = TranscribeTaskSchemaCreate(
            file_url="data:audio/wav;base64,!!!invalid!!!"
        )

        content = await schema.file_content()
        assert content.read() == b""

    async def test_fetches_from_http_url(self) -> None:
        """file_content should fetch content from HTTP URLs."""
        from unittest.mock import AsyncMock, patch

        from apps.transcribe.schemas import TranscribeTaskSchemaCreate

        schema = TranscribeTaskSchemaCreate(file_url="https://example.com/a.mp3")

        with patch(
            "apps.transcribe.schemas.download_bytes",
            new_callable=AsyncMock,
            return_value=__import__("io").BytesIO(b"audio data"),
        ):
            content = await schema.file_content()
            assert content.read() == b"audio data"


@pytest.mark.unit
class TestTranscribeFileContentBase64:
    """Tests for TranscribeTaskSchemaCreate.file_content_base64."""

    async def test_returns_base64_encoded_content(
        self, mock_audio_bytes: bytes
    ) -> None:
        """file_content_base64 should return base64 string of content."""
        import base64

        from apps.transcribe.schemas import TranscribeTaskSchemaCreate

        encoded = base64.b64encode(mock_audio_bytes).decode("utf-8")
        schema = TranscribeTaskSchemaCreate(file_url=f"data:audio/wav;base64,{encoded}")

        result = await schema.file_content_base64()
        assert result == encoded


@pytest.mark.unit
class TestTranscribeUploadFormSchema:
    """Tests for TranscribeTaskUploadFormSchema.as_form."""

    def test_as_form_parses_fields(self) -> None:
        """as_form should parse form fields correctly."""
        from apps.transcribe.schemas import TranscribeTaskUploadFormSchema

        result = TranscribeTaskUploadFormSchema.as_form(
            audio_duration_seconds=30.0,
            provider="soniox",
            model="whisper-1",
            user_id="user_123",
            webhook_url="https://hook.example.com",
        )

        assert result.audio_duration_seconds == pytest.approx(30.0)
        assert result.provider == "soniox"
        assert result.model == "whisper-1"
        assert result.user_id == "user_123"
        assert result.webhook_url == "https://hook.example.com"

    def test_as_form_uses_defaults(self) -> None:
        """as_form should use defaults for missing fields."""
        from apps.transcribe.schemas import TranscribeTaskUploadFormSchema

        result = TranscribeTaskUploadFormSchema.as_form(
            audio_duration_seconds=None,
            provider="soniox",
            model=None,
            user_id=None,
            webhook_url=None,
        )

        assert result.provider == "soniox"
        assert result.audio_duration_seconds is None

    def test_as_form_raises_on_invalid_json_meta_data(self) -> None:
        from fastapi_mongo_base.core.exceptions import BaseHTTPException

        from apps.transcribe.schemas import TranscribeTaskUploadFormSchema

        with pytest.raises(BaseHTTPException) as exc:
            TranscribeTaskUploadFormSchema.as_form(
                audio_duration_seconds=None,
                provider="soniox",
                model=None,
                user_id=None,
                webhook_url=None,
                meta_data="{not json",
            )

        assert exc.value.status_code == 422
        assert exc.value.error_code == "invalid_json"


@pytest.mark.unit
class TestTranscribeBase64ToCreateSchema:
    """Tests for TranscribeTaskBase64Schema.to_create_schema."""

    def test_to_create_schema_builds_data_url(self) -> None:
        """Should build a data URL from base64 content."""
        from apps.transcribe.schemas import TranscribeTaskBase64Schema

        schema = TranscribeTaskBase64Schema(
            content_base64="ZmFrZQ==",
            mime_type="audio/wav",
            audio_duration_seconds=2.0,
            provider="soniox",
        )

        create = schema.to_create_schema()
        assert create.file_url == "data:audio/wav;base64,ZmFrZQ=="
        assert create.audio_duration_seconds == pytest.approx(2.0)
        assert create.provider == "soniox"

    def test_to_create_schema_preserves_data_url(self) -> None:
        """Should not re-wrap if already a data URL."""
        from apps.transcribe.schemas import TranscribeTaskBase64Schema

        schema = TranscribeTaskBase64Schema(
            content_base64="data:audio/wav;base64,ZmFrZQ==",
        )

        create = schema.to_create_schema()
        assert create.file_url == "data:audio/wav;base64,ZmFrZQ=="


@pytest.mark.unit
class TestStoredTranscribeFileContent:
    """Tests for TranscribeTaskSchema.file_content (stored task, not create)."""

    async def test_returns_cached_content(self) -> None:
        from io import BytesIO

        task = _transcribe_task()
        cached = BytesIO(b"stored-audio")
        task._file_content = cached

        result = await task.file_content()
        assert result is cached

    async def test_decodes_base64_data_url(self, mock_audio_bytes: bytes) -> None:
        import base64
        from io import BytesIO

        encoded = base64.b64encode(mock_audio_bytes).decode("utf-8")
        task = _transcribe_task(file_url=f"data:audio/wav;base64,{encoded}")

        content = await task.file_content()
        assert isinstance(content, BytesIO)
        assert content.read() == mock_audio_bytes

    async def test_handles_invalid_base64(self) -> None:
        task = _transcribe_task(file_url="data:audio/wav;base64,!!!invalid!!!")

        content = await task.file_content()
        assert content.read() == b""

    async def test_fetches_from_http_url(self) -> None:
        from io import BytesIO

        task = _transcribe_task(file_url="https://example.com/a.mp3")

        with patch(
            "apps.transcribe.schemas.download_bytes",
            new_callable=AsyncMock,
            return_value=BytesIO(b"stored audio"),
        ):
            content = await task.file_content()
            assert content.read() == b"stored audio"

    async def test_file_content_base64(self, mock_audio_bytes: bytes) -> None:
        import base64

        encoded = base64.b64encode(mock_audio_bytes).decode("utf-8")
        task = _transcribe_task(file_url=f"data:audio/wav;base64,{encoded}")

        result = await task.file_content_base64()
        assert result == encoded


@pytest.mark.unit
class TestTranscribeAudioDurationMetaData:
    """Tests for TranscribeTaskSchema audio_duration with meta_data fallback."""

    def test_uses_meta_data_audio_duration_seconds(self) -> None:
        """audio_duration should fall back to meta_data.audio_duration_seconds."""

        task = _transcribe_task(meta_data={"audio_duration_seconds": 42.5})

        assert task.audio_duration == pytest.approx(42.5)

    def test_uses_meta_data_audio_duration_ms(self) -> None:
        """audio_duration should fall back to meta_data.audio_duration_ms."""

        task = _transcribe_task(meta_data={"audio_duration_ms": 55000})

        assert task.audio_duration == pytest.approx(55.0)


@pytest.mark.unit
class TestGetTaskForWebhook:
    """
    Regression: live bug -- a real voice message got stuck in processing.

    fastapi-mongo-base's TenantUserEntity.get_item() started unconditionally
    requiring tenant_id. Soniox's webhook callback has no USSO session and
    so no tenant_id, but was calling self.get_item() (the tenant-scoped
    wrapper), raising ValueError on every single callback -- so no
    transcription ever completed. _get_task_for_webhook() bypasses the
    tenant-scoped lookup entirely; verify_webhook_request() already
    authenticates the caller via a per-task token, so tenant scoping would
    just be redundant here.
    """

    async def test_finds_task_with_no_tenant_context(self) -> None:
        from apps.transcribe.routes import _get_task_for_webhook

        found_task = MagicMock()
        with patch(
            "apps.transcribe.routes.TranscribeTask.find_one",
            AsyncMock(return_value=found_task),
        ) as mock_find_one:
            result = await _get_task_for_webhook("task_123")

        assert result is found_task
        mock_find_one.assert_awaited_once_with({
            "uid": "task_123",
            "is_deleted": False,
        })

    async def test_raises_not_found_for_missing_task(self) -> None:
        from fastapi_mongo_base.errors.status import NotFoundError

        from apps.transcribe.routes import _get_task_for_webhook

        with (
            patch(
                "apps.transcribe.routes.TranscribeTask.find_one",
                AsyncMock(return_value=None),
            ),
            pytest.raises(NotFoundError),
        ):
            await _get_task_for_webhook("missing-task")


@pytest.mark.unit
class TestStartProcessingFailure:
    async def test_unexpected_failure_is_saved_as_error_not_left_draft(self) -> None:
        """
        Regression: an exception raised while starting (e.g. Soniox 400) used to
        escape start_processing, leaving the task in "draft" forever while the
        client polled it.
        """
        from apps.transcribe.models import TranscribeTask

        task = MagicMock()
        task.uid = "task_123"
        with (
            patch(
                "apps.transcribe.services.process_transcribe",
                new_callable=AsyncMock,
                side_effect=RuntimeError("boom"),
            ),
            patch(
                "apps.transcribe.services.save_error",
                new_callable=AsyncMock,
            ) as mock_save_error,
        ):
            await TranscribeTask.start_now(task)

        mock_save_error.assert_awaited_once()
        assert mock_save_error.await_args.args[0] is task
        assert "RuntimeError" in mock_save_error.await_args.args[1]


@pytest.mark.unit
class TestWebhookIdempotency:
    """
    Source: 2026-10 DB task logs, completed tasks received late or duplicate
    webhooks ("job ID does not match", repeated "Task processed successfully").
    A finished task must never be re-billed or flipped back to error.
    """

    @pytest.mark.parametrize("webhook_status", ["completed", "error"])
    @pytest.mark.parametrize("webhook_job_id", ["job_123", "other_job"])
    async def test_completed_task_ignores_later_webhooks(
        self, webhook_status: str, webhook_job_id: str
    ) -> None:
        from soniox.types import TranscriptionJobStatus

        from apps.transcribe.services import process_transcription_webhook

        task = MagicMock()
        task.uid = "task_123"
        task.transcription_job_id = "job_123"
        task.task_status = TaskStatusEnum.completed
        task.result = "done"
        task.update_and_emit = AsyncMock()

        data = MagicMock()
        data.id = webhook_job_id
        data.status = TranscriptionJobStatus(webhook_status)

        with (
            patch(
                "apps.transcribe.services.finance.meter_cost",
                new_callable=AsyncMock,
            ) as mock_meter,
            patch(
                "apps.transcribe.services.soniox.get_transcription_job_async",
                new_callable=AsyncMock,
            ) as mock_get_job,
        ):
            result = await process_transcription_webhook(task, data)

        assert result.task_status == TaskStatusEnum.completed
        assert result.result == "done"
        mock_meter.assert_not_awaited()
        mock_get_job.assert_not_awaited()
        task.update_and_emit.assert_not_awaited()


@pytest.mark.unit
class TestSubmitBytesRetry:
    """Soniox upload survives a dropped connection (2026-11-03 ReadError)."""

    async def test_retries_dropped_upload_then_succeeds(self) -> None:
        import httpx

        from apps.transcribe import services

        job = MagicMock()
        client = MagicMock()
        client.transcribe_file_async = AsyncMock(
            side_effect=[httpx.ReadError("cut"), httpx.ReadError("cut"), job]
        )
        task = MagicMock(file_url="https://example.com/a.mp4")
        with (
            patch.object(services, "get_soniox_client", return_value=client),
            patch.object(services, "_build_transcription_config"),
            patch.object(services.asyncio, "sleep", new_callable=AsyncMock),
        ):
            result = await services.submit_bytes(task, BytesIO(b"data"))

        assert result is job
        assert client.transcribe_file_async.await_count == 3

    async def test_retried_upload_is_noted_once_for_cleanup(self) -> None:
        import httpx

        from apps.transcribe import services

        job = MagicMock(file_id="file-1")
        client = MagicMock()
        client.transcribe_file_async = AsyncMock(
            side_effect=[httpx.ReadError("cut"), job]
        )
        task = MagicMock(file_url="https://example.com/a.mp4")
        with (
            patch.object(services, "get_soniox_client", return_value=client),
            patch.object(services, "_build_transcription_config"),
            patch.object(services.asyncio, "sleep", new_callable=AsyncMock),
            patch.object(services.soniox_files, "remember") as remember,
        ):
            await services.submit_bytes(task, BytesIO(b"data"))

        remember.assert_called_once_with(task, "file-1")

    async def test_gives_up_after_bounded_attempts(self) -> None:
        import httpx

        from apps.transcribe import services

        client = MagicMock()
        client.transcribe_file_async = AsyncMock(side_effect=httpx.ReadError("cut"))
        task = MagicMock(file_url="https://example.com/a.mp4")
        with (
            patch.object(services, "get_soniox_client", return_value=client),
            patch.object(services, "_build_transcription_config"),
            patch.object(services.asyncio, "sleep", new_callable=AsyncMock),
            pytest.raises(httpx.ReadError),
        ):
            await services.submit_bytes(task, BytesIO(b"data"))

        assert client.transcribe_file_async.await_count == 3


@pytest.mark.unit
class TestLargeDownloadIsReducedToAudio:
    """A 1.37 GB Drive video must not be uploaded whole (2026-11-03)."""

    async def test_large_gdrive_download_uploads_extracted_mp3(self) -> None:
        from apps.transcribe import services

        task = MagicMock(uid="t", file_url="https://drive.google.com/uc?id=abc")
        task.file_content = AsyncMock(return_value=BytesIO(b"v" * 10))
        small_audio = BytesIO(b"mp3")
        with (
            patch.object(services, "get_soniox_client"),
            patch.object(services, "_build_transcription_config"),
            patch.object(services.audio_extract, "needs_extraction", return_value=True),
            patch.object(
                services.audio_extract,
                "extract_speech_audio",
                new_callable=AsyncMock,
                return_value=small_audio,
            ) as extract,
            patch.object(services, "submit_bytes", new_callable=AsyncMock) as submit,
            patch.object(services, "is_gdrive_url", return_value=True),
        ):
            submit.return_value = MagicMock(id="job", status="queued")
            try:
                await services._process_single_job(task, sync=False)
            except Exception:  # noqa: BLE001 - only the upload hand-off matters
                pass

        extract.assert_awaited_once()
        assert submit.await_args.args[1] is small_audio
        assert submit.await_args.kwargs == {"sniff_type": False, "suffix": ".mp3"}

    def test_threshold(self) -> None:
        from apps.transcribe import audio_extract

        assert not audio_extract.needs_extraction(50 * 1024 * 1024)
        assert audio_extract.needs_extraction(1024, "video/mp4")  # any video
        assert not audio_extract.needs_extraction(1024, "audio/mpeg")
        assert audio_extract.needs_extraction(1_367_083_931)
