"""
Soniox could not download our own file: the task is sent once more as bytes.

Source: 2026-11-03, four long Qalam recordings ended in error with
"File download failed: ... Read timed out. (read timeout=30)".
"""

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from io import BytesIO
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi_mongo_base.tasks import TaskStatusEnum
from soniox.types import TranscriptionJobStatus, TranscriptionWebhook

from apps.transcribe import download_retry, hedge, reconciler, services
from apps.transcribe.models import TranscribeTask

PUBLIC = "https://getmirza.ir/api/media/v1/f/01a19fb9-13d1/جلسه.m4a"
INTERNAL = "http://media:8000/api/media/v1/f/01a19fb9-13d1"
TIMEOUT = (
    "File download failed: IPBlockingHTTPSConnectionPool(host='mirza.uln.me', "
    "port=443): Read timed out. (read timeout=30)"
)


@pytest.fixture(autouse=True)
def media_hosts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        services.Settings, "media_base_url", "http://media:8000/api/media/v1/"
    )
    monkeypatch.setattr(services.Settings, "root_url", "mirza.uln.me")


async def _task(db: None, file_url: str = PUBLIC, **extra: object) -> TranscribeTask:
    task = await TranscribeTask.create_item({
        "user_id": "u1", "tenant_id": "t1", "file_url": file_url,
        "provider": "soniox", "audio_duration_seconds": 4369.0, **extra,
    })  # fmt: skip
    task.task_status = TaskStatusEnum.processing
    task.transcription_job_id = "job-1"
    await task.save()
    return task


def _job(
    job_id: str, status: TranscriptionJobStatus, error: str | None = None
) -> MagicMock:
    job = MagicMock()
    job.id = job_id
    job.status = status
    job.error_message = error
    job.file_id = None
    job.audio_duration_ms = 4369000
    return job


def _soniox(*jobs: MagicMock) -> MagicMock:
    """Build a Soniox client that looks jobs up by id; an upload starts job-2."""
    by_id = {job.id: job for job in jobs}
    client = MagicMock()
    client.get_transcription_job_async = AsyncMock(
        side_effect=lambda job_id: by_id[job_id]
    )
    uploaded = _job("job-2", TranscriptionJobStatus.QUEUED)
    uploaded.file_id = "file-2"
    client.transcribe_file_async = AsyncMock(return_value=uploaded)
    client.transcribe_url_async = AsyncMock()
    client.delete_file_async = AsyncMock()
    client.get_transcription_result_async = AsyncMock(
        return_value=MagicMock(text="متن جلسه", tokens=[])
    )
    return client


@contextmanager
def _patched(client: MagicMock, storage: AsyncMock) -> Iterator[None]:
    with (
        patch.object(services, "get_soniox_client", return_value=client),
        patch.object(download_retry, "download_by_storage_uri", storage),
    ):
        yield


@pytest.mark.parametrize(
    ("url", "uid"),
    [
        (PUBLIC, "01a19fb9-13d1"),  # what the Qalam app sends
        (INTERNAL, "01a19fb9-13d1"),  # what the bot sends
        ("https://mirza.uln.me/api/media/v1/f/abc/x.ogg", "abc"),
        ("https://evil.example/api/media/v1/f/abc/x.ogg", None),  # not ours
        ("https://getmirza.ir/api/media/v1/f/../secret", None),
        ("data:audio/ogg;base64,AAAA", None),
        (None, None),
    ],
)
def test_only_our_own_media_files_are_read(url: str | None, uid: str | None) -> None:
    assert download_retry.own_media_uid(url) == uid


async def test_download_failure_is_retried_once_as_bytes(db: None) -> None:
    task = await _task(db)
    client = _soniox(_job("job-1", TranscriptionJobStatus.ERROR, TIMEOUT))
    storage = AsyncMock(return_value=b"M4A" * 10)
    with _patched(client, storage):
        out = await services.process_error_webhook(
            task, "Transcription job status is error"
        )

    # Read through internal Media by uid, never the public URL.
    storage.assert_awaited_once_with("media:01a19fb9-13d1")
    client.transcribe_file_async.assert_awaited_once()
    client.transcribe_url_async.assert_not_awaited()
    assert out.task_status == TaskStatusEnum.processing
    stored = await TranscribeTask.find_one({"uid": task.uid})
    assert stored.task_status == TaskStatusEnum.processing
    assert stored.transcription_job_id == "job-2"
    record = stored.meta_data[download_retry.META_KEY]
    assert record["replaced_job"] == "job-1"
    assert record["status"] == "submitted"
    assert record["file_id"] == "file-2"
    assert record["bytes"] == 30


async def test_two_error_webhooks_send_the_file_only_once(db: None) -> None:
    task = await _task(db)
    failed = _job("job-1", TranscriptionJobStatus.ERROR, TIMEOUT)
    client = _soniox(failed)
    storage = AsyncMock(return_value=b"M4A")
    copy = await TranscribeTask.find_one({"uid": task.uid})
    with _patched(client, storage):
        results = await asyncio.gather(
            download_retry.retry_as_bytes(task, failed),
            download_retry.retry_as_bytes(copy, failed),
        )
    assert sorted(results) == [False, True]
    client.transcribe_file_async.assert_awaited_once()


async def test_late_error_about_the_replaced_job_is_ignored(db: None) -> None:
    task = await _task(db)
    client = _soniox(
        _job("job-1", TranscriptionJobStatus.ERROR, TIMEOUT),
        _job("job-2", TranscriptionJobStatus.PROCESSING),
    )
    storage = AsyncMock(return_value=b"M4A")
    with _patched(client, storage):
        await services.process_error_webhook(task, "Transcription job status is error")
        task = await TranscribeTask.find_one({"uid": task.uid})
        # Soniox re-delivers the old job's error webhook.
        out = await services.process_transcription_webhook(
            task, TranscriptionWebhook(id="job-1", status=TranscriptionJobStatus.ERROR)
        )
        # And an error webhook without a job id while job-2 still runs.
        out = await services.process_error_webhook(
            out, "Transcription job status is error"
        )

    assert out.task_status == TaskStatusEnum.processing
    client.transcribe_file_async.assert_awaited_once()


async def test_retry_success_is_billed_once_and_the_copy_deleted(db: None) -> None:
    task = await _task(db)
    client = _soniox(
        _job("job-1", TranscriptionJobStatus.ERROR, TIMEOUT),
        _job("job-2", TranscriptionJobStatus.COMPLETED),
    )
    storage = AsyncMock(return_value=b"M4A")
    meter = AsyncMock(return_value=MagicMock(amount=7.0, uid="usage-1"))
    with (
        _patched(client, storage),
        patch.object(services.finance, "meter_cost", meter),
        patch.object(
            services, "maybe_structure_long_transcript", AsyncMock(return_value=None)
        ),
        patch.object(services.diarizer, "follow_up"),
    ):
        await services.process_error_webhook(task, "Transcription job status is error")
        task = await TranscribeTask.find_one({"uid": task.uid})
        out = await services.process_transcription_webhook(
            task,
            TranscriptionWebhook(id="job-2", status=TranscriptionJobStatus.COMPLETED),
        )
        # A duplicate result webhook bills nothing more.
        await services.process_transcription_webhook(
            await TranscribeTask.find_one({"uid": task.uid}),
            TranscriptionWebhook(id="job-2", status=TranscriptionJobStatus.COMPLETED),
        )

    assert out.task_status == TaskStatusEnum.completed
    meter.assert_awaited_once()
    assert meter.await_args.kwargs["meta_data"]["job_id"] == "job-2"
    client.delete_file_async.assert_awaited_once_with("file-2")


async def test_retry_job_failing_too_saves_the_error(db: None) -> None:
    task = await _task(db)
    client = _soniox(
        _job("job-1", TranscriptionJobStatus.ERROR, TIMEOUT),
        _job("job-2", TranscriptionJobStatus.ERROR, "Audio is corrupted"),
    )
    storage = AsyncMock(return_value=b"M4A")
    with _patched(client, storage):
        await services.process_error_webhook(task, "Transcription job status is error")
        task = await TranscribeTask.find_one({"uid": task.uid})
        out = await services.process_error_webhook(
            task, "Transcription job status is error"
        )

    assert out.task_status == TaskStatusEnum.error
    assert out.failure_code == "soniox_job_failed"
    client.transcribe_file_async.assert_awaited_once()
    client.delete_file_async.assert_awaited_once_with("file-2")


async def test_third_party_url_is_not_fetched_by_us(db: None) -> None:
    task = await _task(db, file_url="https://files.example.com/meeting.m4a")
    client = _soniox(_job("job-1", TranscriptionJobStatus.ERROR, TIMEOUT))
    storage = AsyncMock()
    with _patched(client, storage):
        out = await services.process_error_webhook(
            task, "Transcription job status is error"
        )

    storage.assert_not_awaited()
    client.transcribe_file_async.assert_not_awaited()
    assert out.task_status == TaskStatusEnum.error
    assert out.failure_code == "soniox_file_download_failed"


async def test_other_soniox_errors_are_not_retried(db: None) -> None:
    task = await _task(db)
    client = _soniox(_job("job-1", TranscriptionJobStatus.ERROR, "Audio is corrupted"))
    storage = AsyncMock()
    with _patched(client, storage):
        out = await services.process_error_webhook(
            task, "Transcription job status is error"
        )

    storage.assert_not_awaited()
    assert out.task_status == TaskStatusEnum.error
    assert out.failure_code == "soniox_job_failed"


async def test_invalid_audio_is_reencoded_and_retried_once(db: None) -> None:
    task = await _task(db)
    invalid = "Invalid audio file: Error analyzing the file."
    client = _soniox(_job("job-1", TranscriptionJobStatus.ERROR, invalid))
    storage = AsyncMock(return_value=b"MP3-IN-WAV")
    reencode = AsyncMock(return_value=BytesIO(b"CLEAN-MP3"))
    with (
        _patched(client, storage),
        patch("apps.transcribe.audio_extract.extract_speech_audio", reencode),
    ):
        out = await services.process_error_webhook(
            task, "Transcription job status is error"
        )

    reencode.assert_awaited_once()
    sent = client.transcribe_file_async.await_args.args[0]
    assert sent.endswith(".mp3")
    assert out.task_status == TaskStatusEnum.processing
    stored = await TranscribeTask.find_one({"uid": task.uid})
    assert stored.meta_data[download_retry.META_KEY]["bytes"] == len(b"CLEAN-MP3")


async def test_failed_upload_keeps_todays_error(db: None) -> None:
    task = await _task(db)
    client = _soniox(_job("job-1", TranscriptionJobStatus.ERROR, TIMEOUT))
    client.transcribe_file_async = AsyncMock(side_effect=RuntimeError("upload broke"))
    storage = AsyncMock(return_value=b"M4A")
    with _patched(client, storage):
        out = await services.process_error_webhook(
            task, "Transcription job status is error"
        )

    assert out.task_status == TaskStatusEnum.error
    assert out.failure_code == "soniox_file_download_failed"
    stored = await TranscribeTask.find_one({"uid": task.uid})
    assert stored.meta_data[download_retry.META_KEY]["status"] == "failed"


async def test_error_held_while_the_hedge_runs_is_not_retried_yet(db: None) -> None:
    task = await _task(db)
    client = _soniox(_job("job-1", TranscriptionJobStatus.ERROR, TIMEOUT))
    storage = AsyncMock()
    hedge.running.add(task.uid)
    try:
        with _patched(client, storage):
            await services.process_error_webhook(
                task, "Transcription job status is error"
            )
    finally:
        hedge.running.discard(task.uid)
    storage.assert_not_awaited()


async def test_reconciler_retries_a_download_failure(db: None) -> None:
    task = await _task(db)
    client = _soniox(_job("job-1", TranscriptionJobStatus.ERROR, TIMEOUT))
    storage = AsyncMock(return_value=b"M4A")
    with _patched(client, storage):
        outcome = await reconciler.reconcile_task(task)

    assert outcome == "pending"
    stored = await TranscribeTask.find_one({"uid": task.uid})
    assert stored.transcription_job_id == "job-2"
    assert stored.task_status == TaskStatusEnum.processing


async def test_delete_file_tolerates_an_already_missing_file() -> None:
    response = MagicMock(status_code=404)
    http = MagicMock()
    http.delete = AsyncMock(return_value=response)
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=http)
    cm.__aexit__ = AsyncMock(return_value=None)
    inner = MagicMock()
    inner._get_async_client = MagicMock(return_value=cm)
    with patch.object(services.LazySonioxClient, "_client", return_value=inner):
        await services.soniox.delete_file_async("file-2")
    http.delete.assert_awaited_once_with("/v1/files/file-2")
    response.raise_for_status.assert_not_called()


async def test_invalid_audio_after_download_retry_still_reencodes(db: None) -> None:
    task = await _task(db)
    # First failure: download timeout -> bytes retry (job-2).
    client = _soniox(_job("job-1", TranscriptionJobStatus.ERROR, TIMEOUT))
    with _patched(client, AsyncMock(return_value=b"MP3-IN-WAV")):
        task = await services.process_error_webhook(
            task, "Transcription job status is error"
        )
    assert task.task_status == TaskStatusEnum.processing
    # Second failure on the bytes job: invalid audio -> one re-encode.
    client2 = _soniox(
        _job(
            task.transcription_job_id,
            TranscriptionJobStatus.ERROR,
            "Invalid audio file: x",
        )
    )
    reencode = AsyncMock(return_value=BytesIO(b"CLEAN-MP3"))
    with (
        _patched(client2, AsyncMock(return_value=b"MP3-IN-WAV")),
        patch("apps.transcribe.audio_extract.extract_speech_audio", reencode),
    ):
        out = await services.process_error_webhook(
            task, "Transcription job status is error"
        )
    reencode.assert_awaited_once()
    assert out.task_status == TaskStatusEnum.processing
