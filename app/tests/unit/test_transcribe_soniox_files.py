"""
Files we upload to Soniox are deleted once their task is settled.

Source: 2026-11-03, the Soniox account held 252 uploaded files (1.6 GB) that
nobody had ever deleted; account storage is limited.
"""

import base64
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi_mongo_base.tasks import TaskStatusEnum
from soniox.types import TranscriptionJobStatus, TranscriptionWebhook

from apps.openai_compat import audio as openai_audio
from apps.transcribe import chunker_ffmpeg as chunker
from apps.transcribe import hedge, services, soniox_files
from apps.transcribe.models import TranscribeTask
from scripts import cleanup_soniox_files as cleanup

DATA_URL = "data:audio/ogg;base64," + base64.b64encode(b"OggS" * 8).decode()


def _job(job_id: str, status: TranscriptionJobStatus, file_id: str | None = None):
    return SimpleNamespace(
        id=job_id,
        status=status,
        file_id=file_id,
        error_message="Audio is corrupted",
        audio_duration_ms=60_000,
    )


def _soniox(*jobs: SimpleNamespace) -> MagicMock:
    by_id = {job.id: job for job in jobs}
    client = MagicMock()
    client.get_transcription_job_async = AsyncMock(
        side_effect=lambda job_id: by_id[job_id]
    )
    client.transcribe_file_async = AsyncMock(
        return_value=_job("job-1", TranscriptionJobStatus.QUEUED, "file-1")
    )
    client.delete_file_async = AsyncMock()
    client.get_transcription_result_async = AsyncMock(
        return_value=MagicMock(text="متن", tokens=[])
    )
    return client


async def _task(db: None, **extra: object) -> TranscribeTask:
    return await TranscribeTask.create_item({
        "user_id": "u1", "tenant_id": "t1", "file_url": DATA_URL,
        "provider": "soniox", "audio_duration_seconds": 60.0, **extra,
    })  # fmt: skip


async def _submitted(db: None, client: MagicMock) -> TranscribeTask:
    """Send a data: URL task to Soniox the way production does."""
    task = await _task(db)
    with (
        patch.object(services, "get_soniox_client", return_value=client),
        patch.object(services.diarizer, "start"),
        patch.object(hedge, "schedule"),
    ):
        await services._process_single_job(task, sync=False)
    return await TranscribeTask.find_one({"uid": task.uid})


async def test_bytes_upload_is_recorded_on_the_task(db: None) -> None:
    client = _soniox()
    stored = await _submitted(db, client)

    client.transcribe_file_async.assert_awaited_once()
    assert stored.transcription_job_id == "job-1"
    assert stored.meta_data[soniox_files.FILES_KEY] == ["file-1"]
    client.delete_file_async.assert_not_awaited()  # the job still needs it


async def test_result_saved_deletes_the_upload(db: None) -> None:
    client = _soniox(_job("job-1", TranscriptionJobStatus.COMPLETED, "file-1"))
    task = await _submitted(db, client)
    meter = AsyncMock(return_value=MagicMock(amount=1.0, uid="usage-1"))
    with (
        patch.object(services, "get_soniox_client", return_value=client),
        patch.object(services.finance, "meter_cost", meter),
        patch.object(
            services, "maybe_structure_long_transcript", AsyncMock(return_value=None)
        ),
        patch.object(services.diarizer, "follow_up"),
    ):
        out = await services.process_transcription_webhook(
            task,
            TranscriptionWebhook(id="job-1", status=TranscriptionJobStatus.COMPLETED),
        )
        # A repeated webhook does not delete again.
        await services.process_transcription_webhook(
            await TranscribeTask.find_one({"uid": task.uid}),
            TranscriptionWebhook(id="job-1", status=TranscriptionJobStatus.COMPLETED),
        )

    assert out.task_status == TaskStatusEnum.completed
    assert out.result
    client.delete_file_async.assert_awaited_once_with("file-1")
    stored = await TranscribeTask.find_one({"uid": task.uid})
    assert stored.meta_data[soniox_files.DELETED_KEY] == ["file-1"]


async def test_error_saved_deletes_the_upload(db: None) -> None:
    client = _soniox(_job("job-1", TranscriptionJobStatus.ERROR, "file-1"))
    task = await _submitted(db, client)
    with patch.object(services, "get_soniox_client", return_value=client):
        out = await services.process_error_webhook(
            task, "Transcription job status is error"
        )

    assert out.task_status == TaskStatusEnum.error
    assert out.failure_code == "soniox_job_failed"
    client.delete_file_async.assert_awaited_once_with("file-1")


async def test_late_webhook_after_the_hedge_won_deletes_the_upload(db: None) -> None:
    client = _soniox(_job("job-1", TranscriptionJobStatus.COMPLETED, "file-1"))
    task = await _submitted(db, client)
    # Shenava delivered first; Soniox's job finishes afterwards.
    task.task_status = TaskStatusEnum.completed
    task.completion_claim = hedge.SHENAVA
    await task.save()
    with patch.object(services, "get_soniox_client", return_value=client):
        await services.process_transcription_webhook(
            task,
            TranscriptionWebhook(id="job-1", status=TranscriptionJobStatus.COMPLETED),
        )
    client.delete_file_async.assert_awaited_once_with("file-1")


async def test_failed_delete_never_changes_the_result(db: None) -> None:
    client = _soniox(_job("job-1", TranscriptionJobStatus.ERROR, "file-1"))
    client.delete_file_async = AsyncMock(side_effect=httpx.ConnectError("down"))
    task = await _submitted(db, client)
    with patch.object(services, "get_soniox_client", return_value=client):
        out = await services.process_error_webhook(
            task, "Transcription job status is error"
        )

    assert out.task_status == TaskStatusEnum.error
    stored = await TranscribeTask.find_one({"uid": task.uid})
    assert stored.task_status == TaskStatusEnum.error
    # Not marked deleted, so the cleanup sweep still sees it as leftover.
    assert soniox_files.uploaded(stored) == ["file-1"]


async def test_task_without_uploads_calls_soniox_for_nothing(db: None) -> None:
    client = _soniox()
    task = await _task(db, file_url="https://example.com/a.mp3")
    with patch.object(services, "get_soniox_client", return_value=client):
        await services.save_error(task, "transcription_timeout")
    client.delete_file_async.assert_not_awaited()


def test_files_from_the_older_bytes_retry_record_are_included() -> None:
    task = MagicMock(meta_data={"soniox_bytes_retry": {"file_id": "file-2"}})
    assert soniox_files.uploaded(task) == ["file-2"]
    task.meta_data["soniox_bytes_retry"]["file_deleted"] = True
    assert soniox_files.uploaded(task) == []


def test_only_real_file_ids_are_recorded() -> None:
    task = MagicMock(meta_data=None)
    soniox_files.remember(task, MagicMock())  # a mocked job's attribute
    soniox_files.remember(task, None)
    assert task.meta_data is None
    soniox_files.remember(task, "file-1")
    soniox_files.remember(task, "file-1")
    assert task.meta_data == {soniox_files.FILES_KEY: ["file-1"]}


@pytest.mark.parametrize("finished", [TranscriptionJobStatus.COMPLETED, "error"])
async def test_each_chunk_upload_is_deleted(finished: object) -> None:
    chunk = chunker.AudioChunk(
        chunk_id=0,
        start_ms=0,
        end_ms=1000,
        file_path=Path("/tmp/c.wav"),
        duration_ms=1000,
    )
    client = _soniox()
    client.transcribe_file_async = AsyncMock(
        return_value=_job("job-c", TranscriptionJobStatus.QUEUED, "file-c")
    )
    wait = AsyncMock(
        return_value=_job("job-c", TranscriptionJobStatus.COMPLETED)
        if finished == TranscriptionJobStatus.COMPLETED
        else _job("job-c", TranscriptionJobStatus.ERROR)
    )
    with (
        patch.object(services, "get_soniox_client", return_value=client),
        patch.object(services, "_wait_for_job_completion", wait),
        patch.object(services, "_build_transcription_config", return_value=None),
    ):
        try:
            await services._transcribe_chunks(MagicMock(), MagicMock(chunks=[chunk]))
        except services.TranscriptionJobError:
            assert finished == "error"
    client.delete_file_async.assert_awaited_once_with("file-c")


async def test_openai_compat_soniox_upload_is_deleted() -> None:
    client = _soniox()
    client.transcribe_file_async = AsyncMock(
        return_value=_job("job-o", TranscriptionJobStatus.QUEUED, "file-o")
    )
    done = _job("job-o", TranscriptionJobStatus.COMPLETED)
    with (
        patch.object(openai_audio, "_provider_credential"),
        patch.object(
            openai_audio.catalog_api, "list_models", AsyncMock(return_value={})
        ),
        patch.object(openai_audio, "_has_capability", return_value=True),
        patch.object(openai_audio, "_probe_audio_duration", AsyncMock(return_value=6)),
        patch.object(openai_audio.finance, "check_quota_or_error", AsyncMock()),
        patch.object(openai_audio.finance, "meter_cost", AsyncMock()),
        patch.object(services, "get_soniox_client", return_value=client),
        patch.object(openai_audio, "_poll_transcription", AsyncMock(return_value=done)),
    ):
        out = await openai_audio.create_transcription(
            b"RIFF", filename="a.wav", user_id="u1"
        )
    assert out["text"] == "متن"
    client.delete_file_async.assert_awaited_once_with("file-o")


# --- one-off backlog cleanup -------------------------------------------------

NOW = datetime(2026, 11, 3, 12, tzinfo=UTC)


def _file(file_id: str, hours_old: float | None) -> dict:
    created = (
        None
        if hours_old is None
        else (NOW - timedelta(hours=hours_old)).isoformat().replace("+00:00", "Z")
    )
    return {"id": file_id, "size": 1000, "created_at": created}


def test_cleanup_keeps_files_a_running_job_or_a_new_upload_needs() -> None:
    files = [
        _file("old-done", 48),
        _file("old-running", 48),
        _file("old-queued", 48),
        _file("fresh", 1),
        _file("no-date", None),
        _file("old-errored", 30),
    ]
    transcriptions = [
        {"file_id": "old-done", "status": "completed"},
        {"file_id": "old-running", "status": "processing"},
        {"file_id": "old-queued", "status": "queued"},
        {"file_id": "old-errored", "status": "error"},
        {"file_id": None, "status": "processing"},  # a URL job
    ]
    deletable, kept = cleanup.pick_deletable(
        files, transcriptions, now=NOW, min_age=timedelta(hours=6)
    )
    assert [f["id"] for f in deletable] == ["old-done", "old-errored"]
    assert kept == {"in_use": 2, "too_new": 2}


async def test_cleanup_reads_every_page_and_tolerates_missing_files() -> None:
    pages = {
        None: {"files": [{"id": "a"}], "next_page_cursor": "c2"},
        "c2": {"files": [{"id": "b"}], "next_page_cursor": None},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            code = 404 if request.url.path.endswith("/b") else 200
            if request.url.path.endswith("/x"):
                code = 500
            return httpx.Response(code)
        return httpx.Response(200, json=pages[request.url.params.get("cursor")])

    async with httpx.AsyncClient(
        base_url="https://soniox.test", transport=httpx.MockTransport(handler)
    ) as http:
        files = await cleanup.list_all(http, "/v1/files", "files")
        assert [f["id"] for f in files] == ["a", "b"]
        assert await cleanup.delete_all(http, [*files, {"id": "x"}]) == (2, 1)
