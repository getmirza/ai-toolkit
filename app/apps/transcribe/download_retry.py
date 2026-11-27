"""
Soniox could not download our own file: send the same task once as bytes.

Source: 2026-11-03, four long Qalam recordings (36 and 73 min, 35 and 71 MB)
failed with ``File download failed: ...(host='mirza.uln.me')... Read timed
out. (read timeout=30)``. Media answered 200 to every Soniox attempt; the
stall was on the public path (edge -> our server -> Soniox), and the same
files went through an hour later. Our side reads the file from storage (71 MB
in 3 s) and uploads it to Soniox (71 MB in 4 s), a path that does not depend
on the public edge.

The same single retry covers "Invalid audio file": Soniox cannot read the
container (2026-11-27: a 2.75 h mp3 stored inside a WAV wrapper, which ffmpeg
reads fine). The file is then re-encoded to speech mp3 before the upload.

Rules:
  * Only our own Media files, read by storage uid (never through the public
    edge). A user-supplied third-party URL is never fetched here (SSRF).
  * Once per task: an atomic update records the retry, so a repeated error
    webhook or the reconciler cannot send the file twice.
  * No double charge: the failed job transcribed nothing, and billing still
    happens once, when the result webhook claims the task.
  * The copy uploaded to Soniox is deleted once the task is settled
    (``soniox_files``, which ``submit_bytes`` tells about the upload).
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from io import BytesIO

from fastapi_mongo_base.tasks import TaskStatusEnum
from soniox.types import TranscriptionJob

from utils.integrations.media import (
    download_by_storage_uri,
    internal_media_file_uid,
    internal_media_url,
    media_storage_uri,
)

from .models import TranscribeTask

logger = logging.getLogger(__name__)

DOWNLOAD_FAILED = "soniox_file_download_failed"
META_KEY = "soniox_bytes_retry"
_DONE = [TaskStatusEnum.completed.value, TaskStatusEnum.error.value]


def is_download_failure(error_message: str | None) -> bool:
    """Tell whether a Soniox job error means it could not fetch the file."""
    return "download failed" in (error_message or "").lower()


def is_invalid_audio(error_message: str | None) -> bool:
    """Tell whether a Soniox job error means it cannot read the audio container."""
    return "invalid audio file" in (error_message or "").lower()


def own_media_uid(file_url: object) -> str | None:
    """
    Return the Media file uid when ``file_url`` is one of our own uploads.

    Accepts the public form (``https://getmirza.ir/api/media/v1/f/<uid>/x``,
    what the Qalam app sends) and the internal one (``http://media:8000/...``).
    Any other host gives ``None``.
    """
    if not isinstance(file_url, str):
        return None
    return internal_media_file_uid(internal_media_url(file_url))


def _record(task: TranscribeTask) -> dict[str, object]:
    record = (task.meta_data or {}).get(META_KEY)
    return record if isinstance(record, dict) else {}


def replaced_job(task: TranscribeTask) -> str | None:
    """Return the failed job id this task replaced with a bytes upload."""
    job_id = _record(task).get("replaced_job")
    return str(job_id) if job_id else None


def _event(task: TranscribeTask, status: str, detail: str) -> None:
    try:
        from apps.trace.services import emit

        emit(
            "transcribe.soniox_bytes_retry",
            trace_id=(task.meta_data or {}).get("trace_id"),
            status=status,
            refs=[f"task:{task.uid}"],
            detail=detail,
        )
    except Exception:
        logger.debug("bytes retry trace event failed", exc_info=True)


async def _claim(
    task: TranscribeTask, failed_job_id: str, *, reencode: bool = False
) -> bool:
    """
    Atomically mark the retry as taken; only the first caller wins.

    A re-encode is a second, separate chance: a task that already took its
    download retry may still take one re-encode (once), because the bytes job
    can come back as "invalid audio" after the download retry.
    """
    collection = TranscribeTask.get_pymongo_collection()
    # "$set" on "meta_data.x" fails when meta_data is null.
    await collection.update_one(
        {"uid": task.uid, "meta_data": None}, {"$set": {"meta_data": {}}}
    )
    record = {
        "replaced_job": failed_job_id,
        "status": "started",
        "started_at": datetime.now(UTC).isoformat(),
        **({"reencode": True} if reencode else {}),
    }
    taken = f"meta_data.{META_KEY}.reencode" if reencode else f"meta_data.{META_KEY}"
    result = await collection.update_one(
        {
            "uid": task.uid,
            "transcription_job_id": failed_job_id,
            "task_status": {"$nin": _DONE},
            taken: {"$exists": False},
        },
        {"$set": {f"meta_data.{META_KEY}": record}},
    )
    if result.matched_count != 1:
        return False
    task.meta_data = {**(task.meta_data or {}), META_KEY: record}
    return True


async def _save_record(task: TranscribeTask, **fields: object) -> None:
    task.meta_data = {
        **(task.meta_data or {}),
        META_KEY: {**_record(task), **fields},
    }
    await task.save()


async def retry_as_bytes(task: TranscribeTask, failed_job: TranscriptionJob) -> bool:
    """
    Re-submit a task whose Soniox job could not download the file.

    Returns ``True`` when the task now waits on a new Soniox job (the caller
    must not save an error), ``False`` when the caller should fail as before.
    Never raises.
    """
    reencode = is_invalid_audio(failed_job.error_message)
    if not reencode and not is_download_failure(failed_job.error_message):
        return False
    file_uid = own_media_uid(task.file_url)
    if not file_uid:
        # Someone else's host: we do not fetch it ourselves.
        return False
    try:
        if not await _claim(task, failed_job.id, reencode=reencode):
            logger.info("soniox_bytes_retry skipped task=%s: already tried", task.uid)
            return False
    except Exception:
        logger.warning(
            "soniox_bytes_retry claim failed task=%s", task.uid, exc_info=True
        )
        return False

    from . import services

    logger.warning(
        "soniox_bytes_retry started task=%s failed_job=%s", task.uid, failed_job.id
    )
    _event(task, "start", f"soniox could not download job {failed_job.id}")
    try:
        audio = await download_by_storage_uri(media_storage_uri(file_uid))
        if reencode:
            from . import audio_extract

            audio = (await audio_extract.extract_speech_audio(BytesIO(audio))).read()
        size = len(audio)
        job = await services.submit_bytes(
            task, BytesIO(audio), sniff_type=False, suffix=".mp3" if reencode else None
        )
    except Exception as exc:
        logger.warning("soniox_bytes_retry failed task=%s", task.uid, exc_info=True)
        _event(task, "fail", f"bytes upload {type(exc).__name__}")
        try:
            await _save_record(task, status="failed", error=type(exc).__name__)
        except Exception:
            logger.warning("soniox_bytes_retry record failed task=%s", task.uid)
        return False

    task.transcription_job_id = job.id
    task.task_status = TaskStatusEnum.processing
    await _save_record(
        task,
        status="submitted",
        job=job.id,
        file_id=job.file_id,
        bytes=size,
        submitted_at=datetime.now(UTC).isoformat(),
    )
    logger.warning(
        "soniox_bytes_retry submitted task=%s job=%s bytes=%s", task.uid, job.id, size
    )
    _event(task, "ok", f"sent {size} bytes as job {job.id}")
    return True
