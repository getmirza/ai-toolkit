"""
Delete the audio we upload to Soniox once its task is settled.

Source: 2026-11-03, the Soniox account held 252 uploaded files (1.6 GB, the
oldest from 2026-10-05) and none had ever been deleted: the SDK uploads to
``/v1/files`` and never removes anything, and account storage is limited.

Rules:
  * Every upload made for a task is written down on the task
    (``meta_data.soniox_file_ids``) before the task is saved.
  * When the task is settled (result or error saved, or a late webhook for an
    already finished task) every recorded file is deleted.
  * Best effort: a failed delete is logged and never changes the result. The
    one-off ``scripts/cleanup_soniox_files.py`` sweeps whatever is left.
"""

from __future__ import annotations

import asyncio
import logging

from .models import TranscribeTask

logger = logging.getLogger(__name__)

FILES_KEY = "soniox_file_ids"
DELETED_KEY = "soniox_files_deleted"
# Written by the bytes retry (download_retry) before this module existed.
_RETRY_KEY = "soniox_bytes_retry"
DELETE_TIMEOUT_S = 15.0


def remember(task: TranscribeTask, file_id: str | None) -> None:
    """Note an uploaded file on the task; the caller saves the task."""
    if not isinstance(file_id, str) or not file_id:
        return
    meta = dict(task.meta_data or {})
    files = [str(f) for f in meta.get(FILES_KEY) or [] if f]
    if file_id not in files:
        files.append(file_id)
    meta[FILES_KEY] = files
    task.meta_data = meta


def uploaded(task: TranscribeTask) -> list[str]:
    """Return every file uploaded for this task that is not deleted yet."""
    meta = task.meta_data or {}
    files = [str(f) for f in meta.get(FILES_KEY) or [] if f]
    retry = meta.get(_RETRY_KEY)
    if isinstance(retry, dict) and retry.get("file_id"):
        retry_file = str(retry["file_id"])
        if not retry.get("file_deleted") and retry_file not in files:
            files.append(retry_file)
    deleted = {str(f) for f in meta.get(DELETED_KEY) or []}
    return [f for f in files if f not in deleted]


async def delete_file(file_id: str) -> bool:
    """Delete one Soniox file; ``True`` when it is gone. Never raises."""
    from . import services

    try:
        await asyncio.wait_for(
            services.get_soniox_client().delete_file_async(file_id),
            timeout=DELETE_TIMEOUT_S,
        )
    except Exception:
        logger.warning("soniox_file_delete failed file=%s", file_id, exc_info=True)
        return False
    return True


async def delete_job_file(job: object) -> None:
    """Delete the upload behind a finished job, if it had one. Never raises."""
    file_id = getattr(job, "file_id", None)
    if isinstance(file_id, str) and file_id:
        await delete_file(file_id)


async def _mark_deleted(task: TranscribeTask, file_ids: list[str]) -> None:
    meta = dict(task.meta_data or {})
    meta[DELETED_KEY] = sorted({*(meta.get(DELETED_KEY) or []), *file_ids})
    task.meta_data = meta
    # Atomic, so a concurrent save of another copy cannot drop the record.
    await TranscribeTask.get_pymongo_collection().update_one(
        {"uid": task.uid, "meta_data": {"$type": "object"}},
        {"$addToSet": {f"meta_data.{DELETED_KEY}": {"$each": file_ids}}},
    )


async def delete_for_task(task: TranscribeTask) -> None:
    """Delete every file uploaded for a settled task. Never raises."""
    try:
        pending = uploaded(task)
    except Exception:
        logger.warning("soniox_file_delete bad record task=%s", task.uid)
        return
    if not pending:
        return
    deleted = [file_id for file_id in pending if await delete_file(file_id)]
    if not deleted:
        return
    logger.info("soniox_file_delete task=%s files=%s", task.uid, deleted)
    try:
        await _mark_deleted(task, deleted)
    except Exception:
        logger.warning("soniox_file_delete record failed task=%s", task.uid)
