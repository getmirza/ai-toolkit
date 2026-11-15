"""Transcribe task model definition."""

import logging
from typing import ClassVar

from fastapi_mongo_base.models import TenantUserEntity
from fastapi_mongo_base.tasks import TaskStatusEnum
from pymongo import ASCENDING, IndexModel

from server.config import Settings

from .schemas import TranscribeTaskSchema


class TranscribeTask(TenantUserEntity, TranscribeTaskSchema):
    """Transcription task entity for converting audio to text."""

    # create_and_start_task passes ``blocking=True`` only to models that opt in.
    accepts_blocking_hint: ClassVar[bool] = True
    # Base64 / data-URL input is moved to Media on create (utils/inline_source.py).
    offload_inline_source: ClassVar[bool] = True
    # An Idempotency-Key header makes a repeated create return the first task
    # (utils/task_routes.py). The index keeps one task per key even under a race.
    accepts_idempotency_key: ClassVar[bool] = True

    class Settings(TenantUserEntity.Settings):
        """Beanie settings: the default collection plus one task per idempotency key."""

        # The base Settings is abstract; inheriting that would drop this model from
        # the startup model discovery (fastapi_mongo_base.db.mongo).
        __abstract__ = False
        name = "TranscribeTask"
        indexes: ClassVar[list[IndexModel]] = [
            *TenantUserEntity.Settings.indexes,
            # The stored key already holds tenant and user (task_routes.scoped_key).
            # Sparse: tasks without a key are not in the index.
            IndexModel(
                [("idempotency_key", ASCENDING)],
                unique=True,
                sparse=True,
                name="one_task_per_idempotency_key",
            ),
        ]

    @classmethod
    def can_restart_stale_draft(cls) -> bool:
        """
        Say if a replayed draft task may be started (utils/task_routes.py).

        With the queue on, start_processing leaves "draft" at once, so a draft a
        minute old was never started. With it off, start_now may keep "draft"
        while it downloads, so a restart could run the task twice.
        """
        return Settings.transcribe_queue_enabled

    @property
    def webhook_exclude_fields(self) -> set[str]:
        """Keep subtitle and segment data out of the webhook payload (it is large)."""
        return {"subtitle_cues", "subtitle_exports", "segments"} | (
            self.inline_source_exclude()
        )

    async def start_processing(self, **kwargs: object) -> None:
        """Queue the task for submission, or start it now when the queue is off."""
        if kwargs.get("sync") or not Settings.transcribe_queue_enabled:
            await self.start_now(**kwargs)
            return
        from . import queue_worker

        # Persist the state before enqueueing: a worker may claim the job at once.
        self.task_status = TaskStatusEnum.init
        self.processing_phase = "queued"
        await self.update_and_emit(
            task_report="Queued for transcription", processing_phase="queued"
        )
        worker = queue_worker.get_worker()
        # A batch task never holds its caller: it waits for free capacity.
        blocking = bool(kwargs.get("blocking")) and self.lane != "batch"
        from utils.task_limits import resolve_limit

        limit, _source = await resolve_limit(self)
        await worker.submit(queue_worker.make_job(self, blocking=blocking, limit=limit))
        if blocking:
            await worker.wait_submitted(self.uid)

    async def start_now(self, **kwargs: object) -> None:
        """Start processing the transcription task immediately."""
        from . import services

        self.task_status = TaskStatusEnum.processing
        try:
            await services.process_transcribe(
                self,
                force_restart=bool(kwargs.get("force_restart")),
                sync=bool(kwargs.get("sync")),
            )
        except Exception as exc:
            # Source: 2026-10-16 logs/DB, 15 tasks stuck in "draft" after a start
            # failure. Persist the error so clients stop polling a dead task.
            logging.exception("Transcription start failed for %s", self.uid)
            await services.save_error(self, f"start_failed:{type(exc).__name__}")
