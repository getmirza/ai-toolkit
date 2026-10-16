"""Transcribe task model definition."""

import logging

from fastapi_mongo_base.models import TenantUserEntity
from fastapi_mongo_base.tasks import TaskStatusEnum

from .schemas import TranscribeTaskSchema


class TranscribeTask(TenantUserEntity, TranscribeTaskSchema):
    """Transcription task entity for converting audio to text."""

    async def start_processing(self, **_kwargs: object) -> None:
        """Start processing the transcription task asynchronously."""
        from . import services

        self.task_status = TaskStatusEnum.processing
        try:
            await services.process_transcribe(
                self,
                force_restart=bool(_kwargs.get("force_restart")),
                sync=bool(_kwargs.get("sync")),
            )
        except Exception as exc:
            # Source: 2026-10-16 logs/DB, 15 tasks stuck in "draft" after a start
            # failure. Persist the error so clients stop polling a dead task.
            logging.exception("Transcription start failed for %s", self.uid)
            await services.save_error(self, f"start_failed:{type(exc).__name__}")
