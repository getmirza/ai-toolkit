"""
Task fields for stored documents without colliding with entity ``user_id``.

``TaskMixin`` inherits ``TaskCreateFieldsMixin.user_id: str | None``, which is
incompatible with ``UserOwnedEntitySchema.user_id: str``. Stored task schemas
use this mixin instead of ``TaskMixin`` so Beanie models can still inherit
``TenantUserEntity``. Runtime methods delegate to ``TaskMixin``.
"""

import time
from collections.abc import Callable
from datetime import datetime
from typing import cast

from fastapi_mongo_base.i18n.timezone import serialize_response_datetime
from fastapi_mongo_base.tasks import (
    TaskLogRecord,
    TaskMixin,
    TaskReferenceList,
    TaskStatusEnum,
)
from pydantic import (
    BaseModel,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from utils import task_metrics, webhook_outbox
from utils.tracing import stamp_meta


def _as_task(task: object) -> TaskMixin:
    """Treat a stored task document as TaskMixin for delegated methods."""
    return cast(TaskMixin, task)


def _as_task_cls(cls: type[object]) -> type[TaskMixin]:
    """Treat a stored task class as TaskMixin for classmethod delegates."""
    return cast(type[TaskMixin], cls)


class StoredTaskMixin(BaseModel):
    """TaskMixin fields except ``user_id`` / ``meta_data`` (entity-owned)."""

    webhook_url: str | None = Field(
        None,
        description="URL to notify when the task completes",
    )
    webhook_custom_headers: dict | None = Field(
        None,
        description="Custom headers to send in webhook requests",
    )
    task_status: TaskStatusEnum = TaskStatusEnum.draft
    task_report: str | None = None
    task_progress: int = -1
    task_logs: list[TaskLogRecord] = Field(default_factory=list)
    task_references: TaskReferenceList | None = None
    task_start_at: datetime | None = None
    task_end_at: datetime | None = None
    task_order_score: int = 0
    # UTC timestamps, trace ID and attempt per lifecycle boundary
    # (see utils/task_metrics.py); written by save_and_emit.
    task_timeline: dict[str, str] | None = None
    content_cache_key: str | None = None
    content_source: str | None = None
    cache_source_uid: str | None = None
    # The client asked for a fresh run (refresh): reuse no earlier work.
    cache_refresh: bool = False

    @property
    def webhook_exclude_fields(self) -> set[str] | None:
        """Fields to exclude from webhook payload."""
        return None

    @property
    def webhook_include_fields(self) -> set[str] | None:
        """Fields to include in webhook payload."""
        return None

    @classmethod
    def get_queue_name(cls) -> str:
        """Get the queue name for this task class."""
        return f"{cls.__name__.lower()}_queue"

    @property
    def item_webhook_url(self) -> str:
        """Webhook URL for this task item."""
        item_url = getattr(self, "item_url", "")
        return f"{item_url}/webhook"

    @property
    def task_duration(self) -> object:
        """Calculate task duration in seconds."""
        if self.task_start_at:
            if self.task_end_at:
                return self.task_end_at - self.task_start_at
            from fastapi_mongo_base.utils import timezone

            return datetime.now(timezone.tz) - self.task_start_at
        return 0

    @field_validator("task_status", mode="before")
    @classmethod
    def validate_task_status(cls, value: object) -> object:
        """Validate and convert task status value."""
        if isinstance(value, str):
            return TaskStatusEnum(value)
        return value

    @field_serializer("task_status")
    def serialize_task_status(self, value: object) -> object:
        """Serialize task status to string."""
        if isinstance(value, TaskStatusEnum):
            return value.value
        return value

    @field_serializer("task_start_at", "task_end_at", when_used="json")
    def serialize_task_datetimes(self, dt: datetime | None) -> str | None:
        """Serialize task timestamps in the request timezone."""
        if dt is None:
            return None
        return serialize_response_datetime(dt)

    @model_validator(mode="before")
    @classmethod
    def _keep_request_trace(cls, data: object) -> object:
        """
        Build a new task under the active trace.

        Covers every creation path (task routes, auto-structure, dictation,
        realtime) whatever the class's base order. A row loaded from Mongo
        (``_id``/``id``) or a dump of an existing task (``uid``) is left
        exactly as stored.
        """
        if not isinstance(data, dict) or any(data.get(k) for k in ("_id", "id", "uid")):
            return data
        stamped = stamp_meta(data.get("meta_data"))
        if not stamped:
            return data
        return {**data, "meta_data": stamped}

    @classmethod
    def signals(cls) -> object:
        """Get list of signal handlers for this task class."""
        method = TaskMixin.__dict__["signals"]
        return method.__func__(_as_task_cls(cls))

    @classmethod
    def add_signal(cls, signal: Callable[..., object]) -> None:
        """Add a signal handler to this task class."""
        method = TaskMixin.__dict__["add_signal"]
        method.__func__(_as_task_cls(cls), signal)

    @classmethod
    async def emit_signals(
        cls, task_instance: object, *, sync: bool = False, **kwargs: object
    ) -> None:
        """Emit all registered signals for the task instance."""
        method = TaskMixin.__dict__["emit_signals"]
        timed = task_metrics.is_terminal(task_instance)
        if timed:
            from apps.library import hooks as library_hooks

            await library_hooks.settle_link_task(task_instance)
            # A failed task gives its coins back before the caller hears of it.
            from utils.billing import refunds

            await refunds.after_final(task_instance)
        errors_before = task_metrics.webhook_errors(task_instance)
        start = time.monotonic()
        await method.__func__(
            _as_task_cls(cls), _as_task(task_instance), sync=sync, **kwargs
        )
        if timed:
            task_metrics.record_webhook(
                task_instance, time.monotonic() - start, errors_before
            )
            # A failed final webhook to a customer is re-sent later.
            await webhook_outbox.after_final_emit(
                task_instance,
                failed=task_metrics.webhook_errors(task_instance) > errors_before,
                extra=kwargs,
            )

    async def save_status(self, status: TaskStatusEnum, **kwargs: object) -> None:
        """Save task status and log the change."""
        await TaskMixin.save_status(_as_task(self), status, **kwargs)

    async def add_reference(self, task_id: str, **kwargs: object) -> None:
        """Add a reference to another task."""
        await TaskMixin.add_reference(_as_task(self), task_id, **kwargs)

    async def save_report(self, report: str, **kwargs: object) -> None:
        """Save a task report and log it."""
        await TaskMixin.save_report(_as_task(self), report, **kwargs)

    async def add_log(
        self, log_record: TaskLogRecord, *, emit: bool = True, **kwargs: object
    ) -> None:
        """Add a log record to the task."""
        await TaskMixin.add_log(_as_task(self), log_record, emit=emit, **kwargs)

    async def start_processing(self, **_kwargs: object) -> None:
        """Start processing task references."""
        await TaskMixin.start_processing(_as_task(self), **_kwargs)

    async def push_to_queue(self, redis_client: object, **kwargs: object) -> None:
        """Add the task to Redis queue for background processing."""
        await TaskMixin.push_to_queue(_as_task(self), redis_client, **kwargs)

    async def mark_processing(self) -> None:
        """
        Persist ``processing`` before the work starts (no webhook).

        Until this, these task types kept ``processing`` only in memory, so a
        restart mid-job left the row ``draft``: startup resume (which looks
        for ``processing``) skipped it and the bot waited forever
        (OCR, 2026-10-29). It also records the start step and timing.
        """
        self.task_status = TaskStatusEnum.processing
        task_metrics.on_transition(self)
        await self.save()  # type: ignore[attr-defined]  # Beanie document method

    async def save_and_emit(self, **kwargs: object) -> None:
        """Save task and emit signals."""
        task_metrics.on_transition(self)
        await TaskMixin.save_and_emit(_as_task(self), **kwargs)

    async def update_and_emit(self, **kwargs: object) -> None:
        """Update task fields and emit signals."""
        await TaskMixin.update_and_emit(_as_task(self), **kwargs)
