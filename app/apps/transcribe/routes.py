"""Transcribe API routes for audio transcription task management."""

import base64
from io import BytesIO
from typing import cast

from fastapi import (
    BackgroundTasks,
    Depends,
    File,
    Query,
    Request,
    UploadFile,
    WebSocket,
)
from fastapi.responses import PlainTextResponse, Response, StreamingResponse
from fastapi_mongo_base.errors.status import NotFoundError
from soniox.types import TranscriptionWebhook

from utils.task_routes import (
    REPLAY_HEADER,
    AbstractTaskUSSORouter,
    bind_router,
    create_and_start_task,
)
from utils.tracing import adopt_trace_id

from apps.library import hooks as library_hooks

from . import eta, services
from .models import TranscribeTask
from .realtime import handle_realtime_session
from .schemas import (
    TranscribeFreeFallbackChoice,
    TranscribeTaskBase64Schema,
    TranscribeTaskSchema,
    TranscribeTaskSchemaCreate,
    TranscribeTaskUploadFormSchema,
)
from .subtitle_export import task_cues
from .subtitles import format_srt, format_vtt
from .webhook_auth import verify_webhook_request


async def _get_task_for_webhook(uid: str) -> TranscribeTask:
    """
    Fetch a task for an already-token-verified webhook callback.

    Soniox's callback has no USSO session and so no tenant_id -- unlike
    self.get_item(), which requires one unconditionally now (fastapi-
    mongo-base >=1.6). verify_webhook_request() already authenticates the
    caller via a per-task token, so a plain uid lookup is correct and
    sufficient here; tenant scoping would just be redundant.
    """
    item = await TranscribeTask.find_one({"uid": uid, "is_deleted": False})
    if item is None:
        raise NotFoundError()
    # Soniox cannot send X-Trace-ID: continue the trace the task was created under.
    adopt_trace_id((item.meta_data or {}).get("trace_id"))
    return item


class TranscribeRouter(AbstractTaskUSSORouter):
    """Router for transcription task management endpoints."""

    model = TranscribeTask
    schema = TranscribeTaskSchema

    def __init__(self) -> None:
        """Initialize the transcribe router with authentication and configuration."""
        super().__init__(
            user_dependency=None,
            draftable=False,
            prefix="/transcribes",
            tags=["Transcribe"],
        )

    def config_routes(self, **kwargs: object) -> None:
        """Configure transcription-specific API routes."""
        super().config_routes(
            create_route=False,
            update_route=False,
            webhook_route=False,
            **kwargs,
        )
        self.add_typed_create_route(self.create_transcribe_item)
        self.router.add_api_route(
            "/{uid}/webhook",
            self.transcribe_webhook,
            methods=["POST"],
            status_code=200,
        )
        self.router.add_api_route(
            "/{uid}/webhook/{chunk_id}",
            self.webhook_chunk,
            methods=["POST"],
            status_code=200,
        )
        self.router.add_api_route(
            "/upload/file",
            self.create_item_with_upload,
            methods=["POST"],
        )
        self.router.add_api_route(
            "/upload/base64",
            self.create_item_with_base64,
            methods=["POST"],
        )
        self.router.add_api_route(
            "/{uid}/result",
            self.get_result,
            methods=["GET"],
        )
        self.router.add_api_route(
            "/{uid}/free-fallback-choice",
            self.choose_free_fallback,
            methods=["POST"],
        )
        self.router.add_api_route(
            "/{uid}/subtitles/{format}",
            self.get_subtitles,
            methods=["GET"],
            name="get_transcription_subtitles",
        )
        self.router.add_api_websocket_route("/realtime", self.realtime)

    async def realtime(self, websocket: WebSocket) -> None:
        """Proxy live audio to Soniox realtime STT after USSO authentication."""
        await handle_realtime_session(websocket)

    async def create_transcribe_item(
        self,
        request: Request,
        data: TranscribeTaskSchemaCreate,
        background_tasks: BackgroundTasks,
        blocking: bool = False,
        refresh: bool = False,
        # FastAPI injects it for HTTP calls; the upload routes call this without it.
        response: Response = None,  # type: ignore[assignment]
    ) -> TranscribeTask:
        """
        Create a new transcription task from a file URL.

        With an ``Idempotency-Key`` header, a repeat of the same create returns the
        first task (200, ``Idempotent-Replayed: true``) and starts or bills nothing.
        """
        item = await create_and_start_task(
            self, request, data, background_tasks, blocking=blocking, refresh=refresh
        )
        task = cast(TranscribeTask, item)
        if getattr(request.state, "idempotent_replay", False):
            if response is not None:
                response.status_code = 200
                response.headers[REPLAY_HEADER] = "true"
            return task
        # Same object the background start saves later, so the estimate is stored
        # and also returned in this response.
        if not task.cache_source_uid:
            await eta.attach(task)
        await library_hooks.attach_task("transcribe", task)
        return task

    async def choose_free_fallback(
        self, request: Request, uid: str, data: TranscribeFreeFallbackChoice
    ) -> TranscribeTask:
        """Answer the free-tier question of a task that waits for the user."""
        task: TranscribeTask = await self.retrieve_item(request, uid)
        return await services.choose_free_fallback(task, data.choice)

    async def get_result(self, request: Request, uid: str) -> Response:
        """Retrieve the result of a completed transcription task."""
        task: TranscribeTask = await self.retrieve_item(request, uid)

        # Assuming the OCR result is stored in task.result or similar
        # Adjust the attribute as per your OcrTask model
        if task.task_status != "completed":
            return PlainTextResponse(
                "No result available, please wait for the task to complete.",
            )

        return StreamingResponse(
            BytesIO((task.result or "").encode("utf-8")),
            media_type="text/plain",
            headers={"Content-Disposition": 'attachment; filename="result.txt"'},
        )

    async def get_subtitles(
        self, request: Request, uid: str, subtitle_format: str
    ) -> Response:
        """Download a completed transcription as SRT or WebVTT subtitles."""
        normalized_format = subtitle_format.lower()
        if normalized_format not in {"srt", "vtt"}:
            return PlainTextResponse("Unsupported subtitle format.", status_code=400)

        task: TranscribeTask = await self.retrieve_item(request, uid)
        if task.task_status != "completed":
            return PlainTextResponse(
                "No subtitles available until transcription is complete.",
                status_code=409,
            )

        cues = task_cues(task)
        if not cues:
            return PlainTextResponse(
                "This transcription has no word-level timestamps for subtitles.",
                status_code=422,
            )
        body = format_srt(cues) if normalized_format == "srt" else format_vtt(cues)
        media_type = (
            "application/x-subrip" if normalized_format == "srt" else "text/vtt"
        )
        return StreamingResponse(
            BytesIO(body.encode("utf-8")),
            media_type=media_type,
            headers={
                "Content-Disposition": (
                    f'attachment; filename="{uid}.{normalized_format}"'
                )
            },
        )

    async def create_item_with_upload(
        self,
        request: Request,
        background_tasks: BackgroundTasks,
        file: UploadFile = File(...),
        data_form: TranscribeTaskUploadFormSchema = Depends(
            TranscribeTaskUploadFormSchema.as_form
        ),
    ) -> TranscribeTask:
        """Create a transcription task from a direct multipart upload."""
        file_content = await file.read()
        encoded_file = base64.b64encode(file_content).decode("utf-8")
        mime_type = file.content_type or "application/octet-stream"
        data = TranscribeTaskSchemaCreate(
            file_url=f"data:{mime_type};base64,{encoded_file}",
            **data_form.model_dump(exclude_none=True),
        )
        return await self.create_transcribe_item(request, data, background_tasks)

    async def create_item_with_base64(
        self,
        request: Request,
        data: TranscribeTaskBase64Schema,
        background_tasks: BackgroundTasks,
    ) -> TranscribeTask:
        """Create a transcription task from a base64 encoded payload."""
        return await self.create_transcribe_item(
            request,
            data.to_create_schema(),
            background_tasks,
        )

    async def transcribe_webhook(
        self,
        request: Request,
        background_tasks: BackgroundTasks,
        uid: str,
        data: TranscriptionWebhook | None = None,
        status: str | None = None,
        token: str | None = Query(None),
    ) -> dict:
        """Handle transcription completion webhook (Soniox)."""
        verify_webhook_request(uid=uid, token=token)
        item: TranscribeTask = await _get_task_for_webhook(uid)
        if status == "error":
            background_tasks.add_task(services.process_error_webhook, item)
            return {"message": "Error"}

        if isinstance(data, TranscriptionWebhook):
            background_tasks.add_task(
                services.process_transcription_webhook, item, data
            )
        else:
            await services.save_error(item, "Invalid webhook data")
        return {}

    async def webhook_chunk(
        self,
        request: Request,
        background_tasks: BackgroundTasks,
        uid: str,
        chunk_id: int,
        data: TranscriptionWebhook | None = None,
        status: str | None = None,
        token: str | None = Query(None),
    ) -> dict:
        """Handle chunk transcription webhook."""
        verify_webhook_request(uid=uid, token=token)
        item: TranscribeTask = await _get_task_for_webhook(uid)
        if status == "error":
            background_tasks.add_task(services.process_error_webhook, item)
            return {"message": "Error"}

        if isinstance(data, TranscriptionWebhook):
            background_tasks.add_task(
                services.process_transcription_webhook, item, data
            )
        else:
            await services.save_error(item, "Invalid webhook data")
        return {}


router = bind_router(TranscribeRouter)
