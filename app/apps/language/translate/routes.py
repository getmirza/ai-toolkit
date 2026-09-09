"""Translation API routes for text translation task management."""

from io import BytesIO
from typing import cast

from fastapi import BackgroundTasks, Request
from fastapi.responses import PlainTextResponse, Response, StreamingResponse

from utils.task_routes import (
    AbstractTaskUSSORouter,
    bind_router,
    create_and_start_task,
)

from .models import TranslateTask
from .schemas import TranslateSchema, TranslateSchemaCreate


class TranslateRouter(AbstractTaskUSSORouter):
    """Router for translation task management endpoints."""

    model = TranslateTask
    schema = TranslateSchema

    def __init__(self) -> None:
        """Initialize the translate router with authentication and configuration."""
        super().__init__(
            user_dependency=None,
            draftable=False,
            prefix="/translates",
            tags=["Translate"],
        )

    def config_routes(self, **kwargs: object) -> None:
        """Configure translation-specific API routes."""
        super().config_routes(
            create_route=False,
            update_route=False,
            webhook_route=False,
            **kwargs,
        )
        self.add_typed_create_route(self.create_translate_item)
        self.router.add_api_route("/{uid}/result", self.get_result, methods=["GET"])

    async def create_translate_item(
        self,
        request: Request,
        data: TranslateSchemaCreate,
        background_tasks: BackgroundTasks,
        blocking: bool = False,
    ) -> TranslateTask:
        """Create a new translation task."""
        item = await create_and_start_task(
            self, request, data, background_tasks, blocking=blocking
        )
        return cast(TranslateTask, item)

    async def get_result(self, request: Request, uid: str) -> Response:
        """Retrieve the result of a completed translation task."""
        task: TranslateTask = await self.retrieve_item(request, uid)

        if task.task_status != "completed":
            return PlainTextResponse(
                "No result available, please wait for the task to complete.",
            )

        return StreamingResponse(
            BytesIO((task.result or "").encode("utf-8")),
            media_type="text/plain",
            headers={"Content-Disposition": 'attachment; filename="result.txt"'},
        )


router = bind_router(TranslateRouter)
