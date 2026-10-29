"""Webpage extraction API routes."""

from io import BytesIO
from typing import cast

from fastapi import BackgroundTasks, Request
from fastapi.responses import PlainTextResponse, Response, StreamingResponse

from utils.task_routes import (
    AbstractTaskUSSORouter,
    bind_router,
    create_and_start_task,
)

from .models import WebpageTask
from .schemas import WebpageTaskSchema, WebpageTaskSchemaCreate


class WebpageRouter(AbstractTaskUSSORouter):
    """Router for webpage extraction task management endpoints."""

    model = WebpageTask
    schema = WebpageTaskSchema

    def __init__(self) -> None:
        """Initialize the webpage task router."""
        super().__init__(
            user_dependency=None,
            draftable=False,
            prefix="/webpages",
            tags=["Webpage"],
        )

    def config_routes(self, **kwargs: object) -> None:
        """Configure task routes and the result download endpoint."""
        super().config_routes(
            create_route=False,
            update_route=False,
            webhook_route=False,
            **kwargs,
        )
        self.add_typed_create_route(self.create_webpage_item)
        self.router.add_api_route("/{uid}/result", self.get_result, methods=["GET"])

    async def create_webpage_item(
        self,
        request: Request,
        data: WebpageTaskSchemaCreate,
        background_tasks: BackgroundTasks,
        blocking: bool = False,
        refresh: bool = False,
    ) -> WebpageTask:
        """Create and begin processing a webpage extraction task."""
        item = await create_and_start_task(
            self, request, data, background_tasks, blocking=blocking, refresh=refresh
        )
        return cast(WebpageTask, item)

    async def get_result(self, request: Request, uid: str) -> Response:
        """Return the completed extraction result as a text download."""
        task: WebpageTask = await self.retrieve_item(request, uid)

        if task.task_status != "completed":
            return PlainTextResponse(
                "No result available, please wait for the task to complete.",
            )

        return StreamingResponse(
            BytesIO((task.result or "").encode("utf-8")),
            media_type="text/plain",
            headers={"Content-Disposition": 'attachment; filename="result.txt"'},
        )


router = bind_router(WebpageRouter)
