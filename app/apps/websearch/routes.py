"""Web search API routes for search task management."""

from typing import cast

from fastapi import BackgroundTasks, Request

from utils.task_routes import (
    AbstractTaskUSSORouter,
    bind_router,
    create_and_start_task,
)

from .models import WebSearchTask
from .schemas import WebSearchTaskSchema, WebSearchTaskSchemaCreate


class WebSearchRouter(AbstractTaskUSSORouter):
    """Router for web search task endpoints."""

    model = WebSearchTask
    schema = WebSearchTaskSchema

    def __init__(self) -> None:
        """Configure the /web-search router prefix and tags."""
        super().__init__(
            user_dependency=None,
            draftable=False,
            prefix="/web-search",
            tags=["Web Search"],
        )

    def config_routes(self, **kwargs: object) -> None:
        """Register routes, plus a custom /{uid}/result endpoint."""
        super().config_routes(
            create_route=False,
            update_route=False,
            webhook_route=False,
            **kwargs,
        )
        self.add_typed_create_route(self.create_websearch_item)
        self.router.add_api_route("/{uid}/result", self.get_result, methods=["GET"])

    async def create_websearch_item(
        self,
        request: Request,
        data: WebSearchTaskSchemaCreate,
        background_tasks: BackgroundTasks,
        blocking: bool = False,
    ) -> WebSearchTask:
        """Create a web search task and start processing in the background."""
        item = await create_and_start_task(
            self, request, data, background_tasks, blocking=blocking
        )
        return cast(WebSearchTask, item)

    async def get_result(self, request: Request, uid: str) -> dict:
        """Return the search result once the task has completed."""
        task: WebSearchTask = await self.retrieve_item(request, uid)
        if task.task_status != "completed":
            return {"status": task.task_status, "message": "Search not yet complete"}
        return {"status": "completed", "query": task.query, "result": task.result}


router = bind_router(WebSearchRouter)
