"""Imagination API routes for image generation task management."""

from typing import cast

from fastapi import BackgroundTasks, Request

from utils.task_routes import (
    AbstractTaskUSSORouter,
    bind_router,
    create_and_start_task,
)

from .models import ImaginationTask
from .schemas import ImaginationTaskSchema, ImaginationTaskSchemaCreate


class ImaginationRouter(AbstractTaskUSSORouter):
    """Router for image-generation task endpoints."""

    model = ImaginationTask
    schema = ImaginationTaskSchema

    def __init__(self) -> None:
        """Configure the /imagination router prefix and tags."""
        super().__init__(
            user_dependency=None,
            draftable=False,
            prefix="/imagination",
            tags=["Imagination"],
        )

    def config_routes(self, **kwargs: object) -> None:
        """Register routes, excluding update/webhook (not applicable here)."""
        super().config_routes(
            create_route=False,
            update_route=False,
            webhook_route=False,
            **kwargs,
        )
        self.add_typed_create_route(self.create_imagination_item)

    async def create_imagination_item(
        self,
        request: Request,
        data: ImaginationTaskSchemaCreate,
        background_tasks: BackgroundTasks,
        blocking: bool = False,
    ) -> ImaginationTask:
        """Create an imagination task and start processing in the background."""
        item = await create_and_start_task(
            self, request, data, background_tasks, blocking=blocking
        )
        return cast(ImaginationTask, item)

    async def retrieve_item(self, request: Request, uid: str) -> ImaginationTask:
        """Retrieve a single imagination task by uid."""
        return await super().retrieve_item(request, uid)


router = bind_router(ImaginationRouter)
