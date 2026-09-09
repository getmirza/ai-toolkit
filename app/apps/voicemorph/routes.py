"""Voice morphing API routes for voice morph task management."""

from typing import cast

from fastapi import BackgroundTasks, Request

from utils.task_routes import (
    AbstractTaskUSSORouter,
    bind_router,
    create_and_start_task,
)

from .models import VoiceMorphTask
from .schemas import VoiceMorphTaskSchema, VoiceMorphTaskSchemaCreate


class VoiceMorphRouter(AbstractTaskUSSORouter):
    """Router for voice morph task management endpoints."""

    model = VoiceMorphTask
    schema = VoiceMorphTaskSchema

    def __init__(self) -> None:
        """Initialize the voice morph router with auth and configuration."""
        super().__init__(
            user_dependency=None,
            draftable=False,
            prefix="/voice-morph",
            tags=["Voice Morph"],
        )

    def config_routes(self, **kwargs: object) -> None:
        """Configure voice morph-specific API routes."""
        super().config_routes(
            create_route=False,
            update_route=False,
            webhook_route=False,
            **kwargs,
        )
        self.add_typed_create_route(self.create_voicemorph_item)
        self.router.add_api_route("/{uid}/result", self.get_result, methods=["GET"])

    async def create_voicemorph_item(
        self,
        request: Request,
        data: VoiceMorphTaskSchemaCreate,
        background_tasks: BackgroundTasks,
        blocking: bool = False,
    ) -> VoiceMorphTask:
        """Create a new voice morph task."""
        item = await create_and_start_task(
            self, request, data, background_tasks, blocking=blocking
        )
        return cast(VoiceMorphTask, item)

    async def get_result(self, request: Request, uid: str) -> dict:
        """Retrieve the result of a completed voice morph task."""
        task: VoiceMorphTask = await self.retrieve_item(request, uid)
        if task.task_status != "completed":
            return {"status": task.task_status, "message": "Not yet complete"}
        return {
            "status": "completed",
            "result_url": task.result_url,
        }


router = bind_router(VoiceMorphRouter)
