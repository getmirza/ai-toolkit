import hashlib
import inspect
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import BackgroundTasks
from fastapi.routing import APIRoute

from apps.language.promptic.routes import PrompticRouter
from apps.language.promptic.schemas import PrompticCreate


def test_post_endpoint_is_promptic_create_task_item_override() -> None:
    router = PrompticRouter()
    post_route = next(
        route
        for route in router.router.routes
        if isinstance(route, APIRoute)
        and route.path == "/promptic"
        and "POST" in route.methods
    )

    endpoint = post_route.endpoint
    signature = inspect.signature(endpoint)

    assert inspect.ismethod(endpoint)
    assert endpoint.__self__ is router
    assert "create_promptic_item" in PrompticRouter.__dict__
    assert endpoint.__func__ is PrompticRouter.__dict__["create_promptic_item"]
    assert signature.parameters["prompt_name"].annotation is str
    assert signature.parameters["data"].annotation is PrompticCreate


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("headers", "denied"), [({}, False), ({"x-api-key": "key"}, True)]
)
async def test_post_endpoint_adds_prompt_name_and_idempotency_key(
    headers: dict, denied: bool
) -> None:
    router = PrompticRouter()
    post_route = next(
        route
        for route in router.router.routes
        if isinstance(route, APIRoute)
        and route.path == "/promptic"
        and "POST" in route.methods
    )
    prompt_name = "quick_answer"
    data = PrompticCreate(input_variables={"text": "hello"})
    user = SimpleNamespace(uid="user-1", tenant_id="tenant-1")
    item = MagicMock()
    item.save = AsyncMock()
    background_tasks = BackgroundTasks()

    with (
        patch.object(router, "get_user", AsyncMock(return_value=user)),
        patch(
            "apps.language.promptic.routes.authorize_create_on_behalf",
            AsyncMock(),
        ),
        patch("apps.language.promptic.routes.services.check_schemas"),
        patch.object(
            router.model,
            "create_item",
            AsyncMock(return_value=item),
        ) as create_item,
    ):
        result = await post_route.endpoint(
            request=SimpleNamespace(headers=headers),
            prompt_name=prompt_name,
            data=data,
            background_tasks=background_tasks,
        )

    payload = create_item.await_args.args[0]
    expected_key = hashlib.sha256(
        f"{prompt_name}:{data.model_dump_json()}".encode()
    ).hexdigest()
    assert result is item
    assert payload["prompt_name"] == prompt_name
    assert payload["idempotency_key"] == expected_key
    assert payload["fallback_denied"] is denied
