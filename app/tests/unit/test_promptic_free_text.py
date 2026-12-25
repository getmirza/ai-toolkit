"""Translation and study notes run on free models when the user has no credit."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.language.promptic.services import process_promptic
from server.config import Settings

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "apps/language/promptic/prompts"
FREE = list(Settings.free_text_models)


def _task(prompt_name: str, **attrs: object) -> MagicMock:
    task = MagicMock()
    task.prompt_name = prompt_name
    task.input_variables = {"content": "نکته یک. نکته دو.", "language": "Persian"}
    task.meta_data = {}
    task.user_id = "user_1"
    task.workspace_id = None
    task.uid = "task_1"
    task.fallback_denied = False
    task.is_free_fallback = False
    task.ask_before_free_fallback = False

    async def _update_and_emit(**kwargs: object) -> MagicMock:
        for key, value in kwargs.items():
            setattr(task, key, value)
        return task

    task.update_and_emit = AsyncMock(side_effect=_update_and_emit)
    for key, value in attrs.items():
        setattr(task, key, value)
    return task


async def _run(task: MagicMock, capabilities: str = "stt,text"):
    calls: list[dict] = []

    async def llm(system: str, user: str, **kwargs: object):
        calls.append(kwargs)
        return "نتیجه", {"model": "command-a", "usage": {"total_tokens": 10}}

    with (
        patch.multiple(
            Settings,
            free_fallback_enabled=True,
            free_fallback_capabilities=capabilities,
            openrouter_api_key="or-key",
            prompts_dir=PROMPTS_DIR,
        ),
        patch("apps.language.promptic.services.call_openrouter", side_effect=llm),
        patch(
            "apps.language.promptic.services.finance.check_quota",
            new_callable=AsyncMock,
            return_value=0,
        ),
        patch(
            "apps.language.promptic.services.finance.meter_cost",
            new_callable=AsyncMock,
        ) as meter,
        patch(
            "apps.language.promptic.services.finance.estimate_text_cost",
            return_value=1.0,
        ),
    ):
        await process_promptic(task)
    return calls, meter


@pytest.mark.unit
@pytest.mark.parametrize(
    "prompt", ["translate", "format_notes", "summarize", "minutes", "outline", "quiz"]
)
async def test_unfunded_text_work_uses_only_free_models_and_is_not_charged(
    prompt: str,
) -> None:
    task = _task(prompt)
    calls, meter = await _run(task)

    assert task.task_status == TaskStatusEnum.completed
    assert task.is_free_fallback is True
    assert task.fallback_state == "completed"
    assert task.fallback_notice
    assert task.usage_amount == 0
    meter.assert_not_awaited()
    assert calls
    for call in calls:
        assert call["model"] in FREE
        assert list(call["fallback_models"].models) == FREE


@pytest.mark.unit
@pytest.mark.parametrize(
    ("prompt", "attrs", "capabilities"),
    [
        ("translate", {"fallback_denied": True}, "stt,text"),
        ("translate", {}, "stt"),
        ("keyboard_rewrite", {}, "stt,text"),
    ],
)
async def test_others_still_need_credit(
    prompt: str, attrs: dict, capabilities: str
) -> None:
    task = _task(prompt, **attrs)
    calls, _ = await _run(task, capabilities)

    assert task.task_status == TaskStatusEnum.error
    assert task.error == "insufficient_quota"
    assert not calls


@pytest.mark.unit
async def test_failed_free_run_still_asks_for_a_top_up() -> None:
    task = _task("translate")
    with patch(
        "apps.language.promptic.services._process_single_or_map_reduce",
        new_callable=AsyncMock,
        side_effect=RuntimeError("free models exhausted"),
    ):
        await _run(task)

    assert task.task_status == TaskStatusEnum.error
    assert task.error == "insufficient_quota"


@pytest.mark.unit
async def test_client_that_asks_first_gets_free_available_not_a_run() -> None:
    task = _task("translate", ask_before_free_fallback=True)
    calls, _ = await _run(task)

    assert task.error == "insufficient_quota:free_available"
    assert not calls
