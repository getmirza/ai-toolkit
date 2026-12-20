"""A task the keyboard plan pays has no coin gate and no charge (owner, 20 Dec 2026)."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.language.promptic.services import plan_paid, process_promptic

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "apps/language/promptic/prompts"


def _task(meta: dict) -> MagicMock:
    task = MagicMock()
    task.prompt_name = "summarize"
    task.input_variables = {"content": "نکته یک. نکته دو.", "language": "auto"}
    task.meta_data = meta
    task.user_id = "user_1"
    task.workspace_id = None
    task.uid = "task_1"
    task.save = AsyncMock()

    async def _update_and_emit(**kwargs: object) -> MagicMock:
        for key, value in kwargs.items():
            setattr(task, key, value)
        return task

    task.update_and_emit = AsyncMock(side_effect=_update_and_emit)
    return task


async def _run(meta: dict, quota: float, covered: bool = False):
    async def llm(system: str, user: str, **kwargs: object):
        return "خلاصه", {"model": "m", "usage": {"total_tokens": 10}}

    with (
        patch("apps.language.promptic.services.Settings") as settings,
        patch("apps.language.promptic.services.call_openrouter", side_effect=llm),
        patch(
            "apps.language.promptic.services.finance.check_quota",
            new_callable=AsyncMock,
            return_value=quota,
        ) as check,
        patch(
            "apps.language.promptic.services.finance.meter_cost",
            new_callable=AsyncMock,
            return_value=None,
        ) as meter,
        patch(
            "apps.language.promptic.services.finance.estimate_text_cost",
            return_value=1.0,
        ),
    ):
        settings.prompts_dir = PROMPTS_DIR
        settings.llm_chain_background_deadline_s = 600
        settings.llm_chain_deadline_s = 240
        if covered:
            with plan_paid():
                task = await process_promptic(_task(meta))
        else:
            task = await process_promptic(_task(meta))
    return task, check, meter


@pytest.mark.unit
async def test_a_plan_paid_task_runs_without_coins_and_is_not_charged() -> None:
    task, check, meter = await _run({}, quota=0, covered=True)
    assert task.task_status == TaskStatusEnum.completed
    check.assert_not_awaited()
    meter.assert_not_awaited()
    assert task.usage_amount == 0


@pytest.mark.unit
async def test_metadata_a_client_can_write_never_makes_a_task_free() -> None:
    task, check, _ = await _run({"plan_covered": True}, quota=0)
    assert task.task_status == TaskStatusEnum.error
    assert task.error == "insufficient_quota"
    check.assert_awaited()


@pytest.mark.unit
async def test_a_task_without_the_flag_still_needs_coins() -> None:
    task, check, meter = await _run({}, quota=0)
    assert task.task_status == TaskStatusEnum.error
    assert task.error == "insufficient_quota"
    check.assert_awaited()
    meter.assert_not_awaited()


@pytest.mark.unit
async def test_a_task_without_the_flag_with_coins_is_charged() -> None:
    task, _, meter = await _run({}, quota=10**9)
    assert task.task_status == TaskStatusEnum.completed
    meter.assert_awaited()
