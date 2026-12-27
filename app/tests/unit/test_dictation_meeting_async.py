"""
The Qalam app asks for minutes, gets a task at once, and asks how it stands.

Before: the answer waited for the model, over a minute for a long meeting. When
the phone dropped the connection, the finished minutes never reached the user.
"""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import BackgroundTasks
from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.dictation import routes
from apps.dictation.schemas import MeetingProcessRequest


def _user() -> SimpleNamespace:
    return SimpleNamespace(uid="u1", tenant_id="t1", workspace_id="ws1")


def _task(status: TaskStatusEnum, **fields: object) -> SimpleNamespace:
    now = datetime.now(UTC)
    base = {
        "uid": "p1",
        "task_status": status,
        "result": None,
        "error": None,
        "task_report": None,
        "created_at": now,
        "updated_at": now,
        "meta_data": {"template": "minutes"},
    }
    return SimpleNamespace(**{**base, **fields})


async def _start(earlier: object, created: object = None):
    background = BackgroundTasks()
    run = AsyncMock()
    with (
        patch.object(routes, "_earlier_task", AsyncMock(return_value=earlier)),
        patch.object(
            routes.PrompticTask, "create_item", AsyncMock(return_value=created)
        ) as create,
        patch.object(routes, "process_promptic", run),
    ):
        out = await routes.process_meeting(
            MeetingProcessRequest(text="x", wait=False), background, user=_user()
        )
        before_answer = run.await_count
        await background()
    return out, create, run, before_answer


@pytest.mark.unit
class TestStart:
    async def test_answers_before_the_work_is_done(self) -> None:
        task = _task(TaskStatusEnum.init, mark_processing=AsyncMock())
        out, _, run, before_answer = await _start(None, task)
        assert (out.uid, out.task_status, out.result) == ("p1", "processing", None)
        assert before_answer == 0
        run.assert_awaited_once_with(task)
        # Saved as running, so a restart ends it with a reason.
        task.mark_processing.assert_awaited_once()

    async def test_asking_again_while_it_runs_starts_nothing(self) -> None:
        out, create, run, _ = await _start(_task(TaskStatusEnum.processing))
        assert (out.uid, out.task_status) == ("p1", "processing")
        create.assert_not_awaited()
        run.assert_not_awaited()

    async def test_asking_again_when_done_gives_the_result(self) -> None:
        done = _task(TaskStatusEnum.completed, result="## Minutes")
        out, create, _, _ = await _start(done)
        assert (out.task_status, out.result) == ("completed", "## Minutes")
        create.assert_not_awaited()


OLD = datetime.now(UTC) - timedelta(hours=2)


@pytest.mark.unit
class TestState:
    @pytest.mark.parametrize(
        ("task", "status", "error"),
        [
            (_task(TaskStatusEnum.completed, result="r"), "completed", None),
            (_task(TaskStatusEnum.completed), "error", "processing_failed"),
            (
                _task(TaskStatusEnum.error, error="insufficient_quota"),
                "error",
                "insufficient_quota",
            ),
            (
                _task(TaskStatusEnum.error, task_report="interrupted_by_restart"),
                "error",
                "interrupted_by_restart",
            ),
            # The model's own words are not for the app.
            (
                _task(TaskStatusEnum.error, error="HTTP 500 key=…"),
                "error",
                "processing_failed",
            ),
            (
                _task(
                    TaskStatusEnum.processing,
                    created_at=OLD.replace(tzinfo=None),
                    updated_at=OLD.replace(tzinfo=None),
                ),
                "error",
                "lost",
            ),
        ],
    )
    async def test_says_where_it_stands(self, task, status, error) -> None:
        found = MagicMock(first_or_none=AsyncMock(return_value=task))
        with patch.object(
            routes.PrompticTask, "find", MagicMock(return_value=found)
        ) as find:
            out = await routes.meeting_process_state("p1", user=_user())
        assert (out.task_status, out.error) == (status, error)
        query = find.call_args.args[0]
        assert (query["uid"], query["user_id"], query["tenant_id"]) == (
            "p1",
            "u1",
            "t1",
        )

    async def test_someone_elses_task_is_not_found(self) -> None:
        found = MagicMock(first_or_none=AsyncMock(return_value=None))
        with (
            patch.object(routes.PrompticTask, "find", MagicMock(return_value=found)),
            pytest.raises(routes.BaseHTTPException) as caught,
        ):
            await routes.meeting_process_state("p1", user=_user())
        assert caught.value.status_code == 404


@pytest.mark.unit
async def test_make_again_does_not_get_the_older_one_still_running() -> None:
    seen = []

    def find(query):
        seen.append(query)
        chain = MagicMock(first_or_none=AsyncMock(return_value=None))
        return MagicMock(sort=MagicMock(return_value=chain))

    cutoff = datetime.now(UTC) - timedelta(minutes=1)
    with patch.object(routes.PrompticTask, "find", MagicMock(side_effect=find)):
        assert await routes._earlier_task("k", "t1", "u1", cutoff) is None
    assert seen[1]["created_at"] == {"$gte": cutoff}
