"""
The Qalam app's outputs follow the text's language, and files get a quick title.

Before: ``/dictation/meeting/process`` always sent ``language: "Persian"``, so
an English meeting got a Persian summary, and ``format_notes`` received the
bot's ``language: "auto"`` as the literal word "auto". Now the language is
resolved in code from the text unless the caller names one, and
``/dictation/title`` names a file from its text (null when it cannot).
"""

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import BackgroundTasks
from fastapi_mongo_base.tasks import TaskStatusEnum
from pydantic import ValidationError

from apps.dictation import routes, services
from apps.dictation.schemas import MeetingProcessRequest, TitleRequest
from apps.language.promptic.engine import PromptEngine

PROMPTS_DIR = Path(__file__).parents[2] / "apps" / "language" / "promptic" / "prompts"

ENGLISH = (
    "The council voted to raise the bus fare by 10 percent from March. Two "
    "members objected and the mayor asked for a review of concession fares. "
) * 3
PERSIAN = (
    "شورای شهر به افزایش ده‌درصدی کرایهٔ اتوبوس از اسفند رأی داد. دو عضو مخالف "
    "بودند و شهردار خواست پیش از نهایی شدن، تخفیف‌ها بازبینی شود. "
) * 3


def _user() -> SimpleNamespace:
    return SimpleNamespace(uid="u1", tenant_id="t1", workspace_id="ws1")


def _render(prompt: str, variables: dict) -> str:
    system, user, _ = PromptEngine(base_dir=PROMPTS_DIR).generate(
        PROMPTS_DIR / f"{prompt}.yaml", variables
    )
    return system + "\n" + user


# ---------- the prompts name the text's language ----------


@pytest.mark.unit
@pytest.mark.parametrize("prompt", ["minutes", "format_notes", "file_title"])
@pytest.mark.parametrize(
    ("content", "language"), [(ENGLISH, "English"), (PERSIAN, "Persian")]
)
def test_auto_names_the_texts_own_language(prompt, content, language) -> None:
    rendered = _render(prompt, {"content": content, "language": "auto"})
    assert f"in {language}" in rendered
    assert "auto" not in rendered.replace(content, "")


@pytest.mark.unit
@pytest.mark.parametrize("prompt", ["minutes", "format_notes", "file_title"])
def test_a_named_language_wins_over_the_text(prompt) -> None:
    rendered = _render(prompt, {"content": PERSIAN, "language": "English"})
    assert "in English" in rendered
    assert "in Persian" not in rendered


# ---------- /dictation/meeting/process ----------


def _completed(result: str = "## Minutes") -> MagicMock:
    return MagicMock(
        uid="p1", task_status=TaskStatusEnum.completed, result=result, error=None
    )


async def _process(data: MeetingProcessRequest) -> dict:
    """Run the route and return the PrompticTask fields it created."""
    with (
        patch.object(
            routes.PrompticTask, "create_item", AsyncMock(return_value=MagicMock())
        ) as create,
        patch.object(routes, "process_promptic", AsyncMock(return_value=_completed())),
        patch.object(routes, "_earlier_result", AsyncMock(return_value=None)),
    ):
        await routes.process_meeting(data, BackgroundTasks(), user=_user())
    return create.await_args.args[0]


@pytest.mark.unit
class TestProcessLanguage:
    async def test_no_language_means_the_texts_own(self) -> None:
        fields = await _process(MeetingProcessRequest(text=ENGLISH, template="summary"))
        assert fields["prompt_name"] == "summarize"
        assert fields["input_variables"]["language"] == "auto"

    async def test_named_language_is_passed_on(self) -> None:
        fields = await _process(
            MeetingProcessRequest(text=PERSIAN, template="minutes", language="English")
        )
        assert fields["input_variables"]["language"] == "English"

    async def test_language_changes_the_idempotency_key(self) -> None:
        auto = await _process(MeetingProcessRequest(text=PERSIAN))
        english = await _process(
            MeetingProcessRequest(text=PERSIAN, language="English")
        )
        assert auto["idempotency_key"] != english["idempotency_key"]

    @pytest.mark.parametrize(
        ("template", "prompt"),
        [
            ("minutes", "minutes"),
            ("meeting_minutes", "minutes"),
            ("pamphlet", "format_notes"),
            ("framework", "format_notes"),
            ("summary", "summarize"),
        ],
    )
    async def test_old_names_and_core_skill_ids_pick_the_prompt(
        self, template, prompt
    ) -> None:
        fields = await _process(MeetingProcessRequest(text="x", template=template))
        assert fields["prompt_name"] == prompt

    def test_unknown_template_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            MeetingProcessRequest(text="x", template="poem")


# ---------- translate, the user's notes, and asking twice ----------


@pytest.mark.unit
class TestTranslateAndNotes:
    async def test_translate_names_its_target(self) -> None:
        fields = await _process(
            MeetingProcessRequest(text=PERSIAN, template="translate", language="en")
        )
        assert fields["prompt_name"] == "translate"
        assert fields["input_variables"]["language"] == "English"

    @pytest.mark.parametrize("language", [None, "", "auto"])
    def test_translate_without_a_target_is_rejected(self, language) -> None:
        with pytest.raises(ValidationError):
            MeetingProcessRequest(text="x", template="translate", language=language)

    def test_translate_prompt_names_the_target(self) -> None:
        rendered = _render("translate", {"content": PERSIAN, "language": "English"})
        assert "to English" in rendered

    async def test_notes_follow_the_text(self) -> None:
        fields = await _process(
            MeetingProcessRequest(text=PERSIAN, notes="۰۲:۱۰ — بودجه مهم است")
        )
        content = fields["input_variables"]["content"]
        assert content.startswith(PERSIAN)
        assert content.endswith("۰۲:۱۰ — بودجه مهم است")
        assert routes.NOTES_HEADER in content
        assert fields["meta_data"]["notes"] is True

    async def test_a_translation_leaves_the_notes_out(self) -> None:
        fields = await _process(
            MeetingProcessRequest(
                text=PERSIAN, template="translate", language="English", notes="x"
            )
        )
        assert fields["input_variables"]["content"] == PERSIAN

    async def test_notes_and_the_whole_text_change_the_key(self) -> None:
        plain = await _process(MeetingProcessRequest(text=PERSIAN))
        noted = await _process(MeetingProcessRequest(text=PERSIAN, notes="x"))
        # Same opening and length, different ending: no longer the same request.
        other = await _process(MeetingProcessRequest(text=PERSIAN[:-1] + "!"))
        keys = {
            plain["idempotency_key"],
            noted["idempotency_key"],
            other["idempotency_key"],
        }
        assert len(keys) == 3

    def test_notes_have_a_limit(self) -> None:
        with pytest.raises(ValidationError):
            MeetingProcessRequest(text="x", notes="n" * 8001)

    async def test_a_finished_same_request_is_returned_without_running(self) -> None:
        earlier = MagicMock(uid="old1", result="## Old minutes")
        with (
            patch.object(routes, "_earlier_result", AsyncMock(return_value=earlier)),
            patch.object(routes.PrompticTask, "create_item", AsyncMock()) as create,
            patch.object(routes, "process_promptic", AsyncMock()) as run,
        ):
            out = await routes.process_meeting(
                MeetingProcessRequest(text=PERSIAN), BackgroundTasks(), user=_user()
            )
        assert out.result == "## Old minutes"
        assert out.uid == "old1"
        create.assert_not_awaited()
        run.assert_not_awaited()


class _Query:
    """Stands in for PrompticTask.find(...).sort(...).first_or_none()."""

    def __init__(self, found) -> None:
        self.found = found

    def sort(self, *_args) -> "_Query":
        return self

    async def first_or_none(self):
        return self.found


@pytest.mark.unit
class TestEarlierResult:
    def _patch_find(self, done, running):
        calls = iter([_Query(done), _Query(running)])
        return patch.object(
            routes.PrompticTask, "find", MagicMock(side_effect=lambda *_: next(calls))
        )

    async def test_nothing_earlier_means_run_it(self) -> None:
        with self._patch_find(None, None):
            assert await routes._earlier_result("k", "t1", "u1") is None

    async def test_a_finished_one_is_reused(self) -> None:
        done = MagicMock(result="## Minutes", task_status=TaskStatusEnum.completed)
        with self._patch_find(done, None):
            assert await routes._earlier_result("k", "t1", "u1") is done

    async def test_a_running_one_is_waited_for(self) -> None:
        running = MagicMock(id="r1", task_status=TaskStatusEnum.processing)
        finished = MagicMock(task_status=TaskStatusEnum.completed, result="## Done")
        with (
            self._patch_find(None, running),
            patch.object(routes.PrompticTask, "get", AsyncMock(return_value=finished)),
            patch.object(routes.asyncio, "sleep", AsyncMock()),
        ):
            assert await routes._earlier_result("k", "t1", "u1") is finished

    async def test_a_running_one_that_fails_means_run_again(self) -> None:
        running = MagicMock(id="r1", task_status=TaskStatusEnum.processing)
        failed = MagicMock(task_status=TaskStatusEnum.error, result=None)
        with (
            self._patch_find(None, running),
            patch.object(routes.PrompticTask, "get", AsyncMock(return_value=failed)),
            patch.object(routes.asyncio, "sleep", AsyncMock()),
        ):
            assert await routes._earlier_result("k", "t1", "u1") is None

    async def test_still_running_after_the_wait_is_503(self) -> None:
        running = MagicMock(id="r1", task_status=TaskStatusEnum.processing)
        busy = MagicMock(task_status=TaskStatusEnum.processing, result=None)
        with (
            self._patch_find(None, running),
            patch.object(routes.PrompticTask, "get", AsyncMock(return_value=busy)),
            patch.object(routes.asyncio, "sleep", AsyncMock()),
            pytest.raises(routes.BaseHTTPException) as caught,
        ):
            await routes._earlier_result("k", "t1", "u1")
        assert caught.value.status_code == 503


# ---------- /dictation/title ----------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Bus fare vote", "Bus fare vote"),
        ("Title: «Bus fare vote».", "Bus fare vote"),
        ("# رأی کرایهٔ اتوبوس\n\nextra", "رأی کرایهٔ اتوبوس"),
        ("عنوان: افزایش کرایه", "افزایش کرایه"),
        (
            "one two three four five six seven eight nine ten",
            "one two three four five six seven eight",
        ),
        ("  \n  ", None),
        (None, None),
    ],
)
def test_clean_title(raw, expected) -> None:
    assert services.clean_title(raw) == expected


def _title_task(status: TaskStatusEnum, result: str | None) -> MagicMock:
    """Make a task the fake model finishes with ``status`` and ``result``."""
    task = MagicMock(uid="t1", result=result, error="boom")
    task.final_status = status
    return task


def _finish(task: MagicMock, **_kwargs: object) -> None:
    """Do to the task what process_promptic does: set its final status."""
    task.task_status = task.final_status


@pytest.mark.unit
class TestFileTitle:
    async def _run(
        self, task: MagicMock, process: AsyncMock | None = None
    ) -> str | None:
        with (
            patch.object(
                services.PrompticTask, "create_item", AsyncMock(return_value=task)
            ) as create,
            patch.object(
                services.promptic_services,
                "process_promptic",
                process or AsyncMock(side_effect=_finish),
            ),
        ):
            title = await services.file_title(
                text=ENGLISH, tenant_id="t1", user_id="u1", workspace_id=None
            )
        fields = create.await_args.args[0]
        assert fields["prompt_name"] == "file_title"
        assert fields["input_variables"]["language"] == "auto"
        assert len(fields["input_variables"]["content"]) <= 3000
        return title

    async def test_returns_the_cleaned_title(self) -> None:
        task = _title_task(TaskStatusEnum.completed, "«Bus fare vote»")
        assert await self._run(task) == "Bus fare vote"

    async def test_failure_returns_none(self) -> None:
        assert await self._run(_title_task(TaskStatusEnum.error, None)) is None

    async def test_slow_model_returns_none(self) -> None:
        task = _title_task(TaskStatusEnum.completed, "late")
        with patch.object(services, "TITLE_TIMEOUT_SECONDS", 0.01):

            async def slow(*_a: object, **_k: object) -> None:
                await asyncio.sleep(1)

            task.save = AsyncMock()
            assert await self._run(task, AsyncMock(side_effect=slow)) is None
        # The cancelled task is saved as ended, not left half done.
        assert task.task_status == TaskStatusEnum.error
        assert task.error == "title_timeout"
        task.save.assert_awaited_once()

    async def test_database_failure_returns_none(self) -> None:
        with patch.object(
            services.PrompticTask, "create_item", AsyncMock(side_effect=RuntimeError)
        ):
            title = await services.file_title(
                text=ENGLISH, tenant_id="t1", user_id="u1", workspace_id=None
            )
        assert title is None

    async def test_blank_text_makes_no_model_call(self) -> None:
        with patch.object(services.PrompticTask, "create_item", AsyncMock()) as create:
            title = await services.file_title(
                text="   ", tenant_id="t1", user_id="u1", workspace_id=None
            )
        assert title is None
        create.assert_not_awaited()


@pytest.mark.unit
class TestTitleRoute:
    async def test_null_title_is_still_ok(self) -> None:
        with patch.object(routes.services, "file_title", AsyncMock(return_value=None)):
            resp = await routes.make_title(TitleRequest(text="x"), user=_user())
        assert resp.title is None

    async def test_passes_the_users_workspace(self) -> None:
        run = AsyncMock(return_value="Bus fare vote")
        with patch.object(routes.services, "file_title", run):
            resp = await routes.make_title(TitleRequest(text=ENGLISH), user=_user())
        assert resp.title == "Bus fare vote"
        assert run.await_args.kwargs["workspace_id"] == "ws1"


@pytest.mark.unit
class TestMakeAgainAndFailures:
    async def test_make_again_only_reuses_a_newer_result(self) -> None:
        seen = []

        def find(query):
            seen.append(query)
            return _Query(None)

        # The cutoff must be inside the 7-day reuse window to be the bound;
        # a fixed date stopped being "newer" once the window passed it.
        cutoff = datetime.now(UTC) - timedelta(minutes=1)
        with patch.object(routes.PrompticTask, "find", MagicMock(side_effect=find)):
            assert await routes._earlier_result("k", "t1", "u1", cutoff) is None
        assert seen[0]["created_at"]["$gte"] == cutoff

    async def test_not_before_reaches_the_lookup(self) -> None:
        lookup = AsyncMock(return_value=None)
        with (
            patch.object(
                routes.PrompticTask, "create_item", AsyncMock(return_value=MagicMock())
            ),
            patch.object(
                routes, "process_promptic", AsyncMock(return_value=_completed())
            ),
            patch.object(routes, "_earlier_result", lookup),
        ):
            await routes.process_meeting(
                MeetingProcessRequest(text=PERSIAN, not_before_ms=1_790_000_000_000),
                BackgroundTasks(),
                user=_user(),
            )
        assert lookup.await_args.args[3] == datetime.fromtimestamp(1_790_000_000, UTC)

    async def test_a_running_one_counts_while_it_shows_life(self) -> None:
        seen = []

        def find(query):
            seen.append(query)
            return _Query(None)

        with patch.object(routes.PrompticTask, "find", MagicMock(side_effect=find)):
            await routes._earlier_result("k", "t1", "u1")
        fields = {next(iter(c)) for c in seen[1]["$or"]}
        assert fields == {"updated_at", "created_at"}

    async def test_a_failed_run_is_422_so_the_app_does_not_retry_and_pay(self) -> None:
        failed = MagicMock(
            uid="p1", task_status=TaskStatusEnum.error, result=None, error="boom"
        )
        with (
            patch.object(
                routes.PrompticTask, "create_item", AsyncMock(return_value=MagicMock())
            ),
            patch.object(routes, "process_promptic", AsyncMock(return_value=failed)),
            patch.object(routes, "_earlier_result", AsyncMock(return_value=None)),
            pytest.raises(routes.BaseHTTPException) as caught,
        ):
            await routes.process_meeting(
                MeetingProcessRequest(text=PERSIAN), BackgroundTasks(), user=_user()
            )
        assert caught.value.status_code == 422
