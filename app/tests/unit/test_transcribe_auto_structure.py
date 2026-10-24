"""Unit tests for long-audio auto-structure (جزوه) on transcribe."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.transcribe.auto_structure import (
    AUTO_STRUCTURE_MIN_SECONDS,
    known_duration_seconds,
    maybe_structure_long_transcript,
    numeric_seconds,
    should_auto_structure,
)
from apps.transcribe.services import save_result
from server.config import Settings


@pytest.fixture(autouse=True)
def _auto_structure_on() -> object:
    """Enable the feature, which is off by default, for the tests of its behavior."""
    with patch.object(Settings, "transcribe_auto_structure_enabled", True):
        yield


@pytest.mark.unit
class TestDisabledByDefault:
    async def test_long_audio_is_not_structured_when_off(self) -> None:
        task = _task(audio_duration=3600.0, audio_duration_seconds=3600.0)

        with (
            patch.object(Settings, "transcribe_auto_structure_enabled", False),
            patch(
                "apps.transcribe.auto_structure._run_structure_prompt",
                new_callable=AsyncMock,
            ) as run_prompt,
        ):
            assert should_auto_structure(task, "some transcript") is False
            assert await maybe_structure_long_transcript(task, "some transcript") == {}

        run_prompt.assert_not_awaited()


def _task(**overrides: object) -> MagicMock:
    task = MagicMock()
    task.uid = "tr-1"
    task.user_id = "user-1"
    task.tenant_id = "tenant-1"
    task.workspace_id = None
    task.provider = "soniox"
    task.model = None
    task.audio_duration = 60.0
    task.audio_duration_seconds = 60.0
    task.meta_data = {}
    task.update_and_emit = AsyncMock()
    task.save = AsyncMock()
    for key, value in overrides.items():
        setattr(task, key, value)
    return task


@pytest.mark.unit
class TestDurationHelpers:
    def test_numeric_seconds_rejects_mock_and_bool(self) -> None:
        assert numeric_seconds(MagicMock()) == pytest.approx(0.0)
        assert numeric_seconds(True) == pytest.approx(0.0)
        assert numeric_seconds("300") == pytest.approx(0.0)
        assert numeric_seconds(301) == pytest.approx(301.0)

    def test_known_duration_prefers_explicit_seconds(self) -> None:
        task = _task(audio_duration_seconds=312.5, audio_duration=1.0)
        assert known_duration_seconds(task) == pytest.approx(312.5)

    def test_known_duration_reads_meta_ms(self) -> None:
        from types import SimpleNamespace

        task = SimpleNamespace(
            audio_duration_seconds=None,
            audio_duration=None,
            meta_data={"audio_duration_ms": 330000},
        )
        assert known_duration_seconds(task) == pytest.approx(330.0)


@pytest.mark.unit
class TestShouldAutoStructure:
    def test_true_for_long_audio_without_caption_prompt(self) -> None:
        task = _task(
            audio_duration_seconds=AUTO_STRUCTURE_MIN_SECONDS,
            audio_duration=AUTO_STRUCTURE_MIN_SECONDS,
        )
        assert should_auto_structure(task, "raw transcript") is True

    def test_false_for_short_audio(self) -> None:
        task = _task(
            audio_duration_seconds=AUTO_STRUCTURE_MIN_SECONDS - 1,
            audio_duration=AUTO_STRUCTURE_MIN_SECONDS - 1,
        )
        assert should_auto_structure(task, "raw transcript") is False

    def test_false_when_user_prompt_present(self) -> None:
        task = _task(
            audio_duration_seconds=700,
            audio_duration=700,
            meta_data={"user_prompt": "خلاصه کن"},
        )
        assert should_auto_structure(task, "raw transcript") is False

    def test_false_for_empty_transcript(self) -> None:
        task = _task(audio_duration_seconds=700, audio_duration=700)
        assert should_auto_structure(task, "   ") is False


@pytest.mark.unit
class TestMaybeStructureLongTranscript:
    async def test_attaches_notes_from_promptic(self) -> None:
        task = _task(audio_duration_seconds=700, audio_duration=700)
        promptic = MagicMock()
        promptic.uid = "pr-1"
        promptic.result = "## Notes\npoints"
        promptic.task_status = TaskStatusEnum.init
        promptic.save = AsyncMock()

        async def _complete(item: MagicMock, **_kwargs: object) -> MagicMock:
            item.task_status = TaskStatusEnum.completed
            item.result = "## Notes\npoints"
            return item

        with (
            patch(
                "apps.language.promptic.models.PrompticTask.create_item",
                new=AsyncMock(return_value=promptic),
            ) as create,
            patch(
                "apps.language.promptic.services.process_promptic",
                new=AsyncMock(side_effect=_complete),
            ),
        ):
            extras = await maybe_structure_long_transcript(task, "raw transcript")

        assert extras["structured_notes"] == "## Notes\npoints"
        assert extras["auto_structured"] is True
        assert extras["promptic_uid"] == "pr-1"
        created = create.await_args.args[-1]
        assert created["prompt_name"] == "structure"
        assert created["input_variables"]["content"] == "raw transcript"
        assert created["input_variables"]["language"] == "Persian"
        assert "webhook_url" not in created

    async def test_skips_short_audio_without_calling_promptic(self) -> None:
        task = _task(audio_duration_seconds=120, audio_duration=120)
        with patch(
            "apps.language.promptic.models.PrompticTask.create_item",
            new=AsyncMock(),
        ) as create:
            extras = await maybe_structure_long_transcript(task, "raw")
        assert extras == {}
        create.assert_not_awaited()

    async def test_promptic_error_returns_empty(self) -> None:
        task = _task(audio_duration_seconds=700, audio_duration=700)
        promptic = MagicMock()
        promptic.uid = "pr-fail"
        promptic.result = None
        promptic.task_status = TaskStatusEnum.error
        promptic.save = AsyncMock()

        async def _fail(item: MagicMock, **_kwargs: object) -> MagicMock:
            item.task_status = TaskStatusEnum.error
            item.result = None
            return item

        with (
            patch(
                "apps.language.promptic.models.PrompticTask.create_item",
                new=AsyncMock(return_value=promptic),
            ),
            patch(
                "apps.language.promptic.services.process_promptic",
                new=AsyncMock(side_effect=_fail),
            ),
        ):
            extras = await maybe_structure_long_transcript(task, "raw")
        assert extras == {}

    async def test_exception_is_swallowed(self) -> None:
        task = _task(audio_duration_seconds=700, audio_duration=700)
        with patch(
            "apps.language.promptic.models.PrompticTask.create_item",
            new=AsyncMock(side_effect=RuntimeError("db down")),
        ):
            extras = await maybe_structure_long_transcript(task, "raw")
        assert extras == {}


@pytest.mark.unit
class TestSaveResultAutoStructure:
    async def test_keeps_transcript_and_attaches_notes(self) -> None:
        task = _task(audio_duration_seconds=700, audio_duration=700)
        extras = {
            "structured_notes": "## جزوه",
            "auto_structured": True,
            "promptic_uid": "pr-1",
        }
        with patch(
            "apps.transcribe.services.maybe_structure_long_transcript",
            new=AsyncMock(return_value=extras),
        ):
            await save_result(task, "  raw speech  ")

        assert task.result == "raw speech"
        assert task.task_status == TaskStatusEnum.completed
        assert task.provider_meta["structured_notes"] == "## جزوه"
        assert task.provider_meta["auto_structured"] is True
        assert task.provider_meta["usage"]["audio_duration_seconds"] == pytest.approx(
            700
        )
        # v0.1.85 added progress phases: a long transcript first announces
        # "structuring" (the notes take an LLM call), then completes.
        emits = task.update_and_emit.await_args_list
        assert [call.kwargs for call in emits] == [
            {"processing_phase": "structuring"},
            {"task_report": "Task processed successfully"},
        ]
        assert task.processing_phase == "completed"

    async def test_short_audio_provider_meta_has_no_notes(self) -> None:
        task = _task(audio_duration_seconds=30, audio_duration=30)
        with patch(
            "apps.transcribe.services.maybe_structure_long_transcript",
            new=AsyncMock(return_value={}),
        ):
            await save_result(task, "short")

        assert task.result == "short"
        assert "structured_notes" not in task.provider_meta
