"""
Meaning review of translations: only word-for-word idioms are patched.

A tester's report (23 Nov 2026): «long march through the institutions» came
out as «راهپیمایی طولانی در نهادها». The translate prompt now runs a notes
pass beside the translation and patches the spans the notes flag.
"""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.language.promptic import meaning_review as mr
from apps.language.promptic.services import process_promptic

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "apps/language/promptic/prompts"
SOURCE = "Fifty years later, the long march through the institutions is complete."
LITERAL = "پنجاه سال بعد، راهپیمایی طولانی\nدر نهادها به پایان رسیده است."
NOTES = "- long march through the institutions — gradual takeover from within: «نفوذ تدریجی در نهادها»"
FIXED = "پنجاه سال بعد، نفوذ تدریجی در نهادها به پایان رسیده است."
REVIEW = '{"items": [{"expression": "long march", "old": "راهپیمایی طولانی در نهادها", "ok": false, "new": "نفوذ تدریجی در نهادها"}]}'


@pytest.mark.unit
class TestApplyPatches:
    def test_matches_across_a_line_break_or_zwnj(self) -> None:
        text, applied, missed = mr.apply_patches(
            "می‌خواهند با\nembargo عرضه شوند",
            [{"old": "می خواهند با embargo", "new": "X"}],
        )
        assert (text, applied, missed) == ("X عرضه شوند", 1, [])

    def test_same_span_twice_fixes_first_then_second_occurrence(self) -> None:
        text, applied, _ = mr.apply_patches(
            "«الف» و بعد «الف»",
            [{"old": "الف", "new": "ب"}, {"old": "الف", "new": "ج"}],
        )
        assert (text, applied) == ("«ب» و بعد «ج»", 2)

    def test_a_span_not_in_the_draft_changes_nothing(self) -> None:
        assert mr.apply_patches("متن", [{"old": "غایب", "new": "x"}]) == (
            "متن",
            0,
            ["غایب"],
        )


@pytest.mark.unit
class TestParsePatches:
    def test_keeps_only_fixes(self) -> None:
        raw = (
            '```json\n{"items": [{"old": "a", "ok": true, "new": ""},'
            ' {"old": "b", "ok": false, "new": "c"}, {"old": "", "ok": false, "new": "d"}]}\n```'
        )
        assert mr.parse_patches(raw) == [{"old": "b", "new": "c"}]

    def test_a_reply_cut_off_keeps_its_complete_items(self) -> None:
        # gemini spent 7,679 of 8,000 output tokens thinking (27 Nov 2026)
        raw = (
            '```json\n{"items": [{"expression": "x", "old": "a", "ok": false, '
            '"new": "b"}, {"expression": "y", "old": "c", "ok": false, "new": "d'
        )
        assert mr.parse_patches(raw) == [{"old": "a", "new": "b"}]

    def test_not_json_raises(self) -> None:
        with pytest.raises(ValueError):
            mr.parse_patches("sorry, I cannot")

    def test_none_means_no_notes(self) -> None:
        assert not mr.has_notes("NONE")
        assert not mr.has_notes("  none.\n")
        assert mr.has_notes(NOTES)


def _task(content: str) -> MagicMock:
    task = MagicMock()
    task.prompt_name = "translate"
    task.input_variables = {"content": content, "language": "Persian"}
    task.meta_data = None
    task.user_id = "user_1"
    task.workspace_id = None
    task.uid = "task_1"

    async def _update_and_emit(**kwargs: object) -> MagicMock:
        for key, value in kwargs.items():
            setattr(task, key, value)
        return task

    task.update_and_emit = AsyncMock(side_effect=_update_and_emit)
    return task


async def _run(content: str, notes: str = NOTES, review: str | Exception = REVIEW):
    calls: list[str] = []

    async def fake_llm(system: str, user: str, **_kwargs: object):
        meta = {"model": "codex/gpt-6-luna", "usage": {"total_tokens": 9}}
        if user.startswith("Read the text below"):
            calls.append("notes")
            return notes, meta
        if user.startswith("Source:"):
            calls.append("review")
            if isinstance(review, Exception):
                raise review
            return review, meta
        calls.append("translate")
        return LITERAL, meta

    with (
        patch("apps.language.promptic.services.Settings") as settings,
        patch(
            "apps.language.promptic.services.finance.check_quota",
            new_callable=AsyncMock,
            return_value=10**9,
        ),
        patch(
            "apps.language.promptic.services.finance.meter_cost",
            new_callable=AsyncMock,
            return_value=None,
        ),
        patch(
            "apps.language.promptic.services.finance.estimate_text_cost",
            return_value=1.0,
        ),
        patch(
            "apps.language.promptic.services.timed_source_segments",
            new_callable=AsyncMock,
            return_value=None,
        ),
        patch("apps.language.promptic.services.call_openrouter", side_effect=fake_llm),
    ):
        settings.prompts_dir = PROMPTS_DIR
        settings.llm_chain_deadline_s = 240
        settings.llm_chain_background_deadline_s = 600
        task = await process_promptic(_task(content))
    return task, calls


@pytest.mark.unit
async def test_literal_idiom_is_patched_and_billed() -> None:
    task, calls = await _run(SOURCE)
    assert task.task_status == TaskStatusEnum.completed
    assert task.result == FIXED
    assert sorted(calls) == ["notes", "review", "translate"]
    review = task.provider_meta["meaning_review"]
    assert (review["depth"], review["applied"], review["missed"]) == ("reviewed", 1, 0)
    assert task.usage_amount == pytest.approx(3.0)  # translation + notes + review


@pytest.mark.unit
async def test_plain_text_gets_no_review_call() -> None:
    task, calls = await _run(SOURCE, notes="NONE")
    assert task.result == LITERAL
    assert sorted(calls) == ["notes", "translate"]
    assert task.provider_meta["meaning_review"]["depth"] == "plain"


@pytest.mark.unit
async def test_a_failed_review_keeps_the_translation() -> None:
    task, _ = await _run(SOURCE, review=RuntimeError("all models failed"))
    assert task.task_status == TaskStatusEnum.completed
    assert task.result == LITERAL
    assert "error" in task.provider_meta["meaning_review"]


@pytest.mark.unit
async def test_a_reply_that_is_not_json_keeps_the_translation() -> None:
    task, _ = await _run(SOURCE, review="I changed it for you.")
    assert task.result == LITERAL


@pytest.mark.unit
async def test_source_over_max_chars_is_not_reviewed() -> None:
    long = (SOURCE + "\n\n") * 4000  # > 60000 chars: chunked, no notes pass
    task, calls = await _run(long)
    assert "notes" not in calls and "review" not in calls
    assert "meaning_review" not in task.provider_meta
