"""
Meaning review of translations: only word-for-word idioms are patched.

A tester's report (23 Nov 2026): «long march through the institutions» came
out as «راهپیمایی طولانی در نهادها». The translate prompt now runs a notes
pass beside the translation and patches the spans the notes flag.
"""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.language.promptic import meaning_review as mr
from apps.language.promptic.engine import PromptEngine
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

    def test_a_fix_containing_its_span_is_not_patched_again(self) -> None:
        # review finding: patches matched inside an earlier replacement
        text, applied, _ = mr.apply_patches(
            "«کالیسون» و «کالیسون»",
            [{"old": "کالیسون", "new": "کالیسون (نصب حضوری)"}] * 2,
        )
        assert text == "«کالیسون (نصب حضوری)» و «کالیسون (نصب حضوری)»"
        assert applied == 2

    def test_a_span_inside_a_longer_word_is_not_matched(self) -> None:
        assert mr.apply_patches("کتابخانه", [{"old": "کتاب", "new": "x"}])[1] == 0

    def test_a_very_short_span_is_refused(self) -> None:
        assert mr.apply_patches("او و ما", [{"old": "و", "new": "یا"}])[0] == "او و ما"

    def test_a_loose_match_never_crosses_a_blank_line(self) -> None:
        draft = "پایان بند اول\n\nآغاز بند دوم"
        text, applied, _ = mr.apply_patches(draft, [{"old": "اول آغاز", "new": "x"}])
        assert (text, applied) == (draft, 0)

    def test_a_fix_far_longer_than_its_span_is_refused(self) -> None:
        patch_ = {"old": "یک عبارت", "new": "x" * 500}
        assert mr.apply_patches("یک عبارت", [patch_])[1] == 0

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


async def _run(
    content: str,
    notes: str = NOTES,
    review: str | Exception = REVIEW,
    *,
    timeout_s: float | None = None,
    slow_review: bool = False,
):
    calls: list[str] = []

    async def fake_llm(system: str, user: str, **_kwargs: object):
        meta = {"model": "codex/gpt-6-luna", "usage": {"total_tokens": 9}}
        if user.startswith("Read the text below"):
            calls.append("notes")
            return notes, meta
        if user.startswith("Source:"):
            calls.append("review")
            if slow_review:
                await asyncio.sleep(5)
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
        load = PromptEngine.load_model_config

        def load_config(self: PromptEngine, path: Path) -> dict:
            cfg = load(self, path)
            if timeout_s is not None:
                cfg["meaning_review"] = {
                    **cfg["meaning_review"],
                    "timeout_s": timeout_s,
                }
            return cfg

        with patch.object(PromptEngine, "load_model_config", load_config):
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
async def test_the_notes_text_is_not_kept_with_the_bill() -> None:
    task, _ = await _run(SOURCE)
    review = task.provider_meta["meaning_review"]
    assert "notes" not in review
    assert review["notes_chars"] == len(NOTES)


@pytest.mark.unit
async def test_a_slow_review_keeps_the_translation() -> None:
    task, _ = await _run(SOURCE, timeout_s=0.2, slow_review=True)
    assert task.task_status == TaskStatusEnum.completed
    assert task.result == LITERAL
    assert task.provider_meta["meaning_review"]["depth"] == "timeout"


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


BOOK = (SOURCE + "\n\n") * 4000  # > max_chars (60000): reviewed part by part


@pytest.mark.unit
async def test_a_book_is_reviewed_part_by_part_and_billed() -> None:
    task, calls = await _run(BOOK)
    parts = task.provider_meta["chunk_count"]
    assert parts > 1
    assert calls.count("notes") == parts
    assert calls.count("review") == parts
    assert task.result.split("\n\n") == [FIXED] * parts
    review = task.provider_meta["meaning_review"]
    assert (review["depth"], review["parts"], review["applied"]) == (
        "per_part",
        parts,
        parts,
    )
    # the context pass, then per part: translation, notes and review
    assert task.usage_amount == pytest.approx(1 + 3 * parts)


@pytest.mark.unit
async def test_a_plain_book_gets_no_review_call() -> None:
    task, calls = await _run(BOOK, notes="NONE")
    parts = task.provider_meta["chunk_count"]
    assert "review" not in calls
    assert task.result.split("\n\n") == [LITERAL] * parts
    assert task.provider_meta["meaning_review"]["plain"] == parts


@pytest.mark.unit
async def test_a_failed_part_review_keeps_the_book() -> None:
    task, _ = await _run(BOOK, review=RuntimeError("all models failed"))
    parts = task.provider_meta["chunk_count"]
    assert task.task_status == TaskStatusEnum.completed
    assert task.result.split("\n\n") == [LITERAL] * parts
    assert task.provider_meta["meaning_review"]["failed"] == parts


@pytest.mark.unit
def test_the_quota_check_counts_the_review_calls() -> None:
    from apps.language.promptic.services import _estimate_preflight_cost

    variables = {"content": BOOK}
    with patch(
        "apps.language.promptic.services.finance.estimate_text_cost",
        side_effect=lambda model, usage: usage["total_tokens"],
    ):
        plain = _estimate_preflight_cost({"model": "m"}, variables)
        reviewed = _estimate_preflight_cost(
            {"model": "m", "meaning_review": {"max_chars": 60000}}, variables
        )
    assert reviewed == pytest.approx(plain * 2.5, rel=0.01)
