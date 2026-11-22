"""Map -> reduce summaries of very long sources (summarize.yaml chunk_mode)."""

import re
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.language.promptic.engine import PromptEngine
from apps.language.promptic.engine.chunking import overlap_tail, split_balanced
from apps.language.promptic.services import (
    _missing_parts_notice,
    invoke_stream,
    process_promptic,
)

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "apps/language/promptic/prompts"
MAP_MARK = "You take notes on one part"
MERGE_MARK = "You merge the notes"


def _task(content: str, language: str = "auto") -> MagicMock:
    task = MagicMock()
    task.prompt_name = "summarize"
    task.input_variables = {"content": content, "language": language}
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


def _transcript(chars: int) -> str:
    """Build a speaker-turn transcript (single newlines only), about ``chars`` long."""
    lines = []
    size = 0
    i = 0
    while size < chars:
        line = f"Speaker {i % 4}: point number {i} about budget item {i} is agreed."
        lines.append(line)
        size += len(line) + 1
        i += 1
    return "\n".join(lines)


class _FakeLLM:
    """Stands in for call_openrouter; records every call by kind."""

    def __init__(
        self, fail_parts: set[int] | None = None, *, fail_single: bool = False
    ) -> None:
        self.fail_parts = fail_parts or set()
        self.fail_single = fail_single
        self.maps: list[str] = []
        self.merges: list[str] = []
        self.reduces: list[tuple[str, str]] = []

    async def __call__(
        self, system: str, user: str, **kwargs: object
    ) -> tuple[str, dict[str, object]]:
        meta = {"model": "codex/gpt-6.1-sol", "usage": {"total_tokens": 10}}
        if system.startswith(MAP_MARK) or MAP_MARK in system:
            self.maps.append(user)
            part = int(re.search(r"This is part (\d+) of", user).group(1))
            if part in self.fail_parts:
                error = RuntimeError("every model of the chain failed")
                raise error
            return f"- note of part {part}", meta
        if MERGE_MARK in system:
            self.merges.append(user)
            parts = re.findall(r"\[part (\d+)\]", user)
            return f"[part {parts[0]}]\n- merged {'+'.join(parts)}", meta
        if self.fail_single and "consecutive parts" not in system:
            error = RuntimeError("400 context length exceeded")
            raise error
        self.reduces.append((system, user))
        return "خلاصه نهایی\nنکات مهم:\n- نکته", meta


def _patches(fake: _FakeLLM, prompts_dir: Path = PROMPTS_DIR) -> tuple:
    settings = patch("apps.language.promptic.services.Settings")
    return (
        settings,
        patch(
            "apps.language.promptic.services.call_openrouter", side_effect=fake.__call__
        ),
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
    )


async def _run(fake: _FakeLLM, task: MagicMock, prompts_dir: Path = PROMPTS_DIR):
    s, c, q, m, e = _patches(fake)
    with s as mock_settings, c, q, m as mock_meter, e:
        mock_settings.prompts_dir = prompts_dir
        mock_settings.llm_chain_background_deadline_s = 600
        mock_settings.llm_chain_deadline_s = 240
        result = await process_promptic(task)
    return result, mock_meter


# ---------- splitter ----------


@pytest.mark.unit
def test_split_balanced_round_trips_and_respects_limit() -> None:
    text = _transcript(100_000)
    parts = split_balanced(text, 26_500)
    assert "".join(parts) == text
    assert all(len(p) <= 26_500 for p in parts)
    assert len(parts) == 4
    # near-equal: the last part is not a tiny tail
    assert min(len(p) for p in parts) > 0.7 * max(len(p) for p in parts)
    # cuts fall on line boundaries, never mid-word
    assert all(p.endswith("\n") for p in parts[:-1])


@pytest.mark.unit
def test_split_balanced_prefers_sentences_then_spaces() -> None:
    text = " ".join(f"Sentence {i} ends here." for i in range(2000))
    parts = split_balanced(text, 5000)
    assert "".join(parts) == text
    assert all(p.endswith(". ") for p in parts[:-1])
    words = "word " * 5000
    assert all(p.endswith(" ") for p in split_balanced(words, 3000)[:-1])


@pytest.mark.unit
def test_split_balanced_short_and_empty() -> None:
    assert split_balanced("", 10) == []
    assert split_balanced("short", 10) == ["short"]
    with pytest.raises(ValueError, match="positive"):
        split_balanced("abc", 0)


@pytest.mark.unit
def test_overlap_tail_is_a_suffix_starting_at_a_boundary() -> None:
    text = _transcript(10_000)
    tail = overlap_tail(text, 1500)
    assert text.endswith(tail)
    assert 700 <= len(tail) <= 1500
    assert tail.startswith("Speaker")
    assert overlap_tail(text, 0) == ""
    assert overlap_tail("abc", 10) == "abc"


# ---------- prompt file ----------


@pytest.mark.unit
def test_summarize_yaml_enables_map_reduce() -> None:
    cfg = PromptEngine(base_dir=PROMPTS_DIR).load_model_config(
        PROMPTS_DIR / "summarize.yaml"
    )
    assert cfg["chunk_mode"] == "map_reduce"
    mr = cfg["map_reduce"]
    assert mr["min_chars"] >= 150_000
    assert 50_000 <= mr["fallback_min_chars"] <= 80_000
    assert 25_000 <= mr["part_chars"] <= 30_000
    assert 1_000 <= mr["overlap_chars"] <= 2_000
    assert "chunk_max_chars" not in cfg  # never concatenated gists


@pytest.mark.unit
def test_v3_length_follows_content_not_source_size() -> None:
    """v3 has no <length_guidance>; the cap is one Telegram message."""
    engine = PromptEngine(base_dir=PROMPTS_DIR)
    for variables in (
        {"content": "- short notes", "language": "auto", "source_chars": 150_000},
        {"content": "x" * 100, "language": "auto"},
    ):
        system, user, _fmt = engine.generate(PROMPTS_DIR / "summarize.yaml", variables)
        assert "<length_guidance>" not in user
        assert "source (~" not in user
        assert "about 3,000 characters" in system
        # four quality criteria (owner, 2026-11-22): at most a third, never padded
        assert "at most one third of the source's length" in system
        assert "Never pad" in system
        assert "Keywords:" in system or "کلیدواژه" in system


# ---------- services ----------


@pytest.mark.unit
async def test_below_threshold_is_one_call_even_above_part_size() -> None:
    fake = _FakeLLM()
    result, _meter = await _run(fake, _task(_transcript(50_000)))
    assert result.task_status == TaskStatusEnum.completed
    assert fake.maps == []
    assert len(fake.reduces) == 1
    # one call with the summary prompt over the whole source, not notes
    system, user = fake.reduces[0]
    assert "Summarize this source faithfully" in user
    assert "point number 0 about budget item 0" in user
    assert "notes taken" not in system


@pytest.mark.unit
async def test_long_source_maps_each_part_then_reduces_once() -> None:
    content = _transcript(250_000)
    fake = _FakeLLM()
    result, meter = await _run(fake, _task(content))

    assert result.task_status == TaskStatusEnum.completed
    parts = len(fake.maps)
    assert parts == 10
    assert len(fake.reduces) == 1
    assert fake.merges == []
    # parts after the first see the previous tail as context only
    assert "<previous_context>" not in fake.maps[0]
    assert all("<previous_context>" in u for u in fake.maps[1:])
    # every map input fits part_chars plus the prompt wrapper
    assert all(len(u) < 28_000 + 500 for u in fake.maps)
    system, user = fake.reduces[0]
    assert MAP_MARK not in system
    assert f"notes taken\nfrom {parts} consecutive parts" in system
    # the original source length reaches the reduce step via reduce_system
    assert f"a source of about {len(content)}" in system
    positions = [user.index(f"note of part {i}") for i in range(1, parts + 1)]
    assert positions == sorted(positions)
    # billing: the sum of every call (maps + reduce)
    assert meter.call_args.args[1] == pytest.approx(parts + 1)
    meta = result.provider_meta
    assert meta["chunk_mode"] == "map_reduce"
    assert meta["chunk_count"] == parts
    assert meta["failed_parts"] == []
    assert len(meta["chunks"]) == parts + 1
    assert result.result.startswith("خلاصه نهایی")


@pytest.mark.unit
async def test_failed_part_is_reported_in_the_summary() -> None:
    fake = _FakeLLM(fail_parts={3})
    result, meter = await _run(fake, _task(_transcript(250_000)))
    assert result.task_status == TaskStatusEnum.completed
    assert result.provider_meta["failed_parts"] == [3]
    assert result.result.endswith(
        _missing_parts_notice([3], 10, "auto", _transcript(250_000))
    )
    # The test transcript is English, so with language=auto the notice is
    # English too (a summary keeps the source's language).
    assert "part 3 of 10" in result.result
    assert "بخش ۳ از ۱۰" not in result.result
    assert "(this part could not be processed)" in fake.reduces[0][1]
    assert meter.call_args.args[1] == pytest.approx(10)  # 9 maps + reduce


@pytest.mark.unit
async def test_most_parts_failing_fails_the_task() -> None:
    fake = _FakeLLM(fail_parts={1, 2, 3, 4, 5, 6})
    result, _meter = await _run(fake, _task(_transcript(250_000)))
    assert result.task_status == TaskStatusEnum.error
    assert "parts failed" in result.error
    assert fake.reduces == []


@pytest.mark.unit
async def test_notes_too_big_are_merged_hierarchically(tmp_path: Path) -> None:
    raw = (PROMPTS_DIR / "summarize.yaml").read_text(encoding="utf-8")
    raw = raw.replace("reduce_max_chars: 60000", "reduce_max_chars: 60")
    (tmp_path / "summarize.yaml").write_text(raw, encoding="utf-8")
    fake = _FakeLLM()
    result, meter = await _run(fake, _task(_transcript(250_000)), tmp_path)
    assert result.task_status == TaskStatusEnum.completed
    assert fake.merges, "notes over reduce_max_chars must be merged first"
    reduce_user = fake.reduces[0][1]
    assert "merged" in reduce_user
    calls = len(fake.maps) + len(fake.merges) + 1
    assert meter.call_args.args[1] == pytest.approx(calls)


@pytest.mark.unit
def test_missing_parts_notice_languages() -> None:
    assert _missing_parts_notice([2, 5], 8, "Persian") == (
        "توجه: بخش‌های ۲، ۵ از ۸ بخش متن پردازش نشد و این خلاصه آن را در بر نمی‌گیرد."
    )
    assert _missing_parts_notice([1], 4, "English").startswith("Note: part 1 of 4")


@pytest.mark.unit
def test_missing_parts_notice_follows_the_source_language_on_auto() -> None:
    english = "The council voted to raise the fare. " * 50
    persian = "شورای شهر به افزایش کرایه رأی داد. " * 50
    assert _missing_parts_notice([1], 4, "auto", english).startswith("Note: part 1")
    assert _missing_parts_notice([1], 4, "auto", persian).startswith("توجه:")
    # an explicitly requested language wins over the source's language
    assert _missing_parts_notice([1], 4, "Persian", english).startswith("توجه:")


@pytest.mark.unit
def test_summarize_prompt_never_forces_persian_on_auto() -> None:
    """A summary keeps the source's language; it must not silently translate."""
    raw = (PROMPTS_DIR / "summarize.yaml").read_text(encoding="utf-8")
    assert "write in Persian unless" not in raw
    assert "output_language: source" in raw
    assert "Output language: {{ language }}" in raw
    # the model never detects the language itself: no "auto" branch is left
    assert "Same language as the source" not in raw
    assert "if language and language not in" not in raw


@pytest.mark.unit
def test_no_prompt_except_translate_forces_persian_output() -> None:
    """Only translate may change the language; others keep the source's."""
    for name in ("minutes", "quiz", "structure", "format_notes", "summarize"):
        raw = (PROMPTS_DIR / f"{name}.yaml").read_text(encoding="utf-8")
        assert "Write in Persian" not in raw, name
        assert "questions in Persian" not in raw, name


@pytest.mark.unit
async def test_stream_path_sends_the_finished_summary_once() -> None:
    fake = _FakeLLM()
    task = _task(_transcript(250_000))
    s, c, q, m, e = _patches(fake)
    with s as mock_settings, c, q, m as mock_meter, e:
        mock_settings.prompts_dir = PROMPTS_DIR
        mock_settings.llm_chain_background_deadline_s = 600
        mock_settings.llm_chain_deadline_s = 240
        pieces = [piece async for piece in invoke_stream(task)]
    assert pieces == ["خلاصه نهایی\nنکات مهم:\n- نکته"]
    assert task.task_status == TaskStatusEnum.completed
    mock_meter.assert_awaited_once()


@pytest.mark.unit
async def test_long_source_that_fits_one_call_stays_one_call() -> None:
    fake = _FakeLLM()
    result, meter = await _run(fake, _task(_transcript(120_000)))
    assert result.task_status == TaskStatusEnum.completed
    assert fake.maps == []
    assert len(fake.reduces) == 1
    assert "chunk_mode" not in result.provider_meta
    assert meter.call_args.args[1] == pytest.approx(1)


@pytest.mark.unit
async def test_failed_one_call_on_long_source_falls_back_to_map_reduce() -> None:
    fake = _FakeLLM(fail_single=True)
    content = _transcript(120_000)
    result, meter = await _run(fake, _task(content))
    assert result.task_status == TaskStatusEnum.completed
    assert len(fake.maps) == 5
    assert len(fake.reduces) == 1
    meta = result.provider_meta
    assert meta["chunk_mode"] == "map_reduce"
    assert "context length" in meta["single_call_error"]
    assert f"a source of about {len(content)}" in fake.reduces[0][0]
    assert meter.call_args.args[1] == pytest.approx(6)  # failed call is not billed


@pytest.mark.unit
async def test_failed_one_call_on_shorter_source_fails_the_task() -> None:
    fake = _FakeLLM(fail_single=True)
    result, _meter = await _run(fake, _task(_transcript(40_000)))
    assert result.task_status == TaskStatusEnum.error
    assert "context length" in result.error
    assert fake.maps == []


@pytest.mark.unit
async def test_failed_part_notice_is_persian_for_a_persian_source() -> None:
    lines = []
    size = 0
    i = 0
    while size < 250_000:
        line = f"گوینده {i % 4}: درباره ردیف بودجه {i} توافق شد."
        lines.append(line)
        size += len(line) + 1
        i += 1
    fake = _FakeLLM(fail_parts={3})
    result, _meter = await _run(fake, _task("\n".join(lines)))

    assert result.task_status == TaskStatusEnum.completed
    assert result.provider_meta["failed_parts"] == [3]
    assert "توجه: بخش ۳ از" in result.result
    assert "Note: part 3" not in result.result
