"""
The summarize prompt's output language is decided in code, never by the model.

Before: the template said "same language as the source" and the model had to
detect it; codex/gpt-6-luna wrote Persian for 3 of 9 English lab sources
(hub lab/summarization/FINDINGS_2026-10-24.md). Now `language` always names
the output language: the caller's choice when given, else the source's
language detected from its script.
"""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.language.promptic.engine import PromptEngine, extract_model_config
from apps.language.promptic.engine.engine import PromptDataError
from apps.language.promptic.engine.output_language import (
    SOURCE_LANGUAGE,
    detect_source_language,
    normalize_language,
    resolve_language_variables,
    resolve_output_language,
)
from apps.language.promptic.services import invoke_stream, process_promptic

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "apps/language/promptic/prompts"
SUMMARIZE = PROMPTS_DIR / "summarize.yaml"

ENGLISH = (
    "The council voted to raise the bus fare by 10 percent from March. Two "
    "members objected that the increase hits low-income riders, and the mayor "
    "asked for a review of concession fares before the vote is final. "
) * 3
PERSIAN = (
    "شورای شهر به افزایش ده‌درصدی کرایهٔ اتوبوس از اسفند رأی داد. دو عضو مخالف "
    "بودند و شهردار خواست پیش از نهایی شدن، تخفیف‌ها بازبینی شود. "
) * 3
ARABIC = (
    "صوّت المجلس على زيادة تعرفة الحافلات بنسبة عشرة في المئة ابتداءً من آذار، "
    "واعترض عضوان لأن الزيادة تضر بالركاب ذوي الدخل المحدود. "
) * 3
FRENCH = (
    "Le conseil municipal a voté une hausse de dix pour cent du tarif des bus "
    "à partir de mars, malgré l'opposition de deux élus. "
) * 3
PERSIAN_TYPOGRAPHY = "نیم‌فاصله"


def _render(variables: dict) -> tuple[str, str]:
    system, user, _fmt = PromptEngine(base_dir=PROMPTS_DIR).generate(
        SUMMARIZE, variables
    )
    return system, user


def _named_language(user: str) -> str:
    return user.split("<output_language>")[1].split("</output_language>")[0].strip()


# ---------- detection and normalisation ----------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (ENGLISH, "English"),
        (PERSIAN, "Persian"),
        (ARABIC, "Arabic"),
        (PERSIAN + " REST API, JSON, Kubernetes ", "Persian"),
        ("[متادیتای فایل]\nعنوان: fares\n\n[محتوا]\n" + ENGLISH, "English"),
        (FRENCH, None),  # Latin script but not English: not mislabelled
        ("", None),
        ("123 456 --- !!!", None),
        (None, None),
    ],
)
def test_detect_source_language(text, expected) -> None:
    assert detect_source_language(text) == expected


@pytest.mark.unit
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("fa", "Persian"),
        ("Persian", "Persian"),
        ("فارسی", "Persian"),
        ("en", "English"),
        ("ENGLISH", "English"),
        ("ar", "Arabic"),
        ("German", "German"),  # unknown spellings pass through as given
        ("auto", None),
        ("auto-detect", None),
        ("", None),
        (None, None),
    ],
)
def test_normalize_language(value, expected) -> None:
    assert normalize_language(value) == expected


@pytest.mark.unit
def test_resolve_output_language_caller_wins_then_source_then_fixed_fallback():
    assert resolve_output_language("fa", ENGLISH) == "Persian"
    assert resolve_output_language("auto", ENGLISH) == "English"
    assert resolve_output_language(None, PERSIAN) == "Persian"
    assert resolve_output_language("auto", FRENCH) == SOURCE_LANGUAGE


@pytest.mark.unit
def test_resolve_language_variables_only_for_opted_in_prompts() -> None:
    variables = {"content": ENGLISH, "language": "auto"}
    resolved = resolve_language_variables({"output_language": "source"}, variables)
    assert resolved["language"] == "English"
    assert variables["language"] == "auto"  # input left untouched
    assert resolve_language_variables({}, variables) is variables


@pytest.mark.unit
def test_output_language_key_is_validated() -> None:
    assert extract_model_config({"output_language": "source"}) == {
        "output_language": "source"
    }
    assert "output_language" not in extract_model_config({"model": "x"})
    with pytest.raises(PromptDataError, match="output_language"):
        extract_model_config({"output_language": "user"}, source="p.yaml")


@pytest.mark.unit
def test_summarize_yaml_opts_in() -> None:
    cfg = PromptEngine(base_dir=PROMPTS_DIR).load_model_config(SUMMARIZE)
    assert cfg["output_language"] == "source"


# ---------- the rendered prompt ----------


@pytest.mark.unit
def test_english_source_on_auto_names_english_and_drops_persian_cues() -> None:
    system, user = _render({"content": ENGLISH, "language": "auto"})
    assert _named_language(user) == "English"
    assert "Output language: English." in system
    assert '"Key points:"' in system
    assert '"(unclear)"' in system
    assert PERSIAN_TYPOGRAPHY not in system
    assert "نکات مهم" not in system
    assert "نامفهوم" not in system


@pytest.mark.unit
def test_persian_source_on_auto_names_persian_with_persian_typography() -> None:
    system, user = _render({"content": PERSIAN, "language": "auto"})
    assert _named_language(user) == "Persian"
    assert "Output language: Persian." in system
    assert PERSIAN_TYPOGRAPHY in system
    assert "«نکات مهم:»" in system
    assert "«(نامفهوم)»" in system
    assert "Key points" not in system


@pytest.mark.unit
def test_persian_output_writes_person_and_place_names_in_persian_script() -> None:
    """A Persian summary of an English source writes میناب, not Minab."""
    system, _user = _render({"content": ENGLISH, "language": "fa"})
    assert "person and place names in Persian script" in system
    assert "Keep technical terms, product names, code, URLs and handles" in system
    assert "Keep names and technical terms as in the source" not in system
    assert "script of a person or place name changes to Persian" in system


@pytest.mark.unit
@pytest.mark.parametrize("language", ["English", "Arabic", "German"])
def test_other_output_languages_keep_names_as_in_the_source(language) -> None:
    system, _user = _render({"content": ENGLISH, "language": language})
    assert "Keep names and technical terms as in the source." in system
    assert "year and name exactly as the source has it" in system
    assert "Persian script" not in system


@pytest.mark.unit
def test_missing_language_variable_follows_the_source() -> None:
    _system, user = _render({"content": ENGLISH})
    assert _named_language(user) == "English"


@pytest.mark.unit
def test_callers_language_wins_over_the_source() -> None:
    """The "user's language" policy: the caller names it per request."""
    system, user = _render({"content": PERSIAN, "language": "English"})
    assert _named_language(user) == "English"
    assert PERSIAN_TYPOGRAPHY not in system
    system, user = _render({"content": ENGLISH, "language": "fa"})
    assert _named_language(user) == "Persian"
    assert PERSIAN_TYPOGRAPHY in system


@pytest.mark.unit
def test_unrecognised_source_language_gets_a_fixed_instruction() -> None:
    system, user = _render({"content": FRENCH, "language": "auto"})
    assert _named_language(user) == SOURCE_LANGUAGE
    assert f"Output language: {SOURCE_LANGUAGE}." in system
    assert PERSIAN_TYPOGRAPHY not in system


@pytest.mark.unit
def test_template_has_no_model_side_language_choice() -> None:
    raw = SUMMARIZE.read_text(encoding="utf-8")
    assert "Same language as the source" not in raw
    assert "the source's language (English" not in raw
    assert "When the output is\n  Persian" not in raw
    assert "<output_language>\n  {{ language }}\n  </output_language>" in raw


# ---------- services: the resolved language reaches the call and the task ----------


def _task(content: str, language: str | None = "auto") -> MagicMock:
    task = MagicMock()
    task.prompt_name = "summarize"
    task.input_variables = {"content": content}
    if language is not None:
        task.input_variables["language"] = language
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


def _patches() -> tuple:
    return (
        patch("apps.language.promptic.services.Settings"),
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


@pytest.mark.unit
async def test_process_promptic_sends_the_named_language_and_records_it() -> None:
    calls: list[tuple[str, str]] = []

    async def fake_llm(system: str, user: str, **_kwargs: object):
        calls.append((system, user))
        return "Summary.", {"model": "codex/gpt-6.1-sol", "usage": {"total_tokens": 9}}

    task = _task(ENGLISH)
    s, q, m, e = _patches()
    with (
        s as settings,
        q,
        m,
        e,
        patch("apps.language.promptic.services.call_openrouter", side_effect=fake_llm),
    ):
        settings.prompts_dir = PROMPTS_DIR
        settings.llm_chain_deadline_s = 240
        settings.llm_chain_background_deadline_s = 600
        result = await process_promptic(task)

    assert result.task_status == TaskStatusEnum.completed
    system, user = calls[0]
    assert _named_language(user) == "English"
    assert "Output language: English." in system
    assert PERSIAN_TYPOGRAPHY not in system
    # the stored task shows the language that was actually used, not "auto"
    assert task.input_variables["language"] == "English"


@pytest.mark.unit
async def test_invoke_stream_resolves_the_language_before_streaming() -> None:
    seen: list[tuple[str, str]] = []

    async def fake_stream(system: str, user: str, **_kwargs: object):
        seen.append((system, user))
        yield "خلاصه", None
        yield "", {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}

    task = _task(PERSIAN)
    s, q, m, e = _patches()
    with (
        s as settings,
        q,
        m,
        e,
        patch(
            "apps.language.promptic.services.call_openrouter_stream",
            side_effect=fake_stream,
        ),
    ):
        settings.prompts_dir = PROMPTS_DIR
        settings.llm_chain_deadline_s = 240
        settings.llm_chain_background_deadline_s = 600
        pieces = [piece async for piece in invoke_stream(task)]

    assert pieces == ["خلاصه"]
    system, user = seen[0]
    assert _named_language(user) == "Persian"
    assert PERSIAN_TYPOGRAPHY in system
    assert task.input_variables["language"] == "Persian"
