"""«مستند برای حرفم»: only a quotation found word for word in a source is accepted."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.dictation import quotes, services
from apps.dictation.schemas import CleanupRequest
from apps.language.promptic.engine import PromptEngine
from tests.unit.test_dictation_rewrite import PROMPTS_DIR

POEM = "ای دل فرو رو در غمش کالصبر مفتاح الفرج\nچندان فرو خور اندهان"
RESULTS = [
    {
        "title": "گنجور » مولانا » دیوان شمس",
        "url": "https://ganjoor.net/moulavi/shams/ghazalsh/sh519",
        "snippet": POEM,
    },
    {
        "title": "Before the Startup",
        "url": "https://paulgraham.com/b.html",
        "snippet": "x",
    },
]
TEXT = "صبر کردن مهمه"


def _answer(**fields: object) -> str:
    return json.dumps({
        "n": 1,
        "quote": "ای دل فرو رو در غمش",
        "author": "مولانا",
        **fields,
    })


@pytest.mark.unit
class TestBuild:
    def test_accepts_a_quote_found_in_its_source(self) -> None:
        built = quotes.build(TEXT, _answer(), RESULTS)
        assert built == f"{TEXT}\n\n«ای دل فرو رو در غمش»\n— مولانا (ganjoor.net)"

    def test_arabic_letters_and_diacritics_do_not_matter(self) -> None:
        raw = _answer(quote="اي دل فُرو رو در غمش")
        assert quotes.build(TEXT, raw, RESULTS)

    def test_refuses_a_quote_that_is_not_in_the_source(self) -> None:
        assert (
            quotes.build(TEXT, _answer(quote="صبر کن که صبر تلخ است"), RESULTS) is None
        )

    def test_refuses_the_quote_of_another_result(self) -> None:
        assert quotes.build(TEXT, _answer(n=2), RESULTS) is None

    def test_refuses_an_author_the_source_does_not_name(self) -> None:
        assert quotes.build(TEXT, _answer(author="حافظ"), RESULTS) is None

    def test_refuses_no_author_none_and_bad_answers(self) -> None:
        assert quotes.build(TEXT, _answer(author=""), RESULTS) is None
        assert quotes.build(TEXT, '{"none": true}', RESULTS) is None
        assert quotes.build(TEXT, "not json", RESULTS) is None
        assert quotes.build(TEXT, _answer(n=9), RESULTS) is None
        assert quotes.build(TEXT, _answer(quote="ای دل"), RESULTS) is None

    def test_accepts_a_fenced_answer(self) -> None:
        assert quotes.build(TEXT, f"```json\n{_answer()}\n```", RESULTS)


@pytest.mark.unit
class TestRequestAndPrompt:
    def test_quote_is_a_write_kind(self) -> None:
        assert CleanupRequest(text="x", style="write", write_kind="quote")

    def test_prompt_shows_sources_and_asks_for_json(self) -> None:
        engine = PromptEngine(base_dir=PROMPTS_DIR)
        system, user, _ = engine.generate(
            PROMPTS_DIR / "keyboard_rewrite.yaml",
            {"content": TEXT, "style": "quote", "terms": "", "sources": "[1] SRC"},
        )
        assert "[1] SRC" in system
        assert "word for word" in system
        assert "JSON object" in user
        assert "Clean up speech slips" not in system


@pytest.mark.unit
class TestService:
    async def _run(self, model_answer: str, found: list[dict]) -> SimpleNamespace:
        task = MagicMock(uid="p1")
        task.task_status = TaskStatusEnum.init
        task.result = None
        task.error = None

        async def update(**fields: object) -> None:
            for name, value in fields.items():
                setattr(task, name, value)

        task.update_and_emit = update

        async def process(*_a: object, **_k: object) -> None:
            task.task_status = TaskStatusEnum.completed
            task.result = model_answer

        with (
            patch.object(services, "get_vocabulary_terms", AsyncMock(return_value=[])),
            patch.object(
                services.PrompticTask, "create_item", AsyncMock(return_value=task)
            ) as create_item,
            patch.object(services.promptic_services, "process_promptic", process),
            patch.object(services, "plan_covers", AsyncMock(return_value=False)),
            patch.object(
                services,
                "run_search",
                AsyncMock(return_value=SimpleNamespace(results=found)),
            ),
        ):
            await services.cleanup_dictation(
                text=TEXT,
                tenant_id="t",
                user_id="u",
                workspace_id="ws",
                style="write",
                write_kind="quote",
            )
        return SimpleNamespace(task=task, payload=create_item.await_args.args[0])

    async def test_a_checked_quote_follows_the_text(self) -> None:
        run = await self._run(_answer(), RESULTS)
        assert run.task.task_status == TaskStatusEnum.completed
        assert run.task.result.startswith(f"{TEXT}\n\n«ای دل فرو رو در غمش»")
        variables = run.payload["input_variables"]
        assert variables["style"] == "quote"
        assert "[1] گنجور" in variables["sources"]
        assert run.payload["meta_data"]["style"] == "write"

    async def test_a_made_up_quote_is_a_failed_task_that_is_refunded(self) -> None:
        run = await self._run(_answer(quote="جمله‌ای که در هیچ منبعی نیست"), RESULTS)
        assert run.task.task_status == TaskStatusEnum.error
        assert run.task.error == services.REWRITE_FAILED
        assert run.task.result is None

    async def test_no_search_results_is_a_failed_task(self) -> None:
        run = await self._run('{"none": true}', [])
        assert run.task.task_status == TaskStatusEnum.error
        assert run.payload["input_variables"]["sources"] == "(no results)"


@pytest.mark.unit
def test_only_trusted_sites_are_used() -> None:
    mixed = [
        {"url": "https://www.ganjoor.net/a"},
        {"url": "https://adsio.ir/q"},
        {"url": "https://fa.wikiquote.org/x"},
        {"url": "https://ganjoor.net.evil.com/x"},
    ]
    assert [item["url"] for item in quotes.trusted(mixed)] == [
        "https://www.ganjoor.net/a",
        "https://fa.wikiquote.org/x",
    ]
