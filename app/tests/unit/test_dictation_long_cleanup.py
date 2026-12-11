"""
A long dictation never comes back cut (owner, 2026-11-27).

Before: ``/dictation/cleanup`` took 8,000 characters, the cleanup prompts
allowed 1,000 / 1,500 answer tokens, and the model's stop reason was not
read. A long answer cut by the token limit came back as a success and
replaced the dictation. Now the limit fits the longest text, and a stop for
length or a plain cleanup that kept under 60% of the words is never the
answer: a rewrite fails (refunded); a plain cleanup gives the raw text back
(200, cleaned=false) and is refunded too (review 2026-12-01).

The model is the only fake here: the route, the service and promptic run.
"""

from collections.abc import AsyncGenerator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
import pytest_asyncio
import yaml
from beanie.exceptions import CollectionWasNotInitialized
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.dictation import routes, services
from apps.dictation.schemas import MAX_CLEANUP_CHARS, CleanupRequest
from apps.language.promptic import services as promptic_services
from apps.language.promptic.models import PrompticTask
from utils.billing import refunds

PROMPTS_DIR = Path(__file__).parents[2] / "apps" / "language" / "promptic" / "prompts"
SENTENCE = "خب ببین من می‌خوام فردا ساعت چهار با تیم درباره‌ی نسخه‌ی جدید جلسه بذارم. "


def _long_text() -> str:
    """Return a dictation of the longest accepted size, new on every call."""
    head = f"جلسه {uuid4()} "
    return (head + SENTENCE * 200)[:MAX_CLEANUP_CHARS].strip()


class _Model:
    """A fake model: answers with ``reply(text)`` and a finish reason."""

    def __init__(self, reply: object, finish_reason: str = "stop") -> None:
        self.reply = reply
        self.finish_reason = finish_reason
        self.bodies: list[dict] = []

    async def __call__(self, body: dict, **_: object) -> dict:
        self.bodies.append(body)
        user = body["messages"][1]["content"]
        text = user.split("---\n", 1)[1].rsplit("\n---", 1)[0]
        return {
            "id": "gen-1",
            "model": "codex/gpt-6-luna",
            "usage": {"prompt_tokens": 10, "completion_tokens": 10},
            "choices": [
                {
                    "message": {"content": self.reply(text)},
                    "finish_reason": self.finish_reason,
                }
            ],
        }


async def _cleanup(
    monkeypatch: pytest.MonkeyPatch,
    model: _Model,
    text: str,
    style: str | None = None,
    tone_profile: str | None = None,
) -> tuple[str | None, BaseHTTPException | None, AsyncMock, SimpleNamespace]:
    """Call the route; return (text, error, the refund call, the charge)."""
    cancel = AsyncMock()
    charge = SimpleNamespace(uid=str(uuid4()), amount=0.4)

    async def meter_cost(*_: object, meta_data: dict, **__: object) -> SimpleNamespace:
        await refunds.remember_charge(charge, meta_data)
        return charge

    monkeypatch.setattr("utils.billing.finance.cancel_usage", cancel)
    monkeypatch.setattr(
        "utils.billing.finance.check_quota", AsyncMock(return_value=1e9)
    )
    monkeypatch.setattr("utils.billing.finance.meter_cost", meter_cost)
    monkeypatch.setattr(refunds.Settings, "refund_failed_tasks_enabled", True)
    monkeypatch.setattr(
        promptic_services.openrouter_client, "complete_chat_json", model
    )
    user = SimpleNamespace(uid=str(uuid4()), tenant_id="t1", workspace_id="ws1")
    with patch.object(services, "get_vocabulary_terms", AsyncMock(return_value=[])):
        try:
            resp = await routes.cleanup(
                CleanupRequest(text=text, style=style, tone_profile=tone_profile),
                user=user,
            )
        except BaseHTTPException as error:
            return None, error, cancel, charge
    return resp.text, None, cancel, charge


@pytest_asyncio.fixture(autouse=True)
async def _no_tasks_left_behind() -> AsyncGenerator[None]:
    """Remove the tasks this test made: other tests count the tasks in the shared db."""

    async def dictation_task_ids() -> set[object] | None:
        try:
            tasks = await PrompticTask.find({"meta_data.source": "dictation"}).to_list()
        except CollectionWasNotInitialized:  # a test without the db fixture
            return None
        return {task.id for task in tasks}

    before = await dictation_task_ids()
    yield
    after = await dictation_task_ids()
    if before is None or after is None:
        return
    for task_id in after - before:
        await PrompticTask.find({"_id": task_id}).delete()


async def _stored_task(text: str) -> PrompticTask:
    tasks = await PrompticTask.find({"input_variables.content": text}).to_list()
    assert len(tasks) == 1
    return tasks[0]


@pytest.mark.unit
class TestTokenLimit:
    @pytest.mark.parametrize("prompt", ["cleanup", "cleanup_accuracy"])
    def test_the_answer_limit_fits_the_longest_text(self, prompt: str) -> None:
        config = yaml.safe_load(
            (PROMPTS_DIR / f"{prompt}.yaml").read_text(encoding="utf-8")
        )
        assert config["max_tokens"] >= MAX_CLEANUP_CHARS


@pytest.mark.unit
class TestKeptWords:
    def test_a_short_text_is_not_checked(self) -> None:
        assert services.kept_enough_words("یک دو سه چهار پنج", "یک")

    def test_under_sixty_percent_of_a_long_text_fails(self) -> None:
        words = [f"کلمه{i}" for i in range(20)]
        text = " ".join(words)
        # Twelve words from every part of the text, its end included.
        kept = [words[i] for i in (0, 1, 2, 4, 5, 8, 9, 12, 13, 17, 18, 19)]
        assert services.kept_enough_words(text, " ".join(kept))
        assert not services.kept_enough_words(text, " ".join(kept[1:]))
        # The same count with the end cut off is refused.
        assert not services.kept_enough_words(text, " ".join(words[:12]))

    def test_a_half_space_separates_like_a_space(self) -> None:
        text = " ".join(["می خوام"] * 10)
        assert services.kept_enough_words(text, " ".join(["می‌خوام"] * 10))


@pytest.mark.unit
class TestLongCleanup:
    async def test_a_long_cleanup_comes_back_whole(
        self, db: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = _Model(lambda text: text)
        text = _long_text()
        result, error, cancel, _ = await _cleanup(monkeypatch, model, text)
        assert error is None
        assert result == text
        # Today's apps: one call over the whole text (the parts path is for
        # apps that send "cleanup": true; test_fast_cleanup_review.py).
        assert len(model.bodies) == 1
        assert model.bodies[0]["max_tokens"] >= MAX_CLEANUP_CHARS
        cancel.assert_not_awaited()

    @pytest.mark.parametrize("finish_reason", ["length", "MAX_TOKENS", "max_tokens"])
    async def test_an_answer_cut_by_the_token_limit_gives_the_raw_text_and_is_refunded(
        self, db: None, monkeypatch: pytest.MonkeyPatch, finish_reason: str
    ) -> None:
        # Cut near the end: only the stop reason says the answer is not whole.
        model = _Model(lambda text: text[:-200], finish_reason)
        text = _long_text()
        result, error, cancel, charge = await _cleanup(monkeypatch, model, text)
        # Review 2026-12-01: the person gets their own words, not an error.
        assert error is None
        assert result == text
        task = await _stored_task(text)
        assert task.task_status == TaskStatusEnum.error
        assert task.error == services.CLEANUP_CUT
        assert task.result is None
        assert [c.args[0] for c in cancel.await_args_list] == [charge.uid]

    async def test_an_answer_that_dropped_most_words_gives_the_raw_text_and_is_refunded(
        self, db: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = _Model(lambda text: text[: len(text) // 3])
        text = _long_text()
        result, error, cancel, charge = await _cleanup(monkeypatch, model, text)
        assert error is None
        assert result == text
        task = await _stored_task(text)
        assert task.task_status == TaskStatusEnum.error
        assert task.error == services.CLEANUP_SHORT
        assert [c.args[0] for c in cancel.await_args_list] == [charge.uid]

    @pytest.mark.parametrize("style", ["formal", "english", "bullets", "own"])
    async def test_a_cut_rewrite_fails_and_is_refunded(
        self, db: None, monkeypatch: pytest.MonkeyPatch, style: str
    ) -> None:
        model = _Model(lambda text: "• Hello " + text[:-200], "length")
        text = _long_text()
        result, error, cancel, charge = await _cleanup(
            monkeypatch, model, text, style, "formal" if style == "own" else None
        )
        assert result is None
        assert error is not None
        assert error.status_code == 502
        assert error.error_code == "rewrite_failed"
        assert [c.args[0] for c in cancel.await_args_list] == [charge.uid]

    async def test_a_shorter_rewrite_may_drop_words(
        self, db: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = _Model(lambda text: text[: len(text) // 3])
        result, error, cancel, _ = await _cleanup(
            monkeypatch, model, _long_text(), "shorter"
        )
        assert error is None
        assert result
        cancel.assert_not_awaited()
