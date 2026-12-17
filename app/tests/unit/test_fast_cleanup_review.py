"""
Keyboard cleanup within 3 s of the stop tap (owner 2026-12-02), and review 1.

0.1.183 put its time caps on the ``cleanup`` prompt itself, so the bot's
«پاک‌نویس» of whole transcripts was cut at 12 s too; a long dictation always
came back raw; a hung Groq cost every call 5 s; a 413 from the first entry
ended the chain; a cancel could fall between a charge and its ledger row; and
the prompt deleted real content after «یعنی» or «X نه، Y» without a cue.
Then the owner set the target: the cleaned text within 3 s (p90) of the stop
tap, any length. These tests pin the parts, the budget, the hedge, the
cleaning during speech and the review fixes.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
import pytest_asyncio
from beanie.exceptions import CollectionWasNotInitialized

from apps.dictation import fast_cleanup, routes, services
from apps.dictation.schemas import CleanupRequest
from apps.language.promptic import services as promptic_services
from apps.language.promptic.engine import PromptEngine
from apps.language.promptic.models import PrompticTask
from apps.transcribe import realtime
from utils.integrations import direct_providers
from utils.integrations import openrouter as or_client

from .test_fast_cleanup import gateway  # ruff: ignore[unused-import] -- fixture
from .test_prompt_model_chains import _body

PROMPTS_DIR = Path(__file__).parents[2] / "apps" / "language" / "promptic" / "prompts"
GROQ = "direct:groq/openai/gpt-oss-120b"
LUNA = "direct:openai/gpt-6-luna"
# The keyboard block's first two models since 2026-12-14 (cleanup.yaml): Groq's
# free daily cap and OpenAI without credit sent parts back raw.
KB_FIRST = "direct:cerebras/inkling-2-small"
KB_SECOND = "direct:cerebras/gpt-oss-120b"
MARK = "fast-cleanup-review"
SENTENCE = "این یک جمله‌ی آزمایشی درباره‌ی جلسه‌ی فردا و گزارش ماهانه است. "
# The part size until 2026-12-17. The shipped block now takes a whole dictation
# as one unit (part_chars = MAX_CLEANUP_CHARS); the parts stay for a live text
# past that, and their tests run with the old size (the ``quick`` config).
OLD_PART_CHARS = 900
ONE_PART = SENTENCE * (OLD_PART_CHARS // len(SENTENCE) + 1)


@pytest_asyncio.fixture(autouse=True)
async def _clean() -> object:
    or_client.MODEL_COOLDOWNS.reset()
    fast_cleanup.CACHE.clear()
    fast_cleanup._PARTS_TASKS.clear()
    yield
    or_client.MODEL_COOLDOWNS.reset()
    fast_cleanup.CACHE.clear()
    fast_cleanup._PARTS_TASKS.clear()
    with contextlib.suppress(CollectionWasNotInitialized):
        await PrompticTask.find({"input_variables.content": {"$regex": MARK}}).delete()


def _cfg() -> dict:
    return PromptEngine().load_model_config(PROMPTS_DIR / "cleanup.yaml")


def _answer(text: str, model: str = LUNA) -> dict:
    return {
        "model": model,
        "chain_model": model,
        "usage": {"prompt_tokens": 1000, "completion_tokens": 100},
        "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
    }


def _content(body: dict) -> str:
    user = body["messages"][1]["content"]
    return user.split("---\n", 1)[1].rsplit("\n---", 1)[0].strip()


def _echo(delay: float = 0.0) -> object:
    """Return a model that answers each part with the part itself, after a delay."""

    async def model(body: dict, **_: object) -> dict:
        await asyncio.sleep(delay)
        return _answer(_content(body), body["model"])

    return model


@pytest.fixture
def quick(monkeypatch: pytest.MonkeyPatch) -> fast_cleanup.KeyboardConfig:
    """Use the keyboard config with test-sized times."""
    config = dataclasses.replace(
        fast_cleanup.load_config(),
        budget_s=0.5,
        hedge_s=0.15,
        attempt_s={"*": 0.5},
        part_chars=OLD_PART_CHARS,
        budget_per_1000_chars_s=0.0,
    )
    monkeypatch.setattr(fast_cleanup, "load_config", lambda: config)
    return config


@pytest.mark.unit
class TestKeyboardConfig:
    def test_the_prompt_has_a_valid_keyboard_block(self) -> None:
        config = fast_cleanup.load_config()
        assert config.models[:2] == (KB_FIRST, KB_SECOND)
        # The cap, not the usual time: a short dictation is back in about 1 s.
        assert config.budget_s <= 2.0
        assert config.hedge_s < config.budget_s
        # The least room for an answer; a long text gets more (answer_tokens).
        assert config.max_tokens <= 2500
        # The quota estimate prices the first model of the block that has a
        # price: inkling-2-small is a free evaluation model until 2027-01-13.
        assert fast_cleanup.KEYBOARD_PRICE_MODEL == KB_SECOND

    @pytest.mark.parametrize(
        "block",
        [
            {},
            {"models": []},
            {"models": ["a", "a"], "attempt_s": {"*": 1}},
            {"models": ["a"], "attempt_s": {"*": 0}},
        ],
    )
    def test_a_bad_block_is_refused(self, block: dict) -> None:
        with pytest.raises(ValueError, match="keyboard"):
            fast_cleanup.parse_config({"keyboard": block})


@pytest.mark.unit
class TestBotPathIsNotCapped:
    def test_the_cleanup_prompt_chain_has_no_keyboard_caps(self) -> None:
        # The bot's «پاک‌نویس» runs the same prompt on whole transcripts.
        chain = promptic_services.prompt_model_chain(_cfg(), "cleanup")
        assert chain is not None
        assert chain.attempt_cap(GROQ, 120.0) == pytest.approx(120.0)
        assert chain.budget_s > 60

    async def test_a_bot_cleanup_of_a_long_transcript_uses_the_uncapped_chain(
        self, db: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chains: list[object] = []

        async def model(body: dict, **kwargs: object) -> dict:
            chains.append(kwargs.get("fallback_models"))
            return _answer("متن تمیز.")

        monkeypatch.setattr(
            "utils.billing.finance.check_quota", AsyncMock(return_value=1e9)
        )
        monkeypatch.setattr(
            "utils.billing.finance.meter_cost", AsyncMock(return_value=None)
        )
        monkeypatch.setattr(
            promptic_services.openrouter_client, "complete_chat_json", model
        )
        task = await PrompticTask.create_item({
            "prompt_name": "cleanup",
            "input_variables": {
                "content": f"{MARK} " + "سلام " * 2000,
                "language": "Persian",
            },
            "user_id": str(uuid4()),
            "tenant_id": "t1",
            "idempotency_key": str(uuid4()),
        })
        await promptic_services.process_promptic(task, sync=True)
        assert chains[0].attempt_cap(GROQ, 120.0) == pytest.approx(120.0)
        assert chains[0].budget_s > 60


@pytest.mark.unit
class TestTodaysAppsKeep0183:
    """Without ``cleanup: true`` on the live link: the 0.1.183 path, unchanged."""

    async def test_no_flag_gives_the_0183_chain_and_whole_text_cleanup(
        self, db: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple[dict, object]] = []

        async def model(body: dict, **kwargs: object) -> dict:
            calls.append((body, kwargs.get("fallback_models")))
            return _answer(_content(body), body["model"])

        text = f"{MARK} " + SENTENCE * 40  # many parts' worth: still one call
        resp, error = await _route(monkeypatch, model, text, parts=False)
        assert error is None
        assert resp.cleaned is True
        assert len(calls) == 1
        body, chain = calls[0]
        assert _content(body) == text.strip()
        assert body["max_tokens"] == _cfg()["max_tokens"]
        assert "reasoning_effort" not in body
        assert chain.models == tuple(_cfg()["models"])
        assert chain.budget_s == _cfg()["deadline_s"]
        assert chain.attempt_cap(GROQ, 60.0) == 5
        assert chain.attempt_cap(LUNA, 60.0) == 8

    async def test_the_flag_takes_the_parts_path(
        self, db: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[dict] = []

        async def model(body: dict, **kwargs: object) -> dict:
            calls.append(body)
            return _answer(_content(body), body["model"])

        text = f"{MARK} " + ONE_PART * 6
        resp, error = await _route(monkeypatch, model, text, parts=True)
        assert error is None
        assert resp.cleaned is True
        # One unit (owner 2026-12-17): the model sees the whole dictation in
        # one call, with room for an answer of its length.
        assert [_content(c) for c in calls] == [text.strip()]
        assert calls[0]["model"] == KB_FIRST
        assert calls[0]["max_tokens"] >= len(text)

    def test_the_flag_is_remembered_for_the_session_task(self) -> None:
        task_uid = str(uuid4())
        cleaner = fast_cleanup.Precleaner("u1", [])
        assert not fast_cleanup.wants_parts(task_uid)
        cleaner.finished(task_uid)
        assert fast_cleanup.wants_parts(task_uid)
        assert not fast_cleanup.wants_parts(None)

    async def test_another_app_of_the_same_person_keeps_0183(
        self, db: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Review 2: the phone's flagged session must not switch the person's
        # other (old) app to the parts path.
        calls: list[dict] = []

        async def model(body: dict, **kwargs: object) -> dict:
            calls.append(body)
            return _answer(_content(body), body["model"])

        fast_cleanup.mark_parts_task("phone-session-task")
        text = f"{MARK} " + SENTENCE * 40
        resp, error = await _route(monkeypatch, model, text, parts=False)
        assert error is None
        assert resp.cleaned is True
        assert len(calls) == 1

    def test_the_flag_expires(self, monkeypatch: pytest.MonkeyPatch) -> None:
        task_uid = str(uuid4())
        fast_cleanup.mark_parts_task(task_uid)
        now = time.monotonic() + fast_cleanup.PARTS_TTL_S + 1
        monkeypatch.setattr(fast_cleanup.time, "monotonic", lambda: now)
        assert not fast_cleanup.wants_parts(task_uid)


@pytest.mark.unit
class TestReview2:
    async def test_a_hung_quota_check_does_not_hold_the_keyboard(
        self,
        db: None,
        monkeypatch: pytest.MonkeyPatch,
        quick: fast_cleanup.KeyboardConfig,
    ) -> None:
        async def hung(*args: object, **kwargs: object) -> float:
            await asyncio.sleep(10)
            return 1e9

        monkeypatch.setattr(services, "QUOTA_WAIT_S", 0.1)
        started = time.monotonic()
        text = f"سلام {MARK} {uuid4()}"
        resp, error = await _route(monkeypatch, _echo(), text, quota=hung)
        assert error is None
        assert resp.cleaned is True
        assert time.monotonic() - started < 1.5

    async def test_a_non_request_error_still_tries_the_next_model(
        self, quick: fast_cleanup.KeyboardConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def model(body: dict, **kwargs: object) -> dict:
            if body["model"] == KB_FIRST:
                error = ValueError("no key for direct:cerebras")
                raise error
            return _answer("سلام.", body["model"])

        monkeypatch.setattr(or_client, "complete_chat_json", model)
        result = await fast_cleanup.clean_part("سلام", [], quick)
        assert result.text == "سلام."

    async def test_a_broken_keyboard_config_gives_the_raw_text(
        self, db: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def broken() -> fast_cleanup.KeyboardConfig:
            error = ValueError("keyboard block missing")
            raise error

        monkeypatch.setattr(fast_cleanup, "load_config", broken)
        text = f"سلام {MARK} {uuid4()}"
        resp, error = await _route(monkeypatch, _echo(), text)
        assert error is None
        assert resp.text == text
        assert resp.cleaned is False


@pytest.mark.unit
class TestParts:
    def test_the_parts_join_back_to_the_text(self) -> None:
        text = "  " + SENTENCE * 40 + "و این آخرش است"
        parts = fast_cleanup.split_parts(text, 250)
        assert "".join(parts) == text
        assert len(parts) > 5

    def test_parts_close_at_a_sentence_end(self) -> None:
        parts = fast_cleanup.split_parts(SENTENCE * 20, 250)
        assert all(part.rstrip().endswith(".") for part in parts)
        assert all(len(part) < 250 + len(SENTENCE) + 1 for part in parts)

    def test_a_text_without_sentence_ends_is_still_cut(self) -> None:
        text = "کلمه " * 400
        parts = fast_cleanup.split_parts(text, 250)
        assert len(parts) > 3
        assert max(len(part) for part in parts) <= 2 * 250 + 10

    def test_the_parts_of_the_start_stay_the_same_while_speech_goes_on(self) -> None:
        full = SENTENCE * 30
        later = fast_cleanup.split_parts(full, 250)
        for end in range(100, len(full), 37):
            early = fast_cleanup.split_parts(full[:end], 250)
            assert early[:-1] == later[: len(early) - 1]

    def test_a_short_text_is_one_part(self) -> None:
        assert fast_cleanup.split_parts("سلام خب من فردا میام", 250) == [
            "سلام خب من فردا میام"
        ]


@pytest.mark.unit
class TestBudget:
    async def test_an_8000_char_text_is_cleaned_within_the_budget(
        self, quick: fast_cleanup.KeyboardConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(or_client, "complete_chat_json", _echo(0.2))
        text = (SENTENCE * 200)[:8000]
        started = time.monotonic()
        outcome = await fast_cleanup.clean_text("u1", text, [])
        assert time.monotonic() - started < quick.budget_s + 0.3
        assert outcome.total > 5
        assert outcome.cleaned == outcome.total

    async def test_parts_not_back_in_time_stay_raw(
        self, quick: fast_cleanup.KeyboardConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def model(body: dict, **_: object) -> dict:
            content = _content(body)
            if "دیر" in content:
                await asyncio.sleep(5)
            return _answer(content.replace("خب ", ""), body["model"])

        monkeypatch.setattr(or_client, "complete_chat_json", model)
        late = "این بخش دیر می‌رسد و دیر هم می‌ماند تا آخر کار. " * 20
        text = "خب " + ONE_PART + late + ONE_PART
        started = time.monotonic()
        outcome = await fast_cleanup.clean_text("u1", text, [])
        assert time.monotonic() - started < quick.budget_s + 0.3
        assert 0 < outcome.cleaned < outcome.total
        assert late.strip() in outcome.text
        assert not outcome.text.startswith("خب")

    async def test_the_second_model_answers_when_the_first_is_slow(
        self, quick: fast_cleanup.KeyboardConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        asked: list[str] = []

        async def model(body: dict, **kwargs: object) -> dict:
            asked.append(body["model"])
            await asyncio.sleep(5 if body["model"] == KB_FIRST else 0.05)
            return _answer("سلام.", body["model"])

        monkeypatch.setattr(or_client, "complete_chat_json", model)
        result = await fast_cleanup.clean_part("سلام", [], quick)
        assert result.text == "سلام."
        assert result.meta["chain_model"] == KB_SECOND
        assert asked == [KB_FIRST, KB_SECOND]
        assert result.seconds < quick.hedge_s + 0.2

    async def test_the_second_model_starts_at_once_when_the_first_fails(
        self, quick: fast_cleanup.KeyboardConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def model(body: dict, **kwargs: object) -> dict:
            if body["model"] == KB_FIRST:
                raise or_client._upstream_request_error(429, "rate limited")
            return _answer("سلام.", body["model"])

        monkeypatch.setattr(or_client, "complete_chat_json", model)
        result = await fast_cleanup.clean_part("سلام", [], quick)
        assert result.text == "سلام."
        assert result.meta["chain_model"] == KB_SECOND
        assert result.seconds < quick.hedge_s

    async def test_a_fast_first_model_is_used_alone(
        self, quick: fast_cleanup.KeyboardConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        asked: list[str] = []

        async def model(body: dict, **kwargs: object) -> dict:
            asked.append(body["model"])
            return _answer("سلام.", body["model"])

        monkeypatch.setattr(or_client, "complete_chat_json", model)
        await fast_cleanup.clean_part("سلام", [], quick)
        assert asked == [KB_FIRST]

    async def test_reasoning_is_low_in_the_request(
        self, quick: fast_cleanup.KeyboardConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bodies: list[dict] = []

        async def model(body: dict, **kwargs: object) -> dict:
            bodies.append(body)
            return _answer("سلام.", body["model"])

        monkeypatch.setattr(or_client, "complete_chat_json", model)
        await fast_cleanup.clean_part("سلام", [], quick)
        # "low" since 2026-12-14: Cerebras inkling-2-small thinks until
        # max_tokens without it (empty answers), and has no "none".
        assert bodies[0]["reasoning_effort"] == "low"
        cerebras = or_client.adapt_request(
            "cerebras", "inkling-2-small", bodies[0], stream=False
        )
        assert cerebras["reasoning_effort"] == "low"
        groq = direct_providers.adapt_request(
            "groq", "openai/gpt-oss-120b", bodies[0], stream=False
        )
        assert groq["reasoning_effort"] == "low"
        openai = direct_providers.adapt_request(
            "openai", "gpt-6-luna", bodies[0], stream=False
        )
        assert openai["reasoning_effort"] == "low"
        gemini = direct_providers.adapt_request(
            "gemini", "gemini-3.5-flash", bodies[0], stream=False
        )
        assert "reasoning_effort" not in gemini


@pytest.mark.unit
class TestCleaningDuringSpeech:
    async def test_finished_parts_are_cleaned_before_the_stop(
        self, quick: fast_cleanup.KeyboardConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[str] = []

        async def model(body: dict, **_: object) -> dict:
            calls.append(_content(body))
            await asyncio.sleep(0.05)
            return _answer(_content(body), body["model"])

        monkeypatch.setattr(or_client, "complete_chat_json", model)
        cleaner = fast_cleanup.Precleaner("u1", [])
        text = ""
        for i in range(75):
            text += f"جمله‌ی شماره {i} درباره‌ی جلسه‌ی فردا و گزارش ماهانه است. "
            cleaner.feed(text)
        await asyncio.sleep(0.2)
        before = len(calls)
        assert before >= 3
        outcome = await fast_cleanup.clean_text("u1", text + "و تمام", [])
        assert outcome.precleaned == before
        # At the stop only what was still open: the last part, and the new words.
        assert len(calls) - before <= 2

    async def test_a_part_that_failed_during_speech_is_cleaned_again_at_the_stop(
        self, quick: fast_cleanup.KeyboardConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        failing = True

        async def model(body: dict, **_: object) -> dict:
            if failing:
                raise or_client._upstream_request_error(503, "down")
            return _answer(_content(body), body["model"])

        monkeypatch.setattr(or_client, "complete_chat_json", model)
        text = SENTENCE * 8
        fast_cleanup.Precleaner("u1", []).feed(text)
        await asyncio.sleep(0.1)
        failing = False
        outcome = await fast_cleanup.clean_text("u1", text, [])
        assert outcome.cleaned == outcome.total
        assert outcome.precleaned == 0

    async def test_another_person_does_not_get_my_parts(
        self, quick: fast_cleanup.KeyboardConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(or_client, "complete_chat_json", _echo())
        fast_cleanup.Precleaner("u1", []).feed(SENTENCE * 20)
        await asyncio.sleep(0.1)
        outcome = await fast_cleanup.clean_text("u2", SENTENCE * 20, [])
        assert outcome.precleaned == 0

    @pytest.mark.parametrize("stopped", [False, True])
    def test_the_live_session_feeds_its_final_text(self, stopped: bool) -> None:
        fed: list[tuple[str, bool]] = []
        session = SimpleNamespace(
            precleaner=SimpleNamespace(
                feed=lambda text, stopped: fed.append((text, stopped))
            ),
            final_text_parts=["سلام. ", "خوبی؟"],
            session_id="s1",
            end_requested=stopped,
        )
        realtime._preclean(session)
        assert fed == [("سلام. خوبی؟", stopped)]

    async def test_after_the_stop_the_last_part_starts_before_the_request(
        self, quick: fast_cleanup.KeyboardConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[str] = []

        async def model(body: dict, **_: object) -> dict:
            calls.append(_content(body))
            return _answer(_content(body), body["model"])

        monkeypatch.setattr(or_client, "complete_chat_json", model)
        cleaner = fast_cleanup.Precleaner("u1", [])
        cleaner.feed("سلام خب من فردا میام")
        await asyncio.sleep(0.05)
        assert calls == []  # still open while the person speaks
        cleaner.feed("سلام خب من فردا میام", stopped=True)
        await asyncio.sleep(0.05)
        outcome = await fast_cleanup.clean_text("u1", "سلام خب من فردا میام", [])
        assert outcome.precleaned == 1
        assert len(calls) == 1

    def test_a_failing_preclean_does_not_stop_the_session(self) -> None:
        def boom(text: str, stopped: bool) -> int:
            raise RuntimeError("x")

        session = SimpleNamespace(
            precleaner=SimpleNamespace(feed=boom),
            final_text_parts=["a"],
            session_id="s",
            end_requested=False,
        )
        realtime._preclean(session)
        assert session.precleaner is None


@pytest.mark.unit
class TestChainDepth:
    @pytest.mark.usefixtures("gateway")
    async def test_a_timed_out_capped_model_cools_down(self) -> None:
        async def post(body: dict, **kwargs: object) -> dict:
            if body["model"] == "codex/gpt-6-luna":
                await asyncio.sleep(5)
            return {"model": body["model"], "choices": [{"message": {"content": "ok"}}]}

        chain = or_client.ModelChain(
            ("codex/gpt-6-luna", "codex-x/gpt-5.6-luna"),
            name="cleanup",
            deadline_s=10,
            attempt_s={"codex/gpt-6-luna": 0.05, "*": 1},
        )
        with patch.object(or_client, "_post_chat_json", post):
            await or_client.complete_chat_json(_body(), fallback_models=chain)
        assert or_client.MODEL_COOLDOWNS.is_cooling("codex/gpt-6-luna")

    @pytest.mark.usefixtures("gateway")
    async def test_an_uncapped_slow_model_does_not_cool_down(self) -> None:
        async def post(body: dict, **kwargs: object) -> dict:
            if body["model"] == "codex/gpt-6-luna":
                await asyncio.sleep(5)
            return {"model": body["model"], "choices": [{"message": {"content": "ok"}}]}

        chain = or_client.ModelChain(
            ("codex/gpt-6-luna", "codex-x/gpt-5.6-luna"), name="x", deadline_s=0.2
        )
        with (
            patch.object(or_client, "_post_chat_json", post),
            contextlib.suppress(or_client.OpenRouterRequestError),
        ):
            await or_client.complete_chat_json(_body(), fallback_models=chain)
        assert not or_client.MODEL_COOLDOWNS.is_cooling("codex/gpt-6-luna")

    @pytest.mark.usefixtures("gateway")
    async def test_a_413_from_the_first_entry_falls_through(self) -> None:
        async def post(body: dict, **kwargs: object) -> dict:
            if body["model"] == "codex/gpt-6-luna":
                raise or_client._upstream_request_error(413, "Request too large")
            return {"model": body["model"], "choices": [{"message": {"content": "ok"}}]}

        chain = or_client.ModelChain(
            ("codex/gpt-6-luna", "codex-x/gpt-5.6-luna"), name="cleanup"
        )
        with patch.object(or_client, "_post_chat_json", post):
            data = await or_client.complete_chat_json(_body(), fallback_models=chain)
        assert data["chain_model"] == "codex-x/gpt-5.6-luna"


@pytest.mark.unit
class TestCharge:
    async def test_a_cancel_during_the_charge_still_writes_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        written: list[str] = []

        async def meter(*args: object, **kwargs: object) -> object:
            await asyncio.sleep(0.2)  # the charge and its ledger row take time
            written.append("charged+ledger")
            return SimpleNamespace(uid="u", amount=0.1)

        monkeypatch.setattr("utils.billing.finance.meter_cost", meter)
        task = SimpleNamespace(
            user_id="u1",
            workspace_id=None,
            prompt_name="cleanup",
            uid="t1",
            update_and_emit=AsyncMock(),
        )
        job = asyncio.create_task(services._charge(task, 0.1, {}))
        await asyncio.sleep(0.05)
        job.cancel()
        await asyncio.sleep(0.3)
        assert written == ["charged+ledger"]

    async def test_the_promptic_charge_is_shielded_too(
        self, db: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        written: list[str] = []

        async def meter(*args: object, **kwargs: object) -> object:
            await asyncio.sleep(0.2)
            written.append("charged+ledger")
            return SimpleNamespace(uid=str(uuid4()), amount=0.1)

        monkeypatch.setattr(
            "utils.billing.finance.check_quota", AsyncMock(return_value=1e9)
        )
        monkeypatch.setattr("utils.billing.finance.meter_cost", meter)
        monkeypatch.setattr(
            promptic_services.openrouter_client,
            "complete_chat_json",
            AsyncMock(return_value=_answer("سلام.")),
        )
        task = await PrompticTask.create_item({
            "prompt_name": "cleanup",
            "input_variables": {"content": f"{MARK} سلام", "language": "Persian"},
            "user_id": str(uuid4()),
            "tenant_id": "t1",
            "idempotency_key": str(uuid4()),
        })
        job = asyncio.create_task(promptic_services.process_promptic(task, sync=True))
        await asyncio.sleep(0.1)
        job.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await job
        await asyncio.sleep(0.3)
        assert written == ["charged+ledger"]

    async def test_the_answer_does_not_wait_for_the_charge(
        self,
        db: None,
        monkeypatch: pytest.MonkeyPatch,
        quick: fast_cleanup.KeyboardConfig,
    ) -> None:
        async def meter(*args: object, **kwargs: object) -> object:
            await asyncio.sleep(2)
            return SimpleNamespace(uid=str(uuid4()), amount=0.1)

        started = time.monotonic()
        resp, error = await _route(
            monkeypatch, _echo(), f"سلام {MARK} {uuid4()}", meter=meter
        )
        assert error is None
        assert resp.cleaned is True
        assert time.monotonic() - started < 1


@pytest.mark.unit
class TestShortTextGuard:
    @pytest.mark.parametrize(
        ("text", "result"),
        [
            ("ساعت سه نه ببخشید چهار بیا", "ساعت چهار بیا."),
            ("فردا نه منظورم پس‌فردا میام دفتر", "پس‌فردا میام دفتر."),
            (
                "دو کیلو سیب بگیر نه سه کیلو با یه بسته چای",
                "سه کیلو سیب بگیر، با یه بسته چای.",
            ),
            ("تولدش بیست و پنجم آذره نه بیست و ششم آذره", "تولدش بیست و ششم آذره."),
            ("قیمتش پنجاه هزار نه نه شصت هزار تومنه", "قیمتش شصت هزار تومنه."),
            ("دو تا دو تا قهوه بیار", "دو تا قهوه بیار."),
            ("من دارم من فکر کنم امروز نمی‌رسم", "من فکر کنم امروز نمی‌رسم."),
            ("اِم ببین من فردا نمی‌تونم بیام", "من فردا نمی‌تونم بیام."),
            ("send it on Monday sorry Tuesday", "Send it on Tuesday."),
            ("سلام خب من می خوام بیام", "سلام، من می‌خوام بیام."),
            ("به علی بگو یعنی نه به رضا بگو", "به رضا بگو."),
            ("ای پی آی رو دیپلوی کن", "API رو deploy کن."),  # review 2
            ("جی پی تی رو باز کن", "GPT رو باز کن."),
            ("بیست و پنج تا بلیت بگیر", "۲۵ تا بلیت بگیر."),
            (
                "سه تا سیب بخر نه پنج تا",
                "۵ تا سیب بخر.",
            ),
            ("اوم ای پی آی رو بفرست", "API رو بفرست."),  # a filler beside it
            ("خب بیست و پنج تا بلیت بگیر", "۲۵ تا بلیت بگیر."),
            (
                "صد و بیست تا بلیت بگیر",
                "۱۲۰ تا بلیت بگیر.",
            ),  # re-review: «تا» marks the slot
        ],
    )
    def test_a_correction_or_a_filler_may_go(self, text: str, result: str) -> None:
        assert services.short_cleanup_ok(text, result)

    @pytest.mark.parametrize(
        ("text", "result"),
        [
            ("شنبه نه یکشنبه بیا", "یکشنبه بیا."),  # a contrast, not a correction
            ("فردا میام یعنی بعدازظهر", "فردا میام."),  # «یعنی» explains
            ("فردا میام یعنی بعدازظهر", "بعدازظهر میام."),
            ("آها", ""),
            ("آها مومنت رو گرفتم", "مومنت رو گرفتم."),
            ("اون یکی نه این رو بفرست", "این رو بفرست."),
            ("نه نمی‌آم امشب خسته‌ام", "امشب خسته‌ام."),
            ("من شنبه نه من یکشنبه میام", "من یکشنبه میام."),  # review 2
            # Re-review: a Latin word or digit does not excuse a real drop.
            ("دو کیلو سیب و سه کیلو پرتقال بخر", "۲ کیلو پرتقال بخر."),
            ("ساعت سه یا چهار بیا", "ساعت ۴ بیا."),
            ("بیست و پنج یا سی تا بلیت بگیر", "۳۰ تا بلیت بگیر."),
            ("به علی و رضا ایمیل بزن", "به Ali ایمیل بزن."),
            ("فایل پی دی اف و ورد رو بفرست", "فایل PDF رو بفرست."),
            ("بیست و پنج و سی تا بلیت بگیر", "۲۵ تا بلیت بگیر."),
            ("ساعت سه چهار بیا", "ساعت ۷ بیا."),  # two choices, not one number
            ("ای پی آی اس دی کی رو بفرست", "API رو بفرست."),  # SDK lost
            ("پی دی اف او رو بفرست", "PDF رو بفرست."),  # «او» lost
        ],
    )
    def test_real_words_without_a_cue_must_stay(self, text: str, result: str) -> None:
        assert not services.short_cleanup_ok(text, result)

    def test_a_long_text_is_left_to_the_word_count_check(self) -> None:
        text = " ".join(["کلمه"] * 30)
        assert services.short_cleanup_ok(text, " ".join(["کلمه"] * 25))


@pytest.mark.unit
class TestRejectedPartStaysRaw:
    async def test_a_summary_gives_the_raw_text(
        self,
        db: None,
        monkeypatch: pytest.MonkeyPatch,
        quick: fast_cleanup.KeyboardConfig,
    ) -> None:
        async def summary(body: dict, **_: object) -> dict:
            return _answer("خلاصه.", body["model"])

        text = f"{MARK} " + " ".join(f"واژه{i}" for i in range(40))
        resp, error = await _route(monkeypatch, summary, text)
        assert error is None
        assert resp.text == text
        assert resp.cleaned is False

    async def test_a_dropped_real_word_gives_the_raw_text(
        self,
        db: None,
        monkeypatch: pytest.MonkeyPatch,
        quick: fast_cleanup.KeyboardConfig,
    ) -> None:
        async def drops(body: dict, **_: object) -> dict:
            return _answer(f"{MARK} یکشنبه بیا.", body["model"])

        text = f"{MARK} شنبه نه یکشنبه بیا"
        resp, error = await _route(monkeypatch, drops, text)
        assert error is None
        assert resp.text == text
        assert resp.cleaned is False
        tasks = await PrompticTask.find({"input_variables.content": text}).to_list()
        reasons = tasks[-1].provider_meta["part_reasons"]
        assert services.CLEANUP_DROPPED in reasons[0]


@pytest.mark.unit
class TestPrompt:
    def _system(self) -> str:
        return (PROMPTS_DIR / "cleanup.yaml").read_text(encoding="utf-8")

    def test_no_contrast_example(self) -> None:
        assert "قرمزه نه" not in self._system()

    def test_yani_alone_is_not_a_correction_word(self) -> None:
        line = next(
            ln
            for ln in self._system().splitlines()
            if ln.strip().startswith("Correction words")
        )
        assert "«یعنی»" not in line
        assert "یعنی نه" in line

    def test_the_reviewer_cases_are_named_as_kept(self) -> None:
        system = self._system()
        assert "شنبه نه، یکشنبه بیا" in system
        assert "یعنی بعدازظهر" in system


async def _route(
    monkeypatch: pytest.MonkeyPatch,
    model: object,
    text: str,
    *,
    meter: object | None = None,
    parts: bool = True,
    quota: object | None = None,
) -> tuple[object, Exception | None]:
    monkeypatch.setattr(
        "utils.billing.finance.check_quota", quota or AsyncMock(return_value=1e9)
    )
    charge = SimpleNamespace(uid=str(uuid4()), amount=0.1)
    monkeypatch.setattr(
        "utils.billing.finance.meter_cost", meter or AsyncMock(return_value=charge)
    )
    monkeypatch.setattr("utils.billing.finance.cancel_usage", AsyncMock())
    monkeypatch.setattr(
        promptic_services.openrouter_client, "complete_chat_json", model
    )
    user = SimpleNamespace(uid=str(uuid4()), tenant_id="t1", workspace_id="ws1")
    session_task = str(uuid4())
    if parts:  # the app's live session sent "cleanup": true
        fast_cleanup.mark_parts_task(session_task)
    request = CleanupRequest(text=text, transcribe_task_uid=session_task)
    with patch.object(services, "get_vocabulary_terms", AsyncMock(return_value=[])):
        try:
            return await routes.cleanup(request, user=user), None
        except Exception as error:
            return None, error
