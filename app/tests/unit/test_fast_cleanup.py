"""
The dictation cleanup is fast (owner, 2026-12-01).

«مدل دیفالت برای بازنویسی خیلی خیلی سریع باشه»: the person waits for this
answer after the stop tap. Groq gpt-oss-120b is first, Gemini (long
reasoning) is out of the chain, a capped attempt is cut at its own cap, and a
keyboard cleanup not back within its budget (apps/dictation/fast_cleanup.py)
gives the person their raw text at once instead of an error.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
import pytest_asyncio
from beanie.exceptions import CollectionWasNotInitialized
from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.dictation import fast_cleanup, routes, services
from apps.dictation.schemas import CleanupRequest
from apps.language.promptic import services as promptic_services
from apps.language.promptic.engine import PromptEngine
from apps.language.promptic.models import PrompticTask
from server.config import Settings
from utils.integrations import openrouter as or_client

from .test_prompt_model_chains import GATEWAY, _body

PROMPTS_DIR = Path(__file__).parents[2] / "apps" / "language" / "promptic" / "prompts"
GROQ = "direct:groq/openai/gpt-oss-120b"
MARK = "fast-cleanup-test"


@pytest.fixture
def gateway() -> object:
    """Omniroute on a fake gateway, logs muted (as test_prompt_model_chains.routes)."""
    with (
        patch.object(Settings, "openai_api_key", "gateway-key"),
        patch.object(Settings, "openai_base_url", GATEWAY),
        patch.object(Settings, "openrouter_api_key", None),
        patch.object(or_client, "logger"),
        patch.object(or_client, "call_logger"),
    ):
        yield


@pytest_asyncio.fixture(autouse=True)
async def _drop_my_tasks() -> object:
    """Delete the dictation tasks these tests made (other tests count them)."""
    yield
    with contextlib.suppress(CollectionWasNotInitialized):  # no db fixture
        await PrompticTask.find({"input_variables.content": {"$regex": MARK}}).delete()


def _cleanup_cfg() -> dict:
    return PromptEngine().load_model_config(PROMPTS_DIR / "cleanup.yaml")


@pytest.mark.unit
class TestCleanupChain:
    def test_groq_is_first_then_a_fast_direct_model(self) -> None:
        models = _cleanup_cfg()["models"]
        assert models[:2] == [GROQ, "direct:openai/gpt-6-luna"]

    def test_no_long_reasoning_gemini_in_the_chain(self) -> None:
        assert not [m for m in _cleanup_cfg()["models"] if "gemini" in m]


@pytest.mark.unit
async def test_a_slow_first_model_is_cut_at_its_own_cap(gateway: None) -> None:
    tried: list[tuple[str, float]] = []

    async def post(body: dict, **kwargs: object) -> dict:
        tried.append((body["model"], kwargs["http_timeout"]))
        if body["model"] == "codex/gpt-6-luna":
            await asyncio.sleep(5)
        return {"model": body["model"], "choices": [{"message": {"content": "ok"}}]}

    chain = or_client.ModelChain(
        ("codex/gpt-6-luna", "codex-x/gpt-5.6-luna"),
        name="cleanup",
        deadline_s=10,
        attempt_s={"codex/gpt-6-luna": 0.05, "*": 0.2},
    )
    with patch.object(or_client, "_post_chat_json", post):
        data = await or_client.complete_chat_json(_body(), fallback_models=chain)

    assert data["chain_model"] == "codex-x/gpt-5.6-luna"
    assert tried[0][1] == pytest.approx(0.05)
    assert tried[1][1] == pytest.approx(0.2)


async def _cleanup_route(
    monkeypatch: pytest.MonkeyPatch, model: object, text: str, style: str | None = None
) -> tuple[object, Exception | None]:
    monkeypatch.setattr(
        "utils.billing.finance.check_quota", AsyncMock(return_value=1e9)
    )
    charge = SimpleNamespace(uid=str(uuid4()), amount=0.1)
    monkeypatch.setattr(
        "utils.billing.finance.meter_cost", AsyncMock(return_value=charge)
    )
    monkeypatch.setattr("utils.billing.finance.cancel_usage", AsyncMock())
    monkeypatch.setattr(
        promptic_services.openrouter_client, "complete_chat_json", model
    )
    user = SimpleNamespace(uid=str(uuid4()), tenant_id="t1", workspace_id="ws1")
    with patch.object(services, "get_vocabulary_terms", AsyncMock(return_value=[])):
        try:
            return await routes.cleanup(
                CleanupRequest(text=text, style=style), user=user
            ), None
        except Exception as error:
            return None, error


@pytest.mark.unit
class TestWaitCap:
    @pytest.fixture(autouse=True)
    def _quick(self, monkeypatch: pytest.MonkeyPatch) -> None:
        config = dataclasses.replace(
            fast_cleanup.load_config(), budget_s=0.1, hedge_s=0.05
        )
        monkeypatch.setattr(fast_cleanup, "load_config", lambda: config)

    async def test_a_cleanup_past_the_budget_gives_the_raw_text_at_once(
        self, db: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def slow(body: dict, **_: object) -> dict:
            await asyncio.sleep(5)
            return {"choices": [{"message": {"content": "late"}}]}

        text = f"سلام {MARK} {uuid4()} خب من فردا نمی‌تونم بیام"
        started = asyncio.get_running_loop().time()
        resp, error = await _cleanup_route(monkeypatch, slow, text)
        assert asyncio.get_running_loop().time() - started < 1
        assert error is None
        assert resp.text == text
        assert resp.raw_text == text
        assert resp.cleaned is False

    async def test_the_late_task_is_a_failed_task(
        self, db: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def slow(body: dict, **_: object) -> dict:
            await asyncio.sleep(5)
            return {"choices": [{"message": {"content": "late"}}]}

        text = f"سلام {MARK} {uuid4()} دیر"
        await _cleanup_route(monkeypatch, slow, text)
        tasks = await PrompticTask.find({"input_variables.content": text}).to_list()
        assert len(tasks) == 1
        assert tasks[0].task_status == TaskStatusEnum.error
        assert tasks[0].error == services.CLEANUP_TIMEOUT

    async def test_a_fast_cleanup_is_marked_cleaned(
        self, db: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        text = f"سلام {MARK} {uuid4()}"

        async def fast(body: dict, **_: object) -> dict:
            return {
                "model": "direct:openai/gpt-6-luna",
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                "choices": [
                    {"message": {"content": text + "."}, "finish_reason": "stop"}
                ],
            }

        resp, error = await _cleanup_route(monkeypatch, fast, text)
        assert error is None
        assert resp.text == text + "."
        assert resp.cleaned is True
