"""
Keyboard «میرزا» row: tone, English and bullets through ``POST /cleanup``.

The app sends ``style``; the route, auth, billing and length limit are the
ones of plain cleanup. Spec rows ص۵, ص۶, م۶, م۱۰ (keyboard/FULL_KEYBOARD_SPEC.md).
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from fastapi_mongo_base.tasks import TaskStatusEnum
from pydantic import ValidationError

from apps.dictation import routes, services
from apps.dictation.schemas import MAX_CLEANUP_CHARS, REWRITE_STYLES, CleanupRequest
from apps.language.promptic.engine import PromptEngine

PROMPTS_DIR = Path(__file__).parents[2] / "apps" / "language" / "promptic" / "prompts"
STYLES = ["formal", "friendly", "shorter", "register", "english", "bullets"]


def _user() -> SimpleNamespace:
    return SimpleNamespace(uid="u1", tenant_id="t1", workspace_id="ws1")


async def _run_service(style: str | None, text: str = "سلام خوبی") -> dict:
    task = MagicMock(uid="p1")
    with (
        patch.object(services, "get_vocabulary_terms", AsyncMock(return_value=[])),
        patch.object(
            services.PrompticTask, "create_item", AsyncMock(return_value=task)
        ) as create_item,
        patch.object(services.promptic_services, "process_promptic", AsyncMock()),
    ):
        await services.cleanup_dictation(
            text=text, tenant_id="t", user_id="u", workspace_id="ws", style=style
        )
    return create_item.await_args.args[0]


@pytest.mark.unit
class TestRewriteRequest:
    def test_known_styles_are_accepted(self) -> None:
        assert list(REWRITE_STYLES) == STYLES
        for style in STYLES:
            assert CleanupRequest(text="x", style=style).style == style

    def test_unknown_style_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            CleanupRequest(text="x", style="poem")

    def test_style_is_optional_and_plain_cleanup_is_unchanged(self) -> None:
        assert CleanupRequest(text="x").style is None

    def test_same_length_limit_as_cleanup(self) -> None:
        with pytest.raises(ValidationError):
            CleanupRequest(text="x" * (MAX_CLEANUP_CHARS + 1), style="english")


@pytest.mark.unit
class TestRewriteService:
    async def test_style_uses_rewrite_prompt_and_bills_the_workspace(self) -> None:
        payload = await _run_service("formal")
        assert payload["prompt_name"] == "keyboard_rewrite"
        assert payload["input_variables"]["style"] == "formal"
        assert payload["input_variables"]["content"] == "سلام خوبی"
        assert payload["workspace_id"] == "ws"
        assert payload["meta_data"]["source"] == "dictation"
        assert payload["meta_data"]["style"] == "formal"

    async def test_no_style_keeps_the_cleanup_prompt(self) -> None:
        payload = await _run_service(None)
        assert payload["prompt_name"] == "cleanup"
        assert "style" not in payload["meta_data"]

    async def test_rewrite_keeps_literal_text_that_ends_in_an_asr_marker(self) -> None:
        text = "Use the label end"
        rewrite = await _run_service("bullets", text)
        cleanup = await _run_service(None, text)
        assert rewrite["input_variables"]["content"] == text
        assert cleanup["input_variables"]["content"] == "Use the label"

    async def test_each_style_has_its_own_idempotency_key(self) -> None:
        keys = {(await _run_service(s))["idempotency_key"] for s in [None, *STYLES]}
        assert len(keys) == len(STYLES) + 1


@pytest.mark.unit
class TestRewritePrompt:
    def _system(self, style: str) -> tuple[str, str]:
        engine = PromptEngine(base_dir=PROMPTS_DIR)
        system, user, _ = engine.generate(
            PROMPTS_DIR / "keyboard_rewrite.yaml",
            {"content": "RAW_SENTINEL", "style": style, "terms": ""},
        )
        return system, user

    def test_every_style_renders_its_own_instruction(self) -> None:
        rendered = {style: self._system(style) for style in STYLES}
        for _system, user in rendered.values():
            assert "RAW_SENTINEL" in user
        assert len({system for system, _ in rendered.values()}) == len(STYLES)

    def test_english_asks_for_natural_english(self) -> None:
        system, _ = self._system("english")
        assert "natural English" in system

    def test_bullets_asks_for_a_bulleted_list(self) -> None:
        system, _ = self._system("bullets")
        assert "•" in system


@pytest.mark.unit
class TestRewriteRoute:
    async def test_returns_new_text_and_the_original(self) -> None:
        task = MagicMock(
            uid="p1", task_status=TaskStatusEnum.completed, result="Hi.", error=None
        )
        with patch.object(
            routes.services, "cleanup_dictation", AsyncMock(return_value=task)
        ) as run:
            resp = await routes.cleanup(
                CleanupRequest(text="سلام", style="english"), user=_user()
            )
        assert resp.text == "Hi."
        assert resp.raw_text == "سلام"
        assert resp.style == "english"
        assert run.await_args.kwargs["style"] == "english"
        assert run.await_args.kwargs["workspace_id"] == "ws1"

    async def test_out_of_credit_is_402_like_cleanup(self) -> None:
        task = MagicMock(
            uid="p1",
            task_status=TaskStatusEnum.error,
            result=None,
            error="insufficient_quota",
        )
        with (
            patch.object(
                routes.services, "cleanup_dictation", AsyncMock(return_value=task)
            ),
            pytest.raises(BaseHTTPException) as exc_info,
        ):
            await routes.cleanup(
                CleanupRequest(text="x", style="bullets"), user=_user()
            )
        assert exc_info.value.status_code == 402
