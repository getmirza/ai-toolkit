"""Unit tests for Mirza Qalam dictation (vocabulary, cleanup, feedback)."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from fastapi_mongo_base.errors import NotFoundError
from fastapi_mongo_base.tasks import TaskStatusEnum
from pydantic import ValidationError

from apps.dictation import routes, services
from apps.dictation.schemas import (
    MAX_TERMS,
    CleanupRequest,
    FeedbackRequest,
    VocabularyUpdate,
    normalize_terms,
)
from apps.language.promptic.engine import PromptEngine
from apps.transcribe import realtime

PROMPTS_DIR = Path(__file__).parents[2] / "apps" / "language" / "promptic" / "prompts"


def _user(**kw: object) -> SimpleNamespace:
    return SimpleNamespace(
        uid=kw.get("uid", "u1"),
        tenant_id=kw.get("tenant_id", "t1"),
        workspace_id=kw.get("workspace_id"),
    )


@pytest.mark.unit
class TestNormalizeTerms:
    def test_strips_dedupes_and_keeps_order(self) -> None:
        assert normalize_terms(["  میرزا ", "", "Soniox", "میرزا", "a  b"]) == [
            "میرزا",
            "Soniox",
            "a b",
        ]

    def test_rejects_too_many_terms(self) -> None:
        with pytest.raises(ValidationError):
            VocabularyUpdate(terms=[f"t{i}" for i in range(MAX_TERMS + 1)])

    def test_rejects_long_term(self) -> None:
        with pytest.raises(ValidationError):
            VocabularyUpdate(terms=["x" * 65])

    def test_cleanup_request_requires_text(self) -> None:
        with pytest.raises(ValidationError):
            CleanupRequest(text="")

    def test_feedback_rating_is_constrained(self) -> None:
        with pytest.raises(ValidationError):
            FeedbackRequest(rating="meh")


@pytest.mark.unit
class TestMergeContextTerms:
    def test_no_terms_returns_context_unchanged(self) -> None:
        ctx = {"general": [{"key": "domain", "value": "x"}]}
        assert services.merge_context_terms(ctx, []) is ctx

    def test_adds_terms_to_empty_context(self) -> None:
        assert services.merge_context_terms(None, ["میرزا"]) == {"terms": ["میرزا"]}

    def test_merges_with_client_terms_without_duplicates(self) -> None:
        merged = services.merge_context_terms(
            {"terms": ["Soniox", "میرزا"], "text": "t"}, ["میرزا", "USSO"]
        )
        assert merged == {"terms": ["Soniox", "میرزا", "USSO"], "text": "t"}

    def test_string_context_becomes_text(self) -> None:
        assert services.merge_context_terms("about", ["a"]) == {
            "text": "about",
            "terms": ["a"],
        }


@pytest.mark.unit
class TestCleanupPrompt:
    def test_renders_content_and_terms(self) -> None:
        engine = PromptEngine(base_dir=PROMPTS_DIR)
        system, user, _ = engine.generate(
            PROMPTS_DIR / "cleanup.yaml",
            {"content": "RAW_SENTINEL", "terms": "- میرزا\n- Soniox"},
        )
        assert "RAW_SENTINEL" in user
        assert "- میرزا" in system
        assert "- Soniox" in system
        assert "نیم‌فاصله" in system

    def test_renders_without_terms(self) -> None:
        engine = PromptEngine(base_dir=PROMPTS_DIR)
        system, _, _ = engine.generate(PROMPTS_DIR / "cleanup.yaml", {"content": "x"})
        assert "Personal vocabulary" not in system


@pytest.mark.unit
class TestVocabularyServices:
    async def test_get_returns_empty_when_missing(self) -> None:
        with patch.object(
            services.DictationVocabulary, "find_one", AsyncMock(return_value=None)
        ):
            assert await services.get_vocabulary_terms(tenant_id="t", user_id="u") == []

    async def test_set_creates_when_missing(self) -> None:
        created = MagicMock(terms=["a"])
        with (
            patch.object(
                services.DictationVocabulary, "find_one", AsyncMock(return_value=None)
            ),
            patch.object(
                services.DictationVocabulary,
                "create_item",
                AsyncMock(return_value=created),
            ) as create_item,
        ):
            result = await services.set_vocabulary_terms(
                tenant_id="t", user_id="u", terms=[" a ", "a"]
            )
        assert result is created
        assert create_item.await_args.args[0] == {
            "tenant_id": "t",
            "user_id": "u",
            "terms": ["a"],
        }

    async def test_set_updates_existing(self) -> None:
        existing = MagicMock(terms=["old"])
        with (
            patch.object(
                services.DictationVocabulary,
                "find_one",
                AsyncMock(return_value=existing),
            ),
            patch.object(
                services.DictationVocabulary,
                "update_item",
                AsyncMock(return_value=existing),
            ) as update_item,
        ):
            await services.set_vocabulary_terms(
                tenant_id="t", user_id="u", terms=["new"]
            )
        update_item.assert_awaited_once_with(existing, {"terms": ["new"]})


@pytest.mark.unit
class TestCleanupService:
    async def test_runs_cleanup_prompt_with_vocabulary(self) -> None:
        task = MagicMock(uid="p1")
        with (
            patch.object(
                services, "get_vocabulary_terms", AsyncMock(return_value=["میرزا"])
            ),
            patch.object(
                services.PrompticTask, "create_item", AsyncMock(return_value=task)
            ) as create_item,
            patch.object(
                services.promptic_services, "process_promptic", AsyncMock()
            ) as process,
        ):
            result = await services.cleanup_dictation(
                text="خب سلام",
                tenant_id="t",
                user_id="u",
                workspace_id="ws",
                transcribe_task_uid="tr1",
            )
        assert result is task
        payload = create_item.await_args.args[0]
        assert payload["prompt_name"] == "cleanup"
        assert payload["input_variables"]["content"] == "خب سلام"
        assert payload["input_variables"]["terms"] == "- میرزا"
        assert payload["workspace_id"] == "ws"
        assert payload["meta_data"] == {
            "source": "dictation",
            "client": "qalam",
            "transcribe_task_uid": "tr1",
            "mode": "speed",
        }
        process.assert_awaited_once_with(task, sync=True)


@pytest.mark.unit
class TestFeedbackService:
    async def test_records_rating(self) -> None:
        task = MagicMock(meta_data={"source": "dictation"})
        task.save = AsyncMock()
        with patch.object(
            services.PrompticTask, "get_item", AsyncMock(return_value=task)
        ) as get_item:
            await services.record_feedback(
                uid="p1", tenant_id="t", user_id="u", rating="bad", note="کند بود"
            )
        get_item.assert_awaited_once_with("p1", tenant_id="t", user_id="u")
        assert task.meta_data["feedback"]["rating"] == "bad"
        assert task.meta_data["feedback"]["note"] == "کند بود"
        task.save.assert_awaited_once()

    async def test_rejects_non_dictation_task(self) -> None:
        task = MagicMock(meta_data={})
        with (
            patch.object(
                services.PrompticTask, "get_item", AsyncMock(return_value=task)
            ),
            pytest.raises(NotFoundError),
        ):
            await services.record_feedback(
                uid="p1", tenant_id="t", user_id="u", rating="good", note=None
            )

    async def test_rejects_missing_task(self) -> None:
        with (
            patch.object(
                services.PrompticTask, "get_item", AsyncMock(return_value=None)
            ),
            pytest.raises(NotFoundError),
        ):
            await services.record_feedback(
                uid="p1", tenant_id="t", user_id="u", rating="good", note=None
            )


@pytest.mark.unit
class TestCleanupRoute:
    async def test_returns_cleaned_text_and_bills_jwt_workspace(self) -> None:
        task = MagicMock(
            uid="p1", task_status=TaskStatusEnum.completed, result="سلام.", error=None
        )
        with patch.object(
            routes.services, "cleanup_dictation", AsyncMock(return_value=task)
        ) as run:
            resp = await routes.cleanup(
                CleanupRequest(text="خب سلام"), user=_user(workspace_id="ws1")
            )
        assert resp.text == "سلام."
        assert resp.raw_text == "خب سلام"
        assert resp.uid == "p1"
        assert run.await_args.kwargs["workspace_id"] == "ws1"

    async def test_insufficient_quota_is_402(self) -> None:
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
            await routes.cleanup(CleanupRequest(text="x"), user=_user())
        assert exc_info.value.status_code == 402

    async def test_provider_failure_is_502(self) -> None:
        task = MagicMock(
            uid="p1", task_status=TaskStatusEnum.error, result=None, error="boom"
        )
        with (
            patch.object(
                routes.services, "cleanup_dictation", AsyncMock(return_value=task)
            ),
            pytest.raises(BaseHTTPException) as exc_info,
        ):
            await routes.cleanup(CleanupRequest(text="x"), user=_user())
        assert exc_info.value.status_code == 502


@pytest.mark.unit
class TestRealtimeVocabulary:
    async def test_injects_terms_into_soniox_context(self) -> None:
        cfg: dict = {"context": {"terms": ["Soniox"]}}
        with patch(
            "apps.dictation.services.get_vocabulary_terms",
            AsyncMock(return_value=["میرزا"]),
        ):
            await realtime._apply_vocabulary(cfg, _user())
        assert cfg["context"]["terms"] == ["Soniox", "میرزا"]

    async def test_lookup_failure_keeps_config(self) -> None:
        cfg: dict = {"model": "m"}
        with patch(
            "apps.dictation.services.get_vocabulary_terms",
            AsyncMock(side_effect=RuntimeError("db down")),
        ):
            await realtime._apply_vocabulary(cfg, _user())
        assert cfg == {"model": "m"}

    async def test_no_terms_leaves_context_absent(self) -> None:
        cfg: dict = {}
        with patch(
            "apps.dictation.services.get_vocabulary_terms",
            AsyncMock(return_value=[]),
        ):
            await realtime._apply_vocabulary(cfg, _user())
        assert "context" not in cfg


class TestHistoryPublicAudioUrl:
    """Regression: history must not leak the internal Docker Media address."""

    @pytest.mark.asyncio
    async def test_history_audio_url_uses_public_base(self, monkeypatch) -> None:
        from apps.transcribe.models import TranscribeTask
        from server.config import Settings

        monkeypatch.setattr(Settings, "media_base_url", "http://media:8000/api/media/v1/")
        monkeypatch.setattr(
            Settings, "media_public_base_url", "https://getmirza.ir/api/media/v1/"
        )
        tr = SimpleNamespace(
            uid="t1",
            result="hello",
            file_url="http://media:8000/api/media/v1/f/abc123",
            audio_duration_seconds=3.0,
            created_at=None,
        )
        query = MagicMock()
        query.sort.return_value.limit.return_value.to_list = AsyncMock(return_value=[tr])
        monkeypatch.setattr(TranscribeTask, "find", MagicMock(return_value=query))

        user = SimpleNamespace(tenant_id="ten", user_id="usr")
        with (
            patch.object(routes, "require_tenant_id", return_value="ten"),
            patch.object(routes, "require_user_id", return_value="usr"),
        ):
            items = await routes.get_dictation_history(
                limit=5, q=None, scope="transcribe", user=user
            )

        assert items[0]["audio_url"] == "https://getmirza.ir/api/media/v1/f/abc123"


def test_cerebras_keeps_reasoning_effort_for_keyboard_cleanup():
    from apps.dictation import fast_cleanup  # noqa: F401  (installs the shim)
    from utils.integrations import openrouter as client

    body = {"messages": [], "reasoning_effort": "none"}
    sent = client.adapt_request("cerebras", "inkling-2-small", body, stream=False)
    assert sent["reasoning_effort"] == "low"
    body["reasoning_effort"] = "low"
    sent = client.adapt_request("cerebras", "gpt-oss-120b", body, stream=False)
    assert sent["reasoning_effort"] == "low"
    sent = client.adapt_request("groq", "x", body, stream=False)
    assert "reasoning_effort" not in sent or sent["reasoning_effort"] != "none"


@pytest.mark.parametrize(
    ("said", "written", "ok"),
    [
        ("ممنون از لطفت اموجی قلب", "ممنون از لطفت ❤️", True),
        ("ممنون از لطفت اموجی قلب", "ممنون از لطفت", False),
        (
            "عنوان گزارش هفتگی فروش این هفته ده درصد بیشتر شد",
            "گزارش هفتگی\n\nفروش این هفته ده درصد بیشتر شد",
            True,
        ),
        ("این عنوان رو بنویس برام لطفا", "این رو بنویس برام لطفا", False),
        (
            "عنوان کارهای امروز یک پرامپت رو تست کنیم دو نتیجه رو بنویسیم سه اموجی خنده برای رضا بفرستیم",
            "کارهای امروز\n\n۱. پرامپت رو تست کنیم\n۲. نتیجه رو بنویسیم\n۳. 😂 برای رضا بفرستیم",
            True,
        ),
    ],
)
def test_emoji_and_title_commands_pass_the_cleanup_guard_only_when_executed(said, written, ok):
    from apps.dictation.services import kept_enough_words, short_cleanup_ok

    assert (short_cleanup_ok(said, written) and kept_enough_words(said, written)) is ok


@pytest.mark.parametrize(
    ("said", "written", "ok"),
    [
        ("من من فکر می‌کنم که که باید قیمت رو رو عوض کنیم", "من فکر می‌کنم که باید قیمت رو عوض کنیم", True),
        ("ما باید باید گزارش رو تا فردا تا فردا تحویل بدیم", "ما باید گزارش رو تا فردا تحویل بدیم", True),
        ("ما باید گزارش رو تا فردا تحویل بدیم و بعد برگردیم", "ما باید گزارش رو و بعد برگردیم", False),
    ],
)
def test_removing_a_stutter_is_not_a_lost_word(said, written, ok):
    from apps.dictation.services import short_cleanup_ok

    assert short_cleanup_ok(said, written) is ok


def test_emoji_command_misheard_as_moji_still_passes_the_guard():
    from apps.dictation.services import short_cleanup_ok

    assert short_cleanup_ok("سلام موجی لبخند امروز هوا خوبه", "سلام 😊 امروز هوا خوبه")
