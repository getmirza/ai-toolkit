"""Unit tests for free fallback engine adapters and service interception."""

import json
from decimal import Decimal
from io import BytesIO
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi_mongo_base.tasks import TaskStatusEnum
from pytest_httpx import HTTPXMock

from apps.language.chat import free_engine as chat_engine
from apps.ocr import free_engine as ocr_engine
from apps.texttospeech import free_engine as tts_engine
from apps.transcribe import free_engine as stt_engine
from apps.transcribe.auto_structure import should_auto_structure
from apps.transcribe.subtitles import SubtitleCue
from server.config import Settings
from utils.free_fallback import RouteResult


def _queued_task(**attrs: object) -> MagicMock:
    task = MagicMock()
    task.uid = "task-1"
    task.user_id = "user-1"
    task.is_free_fallback = True
    task.fallback_state = "queued"
    task.save_report = AsyncMock()
    for key, value in attrs.items():
        setattr(task, key, value)
    return task


@pytest.mark.unit
class TestTtsEngine:
    async def test_synthesize_posts_openai_speech(self, httpx_mock: HTTPXMock) -> None:
        httpx_mock.add_response(url="http://tts/v1/audio/speech", content=b"OPUS")
        engine = tts_engine.GooyaPiperEngine("http://tts/v1/", model="m", voice="v")

        audio = await engine.synthesize("سلام", response_format="opus", speed=1.2)

        assert audio == b"OPUS"
        body = json.loads(httpx_mock.get_request().content)
        assert body == {
            "model": "m",
            "input": "سلام",
            "voice": "v",
            "response_format": "opus",
            "speed": 1.2,
        }

    async def test_run_free_task_completes_without_metering(self) -> None:
        task = _queued_task(text="hi", response_format="mp3", speed=1.0)
        engine = MagicMock(model="gooya-piper")
        engine.synthesize = AsyncMock(return_value=b"MP3")
        with (
            patch.object(
                tts_engine.TextToSpeechTask, "get_by_uid", AsyncMock(return_value=task)
            ),
            patch.object(tts_engine, "get_engine", return_value=engine),
        ):
            await tts_engine.run_free_task("task-1")

        assert task.result_data == b"MP3"
        assert task.task_status == TaskStatusEnum.completed
        assert task.fallback_state == "completed"
        assert task.usage_amount == pytest.approx(0)
        assert task.provider_meta["free"] is True

    async def test_run_free_task_records_failure(self) -> None:
        task = _queued_task(text="hi", response_format="mp3", speed=1.0)
        engine = MagicMock(model="m")
        engine.synthesize = AsyncMock(side_effect=httpx.ConnectError("down"))
        with (
            patch.object(
                tts_engine.TextToSpeechTask, "get_by_uid", AsyncMock(return_value=task)
            ),
            patch.object(tts_engine, "get_engine", return_value=engine),
        ):
            await tts_engine.run_free_task("task-1")

        assert task.task_status == TaskStatusEnum.error
        assert task.fallback_state == "failed"
        task.save_report.assert_awaited_with("free_fallback_failed: ConnectError")

    async def test_run_free_task_skips_missing_task(self) -> None:
        with (
            patch.object(
                tts_engine.TextToSpeechTask, "get_by_uid", AsyncMock(return_value=None)
            ),
            patch.object(tts_engine, "get_engine") as get_engine,
        ):
            await tts_engine.run_free_task("gone")
        get_engine.assert_not_called()

    def test_get_engine_reads_settings(self) -> None:
        with patch.multiple(
            Settings,
            free_tts_base_url="http://x/",
            free_tts_model="m",
            free_tts_voice="v",
        ):
            engine = tts_engine.get_engine()
        assert (engine.base_url, engine.model, engine.voice) == ("http://x", "m", "v")


@pytest.mark.unit
class TestSttEngine:
    async def test_transcribe_posts_multipart(self, httpx_mock: HTTPXMock) -> None:
        httpx_mock.add_response(
            url="http://stt/audio/transcriptions", json={"text": "سلام دنیا"}
        )
        engine = stt_engine.SidecarAsrEngine("http://stt", model="nemo")

        assert await engine.transcribe(b"RIFF") == "سلام دنیا"
        request = httpx_mock.get_request()
        assert b'name="model"' in request.content
        assert b"nemo" in request.content
        assert b'name="file"' in request.content

    @pytest.mark.parametrize("social", [False, True])
    async def test_run_free_task_saves_result(self, social: bool) -> None:
        task = _queued_task(file_url="https://x.com/a/status/1")
        task.file_content = AsyncMock(return_value=BytesIO(b"audio"))
        engine = MagicMock(model="nemo")
        engine.transcribe_result = AsyncMock(
            return_value=stt_engine.SidecarResult(
                "متن", 0.0, [{"word": "متن", "start": 1.0, "end": 1.5}], "fa", "nemo"
            )
        )
        services = stt_engine.services
        with (
            patch.object(
                stt_engine.TranscribeTask, "get_by_uid", AsyncMock(return_value=task)
            ),
            patch.object(stt_engine, "get_engine", return_value=engine),
            patch.object(services, "is_social_video_url", return_value=social),
            patch.object(services, "_prepare_x_video", AsyncMock()) as prepare,
            patch.object(services, "save_result", AsyncMock()) as save_result,
        ):
            await stt_engine.run_free_task("task-1")

        assert prepare.await_count == int(social)
        save_result.assert_awaited_once()
        assert save_result.await_args.args == (task, "متن")
        assert save_result.await_args.kwargs["usage_amount"] == pytest.approx(0)
        assert save_result.await_args.kwargs["cues"] == [
            SubtitleCue(1000, 1500, "متن")
        ]
        assert task.provider == stt_engine.PROVIDER
        assert task.fallback_state == "completed"

    async def test_run_free_task_records_failure(self) -> None:
        task = _queued_task(file_url="https://cdn/a.mp3")
        task.file_content = AsyncMock(side_effect=OSError("404"))
        services = stt_engine.services
        with (
            patch.object(
                stt_engine.TranscribeTask, "get_by_uid", AsyncMock(return_value=task)
            ),
            patch.object(services, "save_error", AsyncMock()) as save_error,
        ):
            await stt_engine.run_free_task("task-1")
        save_error.assert_awaited_once_with(task, "free_fallback_failed: OSError")
        assert task.fallback_state == "failed"

    @pytest.mark.parametrize(
        ("exc", "code", "is_error"),
        [
            (stt_engine.NoClearSpeechError(0, 32.0), "no_clear_speech", False),
            (
                stt_engine.UnsupportedLanguageError("de", 40.0),
                "unsupported_language",
                False,
            ),
            (httpx.ConnectError("down"), None, True),
        ],
    )
    async def test_run_free_task_logs_only_real_failures_as_errors(
        self, exc: Exception, code: str | None, is_error: bool
    ) -> None:
        # AI-TOOLKIT-32: a music-only clip (0 words in 32 s) was refused
        # correctly and the user was told so, yet it reached GlitchTip as a
        # crash. Expected refusals must stay below ERROR; real faults must not.
        task = _queued_task(file_url="https://cdn/a.mp4")
        task.file_content = AsyncMock(return_value=BytesIO(b"audio"))
        engine = MagicMock(model="nemo")
        engine.transcribe_result = AsyncMock(side_effect=exc)
        services = stt_engine.services
        with (
            patch.object(
                stt_engine.TranscribeTask, "get_by_uid", AsyncMock(return_value=task)
            ),
            patch.object(stt_engine, "get_engine", return_value=engine),
            patch.object(stt_engine.diarizer, "start"),
            patch.object(services, "save_error", AsyncMock()) as save_error,
            # The test logging config disables this logger, so check the calls.
            patch.object(stt_engine, "logger") as logger,
        ):
            await stt_engine.run_free_task("task-1")

        assert stt_engine.failure_code(exc) == code
        save_error.assert_awaited_once()
        assert (logger.exception.called or logger.error.called) is is_error
        assert logger.exception.called or logger.info.called or logger.warning.called

    def test_grace_tier_skips_paid_auto_structure(self) -> None:
        task = MagicMock(is_free_fallback=True)
        assert should_auto_structure(task, "long transcript") is False

    def test_get_engine_reads_settings(self) -> None:
        with patch.multiple(
            Settings, free_stt_base_url="http://s/", free_stt_model="m"
        ):
            engine = stt_engine.get_engine()
        assert (engine.base_url, engine.model) == ("http://s", "m")


@pytest.mark.unit
class TestOcrEngine:
    async def test_extract_runs_pages_sequentially(self) -> None:
        pages = [BytesIO(b"1"), BytesIO(b"2")]
        with (
            patch.object(ocr_engine, "prepare_pages", return_value=pages),
            patch.object(ocr_engine, "_predict_single_image", side_effect=["a", None]),
        ):
            texts = await ocr_engine.PaddleLocalEngine().extract(BytesIO(), "image/png")
        assert texts == ["a", ""]

    async def test_run_free_task_saves_result(self) -> None:
        task = _queued_task()
        task.file_content = AsyncMock(return_value=BytesIO(b"png"))
        services = ocr_engine.services
        with (
            patch.object(
                ocr_engine.OcrTask, "get_by_uid", AsyncMock(return_value=task)
            ),
            patch.object(ocr_engine.mime, "check_file_type", return_value="image/png"),
            patch.object(
                ocr_engine.PaddleLocalEngine,
                "extract",
                AsyncMock(return_value=["a", "", "b"]),
            ),
            patch.object(services, "save_result", AsyncMock()) as save_result,
        ):
            await ocr_engine.run_free_task("task-1")

        args, kwargs = save_result.await_args
        assert args == (task, "a\n\nb")
        assert kwargs["usage_amount"] == pytest.approx(0)
        assert kwargs["provider_meta"]["engine"] == ocr_engine.ENGINE
        assert task.fallback_state == "completed"

    async def test_run_free_task_fails_when_no_text(self) -> None:
        task = _queued_task()
        task.file_content = AsyncMock(return_value=BytesIO(b"png"))
        services = ocr_engine.services
        with (
            patch.object(
                ocr_engine.OcrTask, "get_by_uid", AsyncMock(return_value=task)
            ),
            patch.object(ocr_engine.mime, "check_file_type", return_value="image/png"),
            patch.object(
                ocr_engine.PaddleLocalEngine, "extract", AsyncMock(return_value=[""])
            ),
            patch.object(services, "save_error", AsyncMock()) as save_error,
        ):
            await ocr_engine.run_free_task("task-1")
        save_error.assert_awaited_once_with(task, "free_fallback_failed: ValueError")
        assert task.fallback_state == "failed"


@pytest.mark.unit
class TestChatEngine:
    @pytest.mark.parametrize(
        ("header", "attempt", "expected"),
        [("3", 0, 3.0), ("999", 0, 10.0), ("soon", 2, 4.0), (None, 0, 1.0)],
    )
    def test_retry_delay(
        self, header: str | None, attempt: int, expected: float
    ) -> None:
        headers = {"retry-after": header} if header is not None else {}
        resp = httpx.Response(429, headers=headers)
        assert chat_engine.retry_delay(resp, attempt) == expected

    def _engine(self, retries: int = 2) -> chat_engine.FreeChatEngine:
        return chat_engine.FreeChatEngine(
            base_url="http://or/api/v1/",
            api_key="k",
            model="free:m",
            max_retries=retries,
        )

    async def test_complete_retries_429_then_succeeds(
        self, httpx_mock: HTTPXMock
    ) -> None:
        url = "http://or/api/v1/chat/completions"
        httpx_mock.add_response(url=url, status_code=429, headers={"retry-after": "0"})
        httpx_mock.add_response(url=url, json={"choices": []})

        assert await self._engine().complete([{"role": "user", "content": "hi"}]) == {
            "choices": []
        }
        first = httpx_mock.get_requests()[0]
        assert first.headers["authorization"] == "Bearer k"
        assert json.loads(first.content)["model"] == "free:m"

    async def test_complete_raises_after_retries(self, httpx_mock: HTTPXMock) -> None:
        url = "http://or/api/v1/chat/completions"
        httpx_mock.add_response(url=url, status_code=429, headers={"retry-after": "0"})
        httpx_mock.add_response(url=url, status_code=429, headers={"retry-after": "0"})
        with pytest.raises(httpx.HTTPStatusError):
            await self._engine(retries=1).complete([])

    def test_get_engine_reads_settings(self) -> None:
        with patch.multiple(
            Settings,
            openrouter_base_url="http://or",
            openrouter_api_key="k",
            free_chat_model="free:m",
            free_chat_max_retries=5,
        ):
            engine = chat_engine.get_engine()
        assert (engine.model, engine.max_retries) == ("free:m", 5)

    async def test_should_fallback_skips_quota_when_disabled(self) -> None:
        with (
            patch.object(chat_engine, "is_enabled", return_value=False),
            patch.object(chat_engine.finance, "check_quota", AsyncMock()) as check,
        ):
            assert (
                await chat_engine.should_fallback("u", 1.0, workspace_id=None) is False
            )
        check.assert_not_awaited()

    @pytest.mark.parametrize(("quota", "expected"), [("0", True), ("5", False)])
    async def test_should_fallback_compares_quota(
        self, quota: str, expected: bool
    ) -> None:
        with (
            patch.object(chat_engine, "is_enabled", return_value=True),
            patch.object(
                chat_engine.finance,
                "check_quota",
                AsyncMock(return_value=Decimal(quota)),
            ),
        ):
            assert (
                await chat_engine.should_fallback("u", 1.0, workspace_id="w")
                is expected
            )

    @pytest.mark.parametrize(
        ("response", "content"),
        [({"choices": [{"message": {"content": " hi "}}]}, "hi"), ({}, "")],
    )
    async def test_complete_free_reply_persists_notice(
        self, response: dict, content: str
    ) -> None:
        engine = MagicMock(model="free:m")
        engine.complete = AsyncMock(return_value=response)
        thread = MagicMock(uid="th")
        with (
            patch.object(chat_engine, "get_engine", return_value=engine),
            patch.object(chat_engine.ChatMessage, "create_item", AsyncMock()) as create,
        ):
            await chat_engine.complete_free_reply(thread=thread, user_id="u", msgs=[])
        data = create.await_args.args[0]
        assert data["content"] == content
        assert data["completion_extra"]["usage_amount"] == pytest.approx(0)
        assert data["completion_extra"]["free_fallback"]["tier"] == "grace"


@pytest.mark.unit
class TestServiceInterception:
    """Each paid service hands unfunded work to the free tier instead of failing."""

    async def test_tts_queues_unfunded_task(self) -> None:
        from apps.texttospeech import services

        task = MagicMock(text="hi", user_id="u", workspace_id=None)
        task.save_report = AsyncMock()
        with (
            patch.object(services, "resolve_api_key"),
            patch.object(
                services.finance, "check_quota", AsyncMock(return_value=Decimal(0))
            ),
            patch.object(
                services.free_fallback,
                "route_task",
                AsyncMock(return_value=RouteResult.queued),
            ),
            patch.object(services.httpx, "AsyncClient") as client,
        ):
            assert await services.process_tts(task) is task
        client.assert_not_called()
        task.save_report.assert_not_awaited()

    async def test_tts_disabled_keeps_quota_error(self) -> None:
        from apps.texttospeech import services

        task = MagicMock(text="hi", user_id="u", workspace_id=None)
        task.save_report = AsyncMock()
        with (
            patch.object(services, "resolve_api_key"),
            patch.object(
                services.finance, "check_quota", AsyncMock(return_value=Decimal(0))
            ),
            patch.object(
                services.free_fallback,
                "route_task",
                AsyncMock(return_value=RouteResult.disabled),
            ),
        ):
            await services.process_tts(task)
        assert task.task_status == TaskStatusEnum.error
        task.save_report.assert_awaited_once_with("insufficient_quota")

    @pytest.mark.parametrize(
        ("routed", "released", "error"),
        [(RouteResult.queued, 1, 0), (RouteResult.disabled, 0, 1)],
    )
    async def test_stt_route_unfunded(
        self, routed: RouteResult, released: int, error: int
    ) -> None:
        from apps.transcribe import services

        task = MagicMock(uid="t")
        conditions = MagicMock()
        conditions.release_condition = AsyncMock()
        with (
            patch.object(
                services.free_fallback, "route_task", AsyncMock(return_value=routed)
            ),
            patch.object(
                services.conditions, "get_conditions", return_value=conditions
            ),
            patch.object(services, "save_error", AsyncMock()) as save_error,
        ):
            await services._route_unfunded(task)
        assert conditions.release_condition.await_count == released
        assert save_error.await_count == error

    async def test_ocr_route_unfunded_keeps_error_path(self) -> None:
        from apps.ocr import services

        task = MagicMock()
        with (
            patch.object(
                services.free_fallback,
                "route_task",
                AsyncMock(return_value=RouteResult.disabled),
            ),
            patch.object(services, "save_error", AsyncMock()) as save_error,
        ):
            await services._route_unfunded(task, "insufficient_quota:0:3")
        save_error.assert_awaited_once_with(task, "insufficient_quota:0:3")

    async def test_ocr_route_unfunded_queued(self) -> None:
        from apps.ocr import services

        task = MagicMock()
        with (
            patch.object(
                services.free_fallback,
                "route_task",
                AsyncMock(return_value=RouteResult.queued),
            ),
            patch.object(services, "save_error", AsyncMock()) as save_error,
        ):
            assert await services._route_unfunded(task, "x") is task
        save_error.assert_not_awaited()

    async def test_chat_answers_unfunded_user_with_free_model(self) -> None:
        from apps.language.chat import services

        thread = MagicMock(
            uid="th", chat_model="codex/gpt-6-luna", workspace_id=None
        )
        reply = MagicMock()
        with (
            patch.object(
                services,
                "messages_as_openrouter",
                AsyncMock(return_value=[{"role": "user", "content": "hi"}]),
            ),
            patch.object(
                services.free_engine, "should_fallback", AsyncMock(return_value=True)
            ),
            patch.object(
                services.free_engine,
                "complete_free_reply",
                AsyncMock(return_value=reply),
            ),
            patch.object(services.finance, "check_quota_or_error", AsyncMock()) as gate,
        ):
            result = await services.complete_assistant_message(
                thread=thread, user_id="u"
            )
        assert result is reply
        gate.assert_not_awaited()
