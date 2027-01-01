"""``mirza-stt-tiny``: Telegram's models, chosen by name and listed for agents."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from apps.openai_compat import audio as openai_audio
from apps.openai_compat import catalog
from apps.transcribe import economy, free_engine, model_names
from apps.transcribe.free_engine import SidecarAsrEngine, SidecarResult
from apps.transcribe.models import TranscribeTask
from apps.transcribe.schemas import (
    TranscribeTaskBase64Schema,
    TranscribeTaskSchemaCreate,
    TranscribeTaskUploadFormSchema,
)
from pytest_httpx import HTTPXMock
from server.config import Settings
from utils import content_cache
from utils.billing import finance

RESULT = SidecarResult("merhaba", 60.0, [], "tr", "telegram-tinyasr-tr")


@pytest.fixture(autouse=True)
def engine_on() -> object:
    catalog._RAW_CACHE.pop("local-stt:languages", None)
    free_engine.reset_pool()
    with patch.object(Settings, "free_stt_base_url", "http://stt"):
        yield
    catalog._RAW_CACHE.pop("local-stt:languages", None)


@pytest.mark.unit
class TestName:
    def test_it_runs_on_our_engine_and_a_bare_provider_stays_economy(self) -> None:
        assert model_names.resolve("soniox", "mirza-stt-tiny") == (
            "shenava",
            None,
            "mirza-stt-tiny",
        )
        assert model_names.resolve("shenava", None)[2] == "mirza-stt-economy"

    def test_every_create_route_takes_the_language(self) -> None:
        created = TranscribeTaskSchemaCreate(
            file_url="https://x/a.mp3", model="mirza-stt-tiny", language="tr"
        )
        assert (created.mirza_model, created.language) == ("mirza-stt-tiny", "tr")
        inline = TranscribeTaskBase64Schema(
            content_base64="QUJD", model="mirza-stt-tiny", language="tr"
        )
        assert inline.to_create_schema().language == "tr"
        form = TranscribeTaskUploadFormSchema.as_form(
            provider="soniox",
            model="mirza-stt-tiny",
            language="tr",
            lane="fast",
            audio_duration_seconds=None,
            user_id=None,
            webhook_url=None,
            meta_data=None,
        )
        assert form.language == "tr"


@pytest.mark.unit
class TestEngine:
    async def test_the_sidecar_gets_the_engine_and_the_language(
        self, httpx_mock: HTTPXMock
    ) -> None:
        httpx_mock.add_response(
            json={"text": "merhaba", "duration": 2.0, "model": "telegram-tinyasr-tr"}
        )
        await SidecarAsrEngine("http://stt", model="m").transcribe_result(
            b"x", tiny=True, language="tr"
        )
        sent = httpx_mock.get_request().read()
        assert b'name="engine"\r\n\r\ntelegram' in sent
        assert b'name="language"\r\n\r\ntr' in sent

    async def test_an_older_sidecar_is_an_error_not_persian_text(
        self, httpx_mock: HTTPXMock
    ) -> None:
        httpx_mock.add_response(
            json={"text": "a", "duration": 2.0, "language": "fa", "model": "rizeh"}
        )
        with pytest.raises(free_engine.EngineTooOldError):
            await SidecarAsrEngine("http://stt", model="m").transcribe_result(
                b"x", tiny=True, language="tr"
            )

    async def test_saved_results_are_per_model_and_language(self) -> None:
        def task(model: str, language: str | None) -> TranscribeTask:
            return TranscribeTask.model_construct(
                user_id="u", workspace_id=None, file_url="https://x/a.mp3",
                provider="shenava", model=None, mirza_model=model, language=language,
            )  # fmt: skip

        keys = [
            await content_cache.cache_key(task(*options))
            for options in (
                ("mirza-stt-economy", None),
                ("mirza-stt-tiny", "ar"),
                ("mirza-stt-tiny", "tr"),
                ("mirza-stt-tiny", None),
            )
        ]
        assert None not in keys
        assert len(set(keys)) == 4

    async def test_other_callers_still_send_auto(self, httpx_mock: HTTPXMock) -> None:
        httpx_mock.add_response(json={"text": "a", "duration": 2.0})
        await SidecarAsrEngine("http://stt", model="m").transcribe_result(
            b"x", language="tr"
        )
        sent = httpx_mock.get_request().read()
        assert b'name="language"\r\n\r\nauto' in sent
        assert b"telegram" not in sent

    async def test_a_task_never_moves_to_the_standard_tier(self) -> None:
        engine = MagicMock()
        engine.transcribe_result = AsyncMock(
            side_effect=free_engine.UnsupportedLanguageError("sw")
        )
        task = MagicMock(mirza_model="mirza-stt-tiny", language="sw")
        with (
            patch.object(economy.services, "_check_and_deduct_quota") as quota,
            pytest.raises(free_engine.UnsupportedLanguageError),
        ):
            await economy._transcribe(task, engine, b"x")
        quota.assert_not_called()
        engine.transcribe_result.assert_awaited_once_with(
            b"x", tiny=True, language="sw"
        )


@pytest.mark.unit
class TestOpenAiRoute:
    async def _call(self, transcribe: AsyncMock) -> tuple[dict, AsyncMock]:
        engine = MagicMock(transcribe_result=transcribe)
        with (
            patch.object(openai_audio, "_probe_audio_duration", AsyncMock(return_value=60.0)),
            patch.object(openai_audio.free_engine, "get_engine", return_value=engine),
            patch.object(finance, "check_quota_or_error", AsyncMock()),
            patch.object(finance, "meter_cost", AsyncMock()) as meter,
        ):
            body = await openai_audio.create_transcription(
                b"x", filename="a.mp3", user_id="u", model="mirza-stt-tiny",
                language="tr", response_format="verbose_json",
            )  # fmt: skip
        return body, meter

    async def test_it_answers_and_meters_the_economy_price(self) -> None:
        transcribe = AsyncMock(return_value=RESULT)
        body, meter = await self._call(transcribe)
        assert (body["text"], body["model"], body["language"]) == (
            "merhaba",
            "mirza-stt-tiny",
            "tr",
        )
        assert transcribe.await_args.kwargs["tiny"] is True
        assert meter.await_args.args[1] == pytest.approx(
            finance.estimate_transcribe_cost(minutes=1, provider="shenava")
        )
        assert meter.await_args.kwargs["meta_data"]["mirza_model"] == "mirza-stt-tiny"

    async def test_an_unknown_language_is_a_400_that_says_where_the_list_is(self) -> None:
        refused = AsyncMock(side_effect=free_engine.UnsupportedLanguageError("sw"))
        with pytest.raises(Exception, match="supported_languages") as exc:
            await self._call(refused)
        assert exc.value.status_code == 400


@pytest.mark.unit
class TestDiscovery:
    async def test_the_engine_says_which_languages(self, httpx_mock: HTTPXMock) -> None:
        httpx_mock.add_response(
            url="http://stt/languages", json={"data": [{"id": "ar"}, {"id": "tr"}]}
        )
        (row,) = await catalog._tiny_models()
        assert row["id"] == "mirza-stt-tiny"
        assert row["supported_languages"] == ["ar", "tr"]
        assert row["pricing"]["per_minute"] == finance.estimate_transcribe_cost(
            minutes=1, provider="shenava"
        )
        found = catalog.filter_models([row], capability="transcription", provider="mirza")
        assert [r["id"] for r in found["data"]] == ["mirza-stt-tiny"]

    async def test_an_older_engine_hides_the_name(self, httpx_mock: HTTPXMock) -> None:
        httpx_mock.add_response(url="http://stt/languages", status_code=404)
        assert await catalog._tiny_models() == []
        assert await catalog._tiny_models() == []  # not asked again at once
        assert len(httpx_mock.get_requests()) == 1
