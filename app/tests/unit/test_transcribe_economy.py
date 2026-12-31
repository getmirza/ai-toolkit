"""Unit tests for the paid economy transcription tier (Shenava sidecar)."""

from io import BytesIO
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from pytest_httpx import HTTPXMock

from apps.transcribe import economy
from apps.transcribe import free_engine as stt_engine
from utils.billing import finance

PRODUCTION_PRICING = {
    "transcribe": {"markup": 1.2, "providers": {"soniox": {"per_minute": 1}}},
}


def _task(**attrs: object) -> MagicMock:
    task = MagicMock()
    task.uid = "task-1"
    task.user_id = "user-1"
    task.workspace_id = "ws-1"
    task.provider = "shenava"
    task.audio_duration = 60.0
    task.file_url = "https://example.com/a.ogg"
    task.update_and_emit = AsyncMock()
    task.file_content = AsyncMock(return_value=BytesIO(b"OGG"))
    for key, value in attrs.items():
        setattr(task, key, value)
    return task


def _engine(
    text: str = "سلام",
    duration: float = 120.0,
    *,
    language: str = "fa",
    model: str = "shenava-koochik-v1.0",
) -> MagicMock:
    engine = MagicMock(model="shenava-koochik-v1.0")
    engine.transcribe_result = AsyncMock(
        return_value=stt_engine.SidecarResult(
            text=text, duration=duration, words=[], language=language, model=model
        )
    )
    return engine


@pytest.mark.unit
class TestEconomyPrice:
    def test_shenava_costs_one_tenth_of_soniox(self) -> None:
        with patch("utils.billing.finance.Settings") as settings:
            settings.pricing = None
            soniox = finance.estimate_transcribe_cost(minutes=10, provider="soniox")
            shenava = finance.estimate_transcribe_cost(minutes=10, provider="shenava")

        assert shenava == pytest.approx(soniox / 10)

    def test_configured_table_without_shenava_keeps_the_default_price(self) -> None:
        # Production's AI_TOOLKIT_PRICING lists only soniox.
        with patch("utils.billing.finance.Settings") as settings:
            settings.pricing = PRODUCTION_PRICING
            cost = finance.estimate_transcribe_cost(minutes=10, provider="shenava")

        assert cost == pytest.approx(10 * 0.1 * 1.2)


@pytest.mark.unit
class TestSidecarDuration:
    async def test_returns_text_and_duration(self, httpx_mock: HTTPXMock) -> None:
        httpx_mock.add_response(
            url="http://stt/audio/transcriptions",
            json={"text": "سلام", "duration": 12.5, "model": "m"},
        )
        engine = stt_engine.SidecarAsrEngine("http://stt/", model="m")

        assert await engine.transcribe_with_duration(b"x") == ("سلام", 12.5)

    async def test_missing_duration_is_zero(self, httpx_mock: HTTPXMock) -> None:
        httpx_mock.add_response(
            url="http://stt/audio/transcriptions", json={"text": "سلام"}
        )
        engine = stt_engine.SidecarAsrEngine("http://stt", model="m")

        assert await engine.transcribe_with_duration(b"x") == ("سلام", 0.0)


@pytest.mark.unit
class TestProcessEconomy:
    async def test_meters_the_decoded_duration_at_the_economy_price(self) -> None:
        task = _task()
        usage = MagicMock(amount=0.24, uid="usage-1")
        with (
            patch.object(economy.Settings, "free_stt_base_url", "http://stt"),
            patch.object(economy, "get_engine", return_value=_engine(duration=120)),
            patch.object(
                economy.finance, "meter_cost", AsyncMock(return_value=usage)
            ) as meter,
            patch.object(
                economy.services, "save_result", AsyncMock(return_value=task)
            ) as save,
            patch.object(economy.conditions, "get_conditions") as get_conditions,
        ):
            get_conditions.return_value.release_condition = AsyncMock()
            with patch("utils.billing.finance.Settings") as settings:
                settings.pricing = PRODUCTION_PRICING
                await economy.process_economy(task)

        cost = meter.await_args.args[1]
        assert cost == pytest.approx(2 * 0.1 * 1.2)
        assert meter.await_args.kwargs["workspace_id"] == "ws-1"
        assert meter.await_args.kwargs["meta_data"]["provider"] == "shenava"
        save.assert_awaited_once_with(
            task, "سلام", 0.24, "usage-1", cues=[], speaker_info=None
        )
        assert task.audio_duration_seconds == pytest.approx(120)
        assert task.model == "shenava-koochik-v1.0"

    async def test_the_charge_names_the_attempt_of_the_task(self) -> None:
        task = _task(meta_data={"attempt_id": "op-1"})
        usage = MagicMock(amount=0.24, uid="usage-1")
        with (
            patch.object(economy.Settings, "free_stt_base_url", "http://stt"),
            patch.object(economy, "get_engine", return_value=_engine(duration=120)),
            patch.object(
                economy.finance, "meter_cost", AsyncMock(return_value=usage)
            ) as meter,
            patch.object(economy.services, "save_result", AsyncMock(return_value=task)),
            patch.object(economy.conditions, "get_conditions") as get_conditions,
        ):
            get_conditions.return_value.release_condition = AsyncMock()
            await economy.process_economy(task)

        assert meter.await_args.kwargs["meta_data"]["attempt_id"] == "op-1"

    async def test_engine_failure_is_an_error_and_is_not_billed(self) -> None:
        task = _task()
        engine = _engine()
        engine.transcribe_result = AsyncMock(side_effect=httpx.ConnectError("down"))
        with (
            patch.object(economy.Settings, "free_stt_base_url", "http://stt"),
            patch.object(economy, "get_engine", return_value=engine),
            patch.object(economy.finance, "meter_cost", AsyncMock()) as meter,
            patch.object(
                economy.services, "save_error", AsyncMock(return_value=task)
            ) as save_error,
        ):
            await economy.process_economy(task)

        meter.assert_not_awaited()
        assert "economy_transcription_failed" in save_error.await_args.args[1]

    async def test_metering_failure_still_delivers_the_transcript(self) -> None:
        task = _task()
        with (
            patch.object(economy.Settings, "free_stt_base_url", "http://stt"),
            patch.object(economy, "get_engine", return_value=_engine(duration=60)),
            patch.object(
                economy.finance,
                "meter_cost",
                AsyncMock(side_effect=RuntimeError("saas down")),
            ),
            patch.object(
                economy.services, "save_result", AsyncMock(return_value=task)
            ) as save,
            patch.object(economy.conditions, "get_conditions") as get_conditions,
        ):
            get_conditions.return_value.release_condition = AsyncMock()
            await economy.process_economy(task)

        save.assert_awaited_once()
        assert save.await_args.args[1] == "سلام"

    async def test_without_sidecar_url_it_fails_clearly(self) -> None:
        task = _task()
        with (
            patch.object(economy.Settings, "free_stt_base_url", None),
            patch.object(
                economy.services, "save_error", AsyncMock(return_value=task)
            ) as save_error,
        ):
            await economy.process_economy(task)

        assert save_error.await_args.args[1] == "economy_engine_unavailable"


@pytest.mark.unit
class TestProcessTranscribeRouting:
    async def test_funded_shenava_task_runs_economy_not_soniox(self) -> None:
        from apps.transcribe.services import process_transcribe

        task = _task(meta_data={})
        with (
            patch(
                "apps.transcribe.services.finance.check_quota",
                new_callable=AsyncMock,
                return_value=100,
            ) as check_quota,
            patch(
                "apps.transcribe.services._prepare_video_audio", new_callable=AsyncMock
            ),
            patch.object(
                economy, "process_economy", AsyncMock(return_value=task)
            ) as run_economy,
            patch(
                "apps.transcribe.services._process_single_job", new_callable=AsyncMock
            ) as soniox_job,
        ):
            await process_transcribe(task)

        run_economy.assert_awaited_once_with(task, sync=False)
        soniox_job.assert_not_awaited()
        # Quota is reserved at the economy price (1 minute x 0.1 x markup).
        assert check_quota.await_args.args[1] == pytest.approx(0.1 * 1.2)

    async def test_unfunded_shenava_task_goes_to_the_free_queue(self) -> None:
        from apps.transcribe.services import process_transcribe

        task = _task(meta_data={})
        with (
            patch(
                "apps.transcribe.services.finance.check_quota",
                new_callable=AsyncMock,
                return_value=0,
            ),
            patch(
                "apps.transcribe.services._route_unfunded",
                new_callable=AsyncMock,
                return_value=task,
            ) as route_unfunded,
            patch.object(economy, "process_economy", AsyncMock()) as run_economy,
        ):
            await process_transcribe(task)

        route_unfunded.assert_awaited_once_with(task)
        run_economy.assert_not_awaited()


@pytest.mark.unit
class TestSidecarLanguage:
    async def test_asks_for_the_language_check_and_reads_the_model(
        self, httpx_mock: HTTPXMock
    ) -> None:
        httpx_mock.add_response(
            url="http://stt/audio/transcriptions",
            json={"text": "hello there", "duration": 2.0, "model": "parakeet-tdt-0.6b-v2", "language": "en"},
        )
        engine = stt_engine.SidecarAsrEngine("http://stt", model="m")

        result = await engine.transcribe_result(b"x")

        assert (result.language, result.model) == ("en", "parakeet-tdt-0.6b-v2")
        sent = httpx_mock.get_request().read()
        assert b'name="language"\r\n\r\nauto' in sent

    async def test_old_sidecar_reply_means_persian(self, httpx_mock: HTTPXMock) -> None:
        httpx_mock.add_response(url="http://stt/audio/transcriptions", json={"text": "سلام", "duration": 2.0})
        engine = stt_engine.SidecarAsrEngine("http://stt", model="m")

        result = await engine.transcribe_result(b"x")

        assert (result.language, result.model) == ("fa", "m")

    async def test_unsupported_language_is_its_own_error(self, httpx_mock: HTTPXMock) -> None:
        httpx_mock.add_response(
            url="http://stt/audio/transcriptions",
            status_code=422,
            json={"detail": {"code": "unsupported_language", "language": "ar"}},
        )
        engine = stt_engine.SidecarAsrEngine("http://stt", model="m")

        with pytest.raises(stt_engine.UnsupportedLanguageError) as caught:
            await engine.transcribe_result(b"x")
        assert caught.value.language == "ar"

    async def test_other_422_is_an_http_error(self, httpx_mock: HTTPXMock) -> None:
        httpx_mock.add_response(url="http://stt/audio/transcriptions", status_code=422, json={"detail": "bad form"})
        engine = stt_engine.SidecarAsrEngine("http://stt", model="m")

        with pytest.raises(httpx.HTTPStatusError):
            await engine.transcribe_result(b"x")

    async def test_four_words_for_three_minutes_is_refused(self, httpx_mock: HTTPXMock) -> None:
        # The real case of 2026-10-31: an English video through the Persian model.
        httpx_mock.add_response(
            url="http://stt/audio/transcriptions",
            json={"text": "، است است است است", "duration": 170.5, "language": "fa"},
        )
        engine = stt_engine.SidecarAsrEngine("http://stt", model="m")

        with pytest.raises(stt_engine.NoClearSpeechError):
            await engine.transcribe_result(b"x")


@pytest.mark.unit
class TestEnoughSpeech:
    @pytest.mark.parametrize(
        ("words", "seconds"),
        [(0, 10.0), (1, 29.0), (10, 60.0), (300, 180.0)],
    )
    def test_accepted(self, words: int, seconds: float) -> None:
        stt_engine.check_enough_speech(" ".join(["کلمه"] * words), seconds)

    @pytest.mark.parametrize(("words", "seconds"), [(0, 30.0), (4, 170.0), (9, 120.0)])
    def test_refused(self, words: int, seconds: float) -> None:
        with pytest.raises(stt_engine.NoClearSpeechError):
            stt_engine.check_enough_speech(" ".join(["کلمه"] * words), seconds)


@pytest.mark.unit
class TestEconomyLanguages:
    async def test_english_is_written_locally_at_the_economy_price(self) -> None:
        task = _task(meta_data={})
        usage = MagicMock(amount=0.24, uid="usage-1")
        engine = _engine("hello world", 120, language="en", model="parakeet-tdt-0.6b-v2")
        with (
            patch.object(economy.Settings, "free_stt_base_url", "http://stt"),
            patch.object(economy, "get_engine", return_value=engine),
            patch.object(economy.finance, "meter_cost", AsyncMock(return_value=usage)) as meter,
            patch.object(economy.services, "save_result", AsyncMock(return_value=task)),
            patch.object(economy.services, "run_on_soniox", AsyncMock()) as soniox,
            patch.object(economy.conditions, "get_conditions") as get_conditions,
        ):
            get_conditions.return_value.release_condition = AsyncMock()
            with patch("utils.billing.finance.Settings") as settings:
                settings.pricing = PRODUCTION_PRICING
                await economy.process_economy(task)

        assert meter.await_args.args[1] == pytest.approx(2 * 0.1 * 1.2)
        assert meter.await_args.kwargs["meta_data"]["language"] == "en"
        assert task.model == "parakeet-tdt-0.6b-v2"
        assert task.meta_data["stt_language"] == "en"
        soniox.assert_not_awaited()

    async def test_other_language_moves_to_soniox_at_the_soniox_price(self) -> None:
        task = _task(meta_data={})
        engine = _engine()
        engine.transcribe_result = AsyncMock(side_effect=stt_engine.UnsupportedLanguageError("ar"))
        with (
            patch.object(economy.Settings, "free_stt_base_url", "http://stt"),
            patch.object(economy, "get_engine", return_value=engine),
            patch.object(economy.finance, "meter_cost", AsyncMock()) as meter,
            patch(
                "apps.transcribe.services.finance.check_quota",
                new_callable=AsyncMock,
                return_value=100,
            ) as check_quota,
            patch.object(economy.services, "run_on_soniox", AsyncMock(return_value=task)) as soniox,
        ):
            await economy.process_economy(task)

        soniox.assert_awaited_once_with(task, sync=False)
        assert task.provider == "soniox"
        assert task.meta_data["economy_language"] == "ar"
        # Quota is checked again at the standard price (1 minute x 1 x markup).
        assert check_quota.await_args.args[1] == pytest.approx(1 * 1.2)
        meter.assert_not_awaited()  # Soniox meters when it finishes

    async def test_other_language_without_credit_fails_clearly(self) -> None:
        task = _task(meta_data={})
        engine = _engine()
        engine.transcribe_result = AsyncMock(side_effect=stt_engine.UnsupportedLanguageError("tr"))
        with (
            patch.object(economy.Settings, "free_stt_base_url", "http://stt"),
            patch.object(economy, "get_engine", return_value=engine),
            patch(
                "apps.transcribe.services.finance.check_quota",
                new_callable=AsyncMock,
                return_value=0,
            ),
            patch.object(economy.services, "run_on_soniox", AsyncMock()) as soniox,
            patch.object(economy.services, "save_error", AsyncMock(return_value=task)) as save_error,
        ):
            await economy.process_economy(task)

        soniox.assert_not_awaited()
        assert save_error.await_args.args[1] == "unsupported_language"
        assert task.provider == "shenava"

    async def test_other_language_without_credit_is_written_locally(self) -> None:
        task = _task(meta_data={})
        engine = _engine("مرحبا بالعالم", 60, language="ar", model="telegram-tinyasr-ar")
        engine.transcribe_result = AsyncMock(
            side_effect=[
                stt_engine.UnsupportedLanguageError("ar", 60.0),
                engine.transcribe_result.return_value,
            ]
        )
        usage = MagicMock(amount=0.12, uid="usage-1")
        with (
            patch.object(economy.Settings, "free_stt_base_url", "http://stt"),
            patch.object(economy, "get_engine", return_value=engine),
            patch(
                "apps.transcribe.services.finance.check_quota",
                new_callable=AsyncMock,
                return_value=0,
            ),
            patch.object(economy.finance, "meter_cost", AsyncMock(return_value=usage)) as meter,
            patch.object(economy.services, "run_on_soniox", AsyncMock()) as soniox,
            patch.object(economy.services, "save_result", AsyncMock(return_value=task)) as save,
            patch.object(economy.conditions, "get_conditions") as get_conditions,
        ):
            get_conditions.return_value.release_condition = AsyncMock()
            await economy.process_economy(task)

        soniox.assert_not_awaited()
        assert engine.transcribe_result.await_args.kwargs == {"any_language": True}
        assert save.await_args.args[1] == "مرحبا بالعالم"
        assert meter.await_args.kwargs["meta_data"]["provider"] == "shenava"

    async def test_no_clear_speech_is_an_error_and_is_not_billed(self) -> None:
        task = _task(meta_data={})
        engine = _engine()
        engine.transcribe_result = AsyncMock(side_effect=stt_engine.NoClearSpeechError(4, 171))
        with (
            patch.object(economy.Settings, "free_stt_base_url", "http://stt"),
            patch.object(economy, "get_engine", return_value=engine),
            patch.object(economy.finance, "meter_cost", AsyncMock()) as meter,
            patch.object(economy.services, "save_error", AsyncMock(return_value=task)) as save_error,
        ):
            await economy.process_economy(task)

        meter.assert_not_awaited()
        assert save_error.await_args.args[1] == "no_clear_speech"


@pytest.mark.unit
class TestOtherLanguageLength:
    async def test_the_422_carries_the_audio_length(self, httpx_mock: HTTPXMock) -> None:
        httpx_mock.add_response(
            url="http://stt/audio/transcriptions",
            status_code=422,
            json={"detail": {"code": "unsupported_language", "language": "ar", "seconds": 1800.5}},
        )
        engine = stt_engine.SidecarAsrEngine("http://stt", model="m")

        with pytest.raises(stt_engine.UnsupportedLanguageError) as caught:
            await engine.transcribe_result(b"x")
        assert caught.value.seconds == pytest.approx(1800.5)

    async def test_the_standard_credit_check_uses_the_real_length(self) -> None:
        """Not the 1-minute guess for an unknown length (review, 2026-11-01)."""
        task = _task(meta_data={}, audio_duration_seconds=None)
        engine = _engine()
        engine.transcribe_result = AsyncMock(
            side_effect=stt_engine.UnsupportedLanguageError("ar", 1800.0)
        )
        with (
            patch.object(economy.Settings, "free_stt_base_url", "http://stt"),
            patch.object(economy, "get_engine", return_value=engine),
            patch.object(economy, "_move_to_standard", AsyncMock(return_value=task)) as move,
        ):
            await economy.process_economy(task)

        assert task.audio_duration_seconds == pytest.approx(1800.0)
        move.assert_awaited_once_with(task, "ar", sync=False)
