"""Unit tests for the Mirza transcription model names and their pricing."""

from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from pydantic import ValidationError

from apps.openai_compat import audio as openai_audio
from apps.openai_compat import catalog
from apps.transcribe import free_engine, model_names
from apps.transcribe.schemas import (
    TranscribeTaskBase64Schema,
    TranscribeTaskSchemaCreate,
    TranscribeTaskUploadFormSchema,
)
from server.config import Settings
from utils.billing import finance


def _create(**fields: object) -> TranscribeTaskSchemaCreate:
    return TranscribeTaskSchemaCreate(file_url="https://x/a.mp3", **fields)


@pytest.mark.unit
class TestResolve:
    def test_standard_name_picks_soniox(self) -> None:
        assert model_names.resolve("soniox", "mirza-stt") == (
            "soniox",
            None,
            "mirza-stt",
        )

    def test_economy_name_overrides_the_default_provider(self) -> None:
        assert model_names.resolve("soniox", "mirza-stt-economy") == (
            "shenava",
            None,
            "mirza-stt-economy",
        )

    def test_name_is_case_insensitive(self) -> None:
        assert model_names.resolve("soniox", " Mirza-STT ")[2] == "mirza-stt"

    def test_old_provider_values_are_unchanged(self) -> None:
        assert model_names.resolve("shenava", None) == (
            "shenava",
            None,
            "mirza-stt-economy",
        )
        assert model_names.resolve("soniox", "soniox/stt-async-v5") == (
            "soniox",
            "soniox/stt-async-v5",
            "mirza-stt",
        )

    def test_unknown_provider_has_no_name(self) -> None:
        assert model_names.resolve("other", None) == ("other", None, None)

    def test_name_with_a_conflicting_provider_is_refused(self) -> None:
        with pytest.raises(ValueError, match="cannot be combined"):
            model_names.resolve("shenava", "mirza-stt")

    def test_name_with_its_own_provider_is_fine(self) -> None:
        assert model_names.resolve("shenava", "mirza-stt-economy")[0] == "shenava"


@pytest.mark.unit
class TestCreateSchemas:
    def test_defaults_are_standard_and_fast(self) -> None:
        data = _create()

        assert (data.provider, data.model, data.lane) == ("soniox", None, "fast")
        assert data.mirza_model == "mirza-stt"
        assert data.lane_note is None

    def test_economy_name_sets_provider_and_reports_the_name(self) -> None:
        data = _create(model="mirza-stt-economy")

        assert (data.provider, data.model) == ("shenava", None)
        assert data.mirza_model == "mirza-stt-economy"

    def test_old_economy_provider_still_works_and_gets_the_name(self) -> None:
        data = _create(provider="shenava")

        assert (data.provider, data.mirza_model) == ("shenava", "mirza-stt-economy")

    def test_provider_style_model_is_kept(self) -> None:
        data = _create(model="soniox/stt-async-v5")

        assert data.model == "soniox/stt-async-v5"
        assert data.mirza_model == "mirza-stt"

    def test_lane_is_independent_of_the_tier(self) -> None:
        for model in ("mirza-stt", "mirza-stt-economy"):
            for lane_name in ("fast", "batch"):
                data = _create(model=model, lane=lane_name)
                assert data.lane == lane_name
                assert data.mirza_model == model

    def test_unknown_lane_is_refused(self) -> None:
        with pytest.raises(ValidationError):
            _create(lane="slow")

    def test_batch_carries_a_start_note(self) -> None:
        with patch.object(Settings, "transcribe_queue_enabled", True):
            data = _create(lane="batch")

        assert data.lane_note is not None
        assert "no fixed start time" in data.lane_note

    def test_base64_payload_passes_name_and_lane(self) -> None:
        payload = TranscribeTaskBase64Schema(
            content_base64="QUJD", model="mirza-stt-economy", lane="batch"
        )

        data = payload.to_create_schema()

        assert (data.provider, data.mirza_model, data.lane) == (
            "shenava",
            "mirza-stt-economy",
            "batch",
        )

    def test_upload_form_validates_the_lane(self) -> None:
        form = TranscribeTaskUploadFormSchema.as_form(
            provider="soniox",
            model="mirza-stt",
            lane=" Batch ",
            audio_duration_seconds=None,
            user_id=None,
            webhook_url=None,
            meta_data=None,
        )

        assert form.lane == "batch"
        with pytest.raises(Exception, match="lane must be fast or batch") as exc:
            TranscribeTaskUploadFormSchema.as_form(
                provider="soniox",
                model=None,
                lane="slow",
                audio_duration_seconds=None,
                user_id=None,
                webhook_url=None,
                meta_data=None,
            )
        assert exc.value.status_code == 422


@pytest.mark.unit
class TestPricing:
    def test_standard_name_costs_the_soniox_price(self) -> None:
        price = finance.estimate_transcribe_cost(minutes=1, provider="soniox")
        with patch.object(Settings, "soniox_api_key", "k"):
            rows = {m["id"]: m for m in catalog._mirza_models()}

        assert rows["mirza-stt"]["pricing"]["per_minute"] == price

    def test_economy_is_one_tenth_of_standard(self) -> None:
        with (
            patch.object(Settings, "soniox_api_key", "k"),
            patch.object(Settings, "free_stt_base_url", "http://stt"),
        ):
            rows = {m["id"]: m for m in catalog._mirza_models()}

        standard = rows["mirza-stt"]["pricing"]["per_minute"]
        economy = rows["mirza-stt-economy"]["pricing"]["per_minute"]
        assert economy == pytest.approx(standard / 10)


@pytest.mark.unit
class TestCatalog:
    async def test_names_are_listed_with_transcription_capability(self) -> None:
        with (
            patch.object(Settings, "soniox_api_key", "k"),
            patch.object(Settings, "free_stt_base_url", "http://stt"),
            patch.object(catalog, "_get_rows", AsyncMock(return_value=[])),
        ):
            listing = await catalog.list_models()
            data = {row["id"]: row for row in listing["data"]}

        for name in ("mirza-stt", "mirza-stt-economy"):
            assert data[name]["capabilities"] == ["transcription"]
            assert data[name]["owned_by"] == "mirza"
        assert data["mirza-stt-economy"]["supported_languages"] == ["fa", "en"]

    async def test_economy_is_hidden_without_the_engine(self) -> None:
        with (
            patch.object(Settings, "soniox_api_key", "k"),
            patch.object(Settings, "free_stt_base_url", None),
        ):
            ids = [row["id"] for row in catalog._mirza_models()]

        assert ids == ["mirza-stt"]

    async def test_filter_by_transcription_finds_the_names(self) -> None:
        with (
            patch.object(Settings, "soniox_api_key", "k"),
            patch.object(Settings, "free_stt_base_url", "http://stt"),
        ):
            rows = catalog._mirza_models()
        page = catalog.filter_models(rows, capability="transcription", provider="mirza")

        assert [r["id"] for r in page["data"]] == ["mirza-stt", "mirza-stt-economy"]


_AUDIO = b"audio-bytes"


def _sidecar_result(**fields: object) -> free_engine.SidecarResult:
    base = {
        "text": "سلام",
        "duration": 120.0,
        "words": [],
        "language": "fa",
        "model": "shenava-koochik-v1.0",
    }
    return free_engine.SidecarResult(**{**base, **fields})


@pytest.fixture
def economy_env() -> Iterator[SimpleNamespace]:
    """Patch the economy engine, probing and billing; expose the mocks."""
    env = SimpleNamespace(
        engine=AsyncMock(return_value=_sidecar_result()),
        meter=AsyncMock(),
        quota=AsyncMock(),
    )
    fake_engine = SimpleNamespace(transcribe_result=env.engine)
    with (
        patch.object(Settings, "free_stt_base_url", "http://stt"),
        patch.object(
            openai_audio, "_probe_audio_duration", AsyncMock(return_value=120.0)
        ),
        patch.object(openai_audio.finance, "check_quota_or_error", env.quota),
        patch.object(openai_audio.finance, "meter_cost", env.meter),
        patch.object(openai_audio.free_engine, "get_engine", lambda: fake_engine),
    ):
        yield env


async def _transcribe(**kwargs: object) -> dict:
    return await openai_audio.create_transcription(
        _AUDIO, filename="a.mp3", user_id="u1", **kwargs
    )


@pytest.mark.unit
class TestOpenAISyncEndpoint:
    async def test_economy_name_is_served_by_the_engine_and_metered_cheap(
        self, economy_env: SimpleNamespace
    ) -> None:
        result = await _transcribe(model="mirza-stt-economy", language="fa")

        assert result == {"text": "سلام", "model": "mirza-stt-economy"}
        meter = economy_env.meter
        assert meter.await_args.args[1] == pytest.approx(
            finance.estimate_transcribe_cost(minutes=2, provider="shenava")
        )
        assert meter.await_args.kwargs["meta_data"]["mirza_model"] == (
            "mirza-stt-economy"
        )
        assert meter.await_args.kwargs["meta_data"]["provider"] == "shenava"

    async def test_economy_checks_credit_at_the_economy_price(
        self, economy_env: SimpleNamespace
    ) -> None:
        await _transcribe(model="mirza-stt-economy")

        assert economy_env.quota.await_args.args[1] == pytest.approx(
            finance.estimate_transcribe_cost(minutes=2, provider="shenava")
        )

    async def test_other_language_goes_to_the_standard_path(
        self, economy_env: SimpleNamespace
    ) -> None:
        economy_env.engine.side_effect = free_engine.UnsupportedLanguageError("ar", 90)

        with patch.object(Settings, "soniox_api_key", "k"):
            served = await openai_audio._serve_economy(
                "mirza-stt-economy",
                _AUDIO,
                filename="a.mp3",
                user_id="u1",
                workspace_id=None,
                duration_seconds=90.0,
                language=None,
                response_format="json",
            )

        assert served is None  # the caller continues on Soniox at the standard price
        economy_env.meter.assert_not_awaited()

    async def test_other_language_without_standard_credentials_is_refused(
        self, economy_env: SimpleNamespace
    ) -> None:
        economy_env.engine.side_effect = free_engine.UnsupportedLanguageError("ar", 90)

        with (
            patch.object(Settings, "soniox_api_key", None),
            pytest.raises(Exception, match="credentials") as exc,
        ):
            await _transcribe(model="mirza-stt-economy")

        assert exc.value.status_code == 503

    async def test_standard_name_never_touches_the_economy_engine(self) -> None:
        assert (
            await openai_audio._serve_economy("mirza-stt", _AUDIO, filename="a.mp3")
            is None
        )
        assert await openai_audio._serve_economy(None, _AUDIO, filename="a.mp3") is None

    async def test_economy_without_engine_points_to_the_standard_name(self) -> None:
        with (
            patch.object(Settings, "free_stt_base_url", None),
            patch.object(
                openai_audio, "_probe_audio_duration", AsyncMock(return_value=60.0)
            ),
            pytest.raises(Exception, match="use mirza-stt") as exc,
        ):
            await _transcribe(model="mirza-stt-economy")
        assert exc.value.status_code == 503

    async def test_no_clear_speech_is_a_client_error_and_not_billed(
        self, economy_env: SimpleNamespace
    ) -> None:
        economy_env.engine.side_effect = free_engine.NoClearSpeechError(1, 120)

        with pytest.raises(Exception, match="No clear speech") as exc:
            await _transcribe(model="mirza-stt-economy")

        assert exc.value.status_code == 422
        economy_env.meter.assert_not_awaited()

    def test_standard_name_maps_to_the_existing_soniox_model(self) -> None:
        assert openai_audio._split_mirza_name("mirza-stt") == (
            "soniox/stt-async-v5",
            "mirza-stt",
        )

    def test_provider_style_ids_are_untouched(self) -> None:
        assert openai_audio._split_mirza_name("openrouter/x") == ("openrouter/x", None)
        assert openai_audio._split_mirza_name(None) == ("soniox/stt-async-v5", None)

    def test_response_reports_the_name_only_when_asked_by_name(self) -> None:
        legacy = openai_audio._transcription_response("t", "json", None, 1.0)
        named = openai_audio._transcription_response(
            "t", "json", None, 1.0, "mirza-stt"
        )

        assert legacy == {"text": "t"}
        assert named == {"text": "t", "model": "mirza-stt"}
