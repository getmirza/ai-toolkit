from __future__ import annotations

import io
import json
import wave
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from apps.openai_compat import audio, catalog, elevenlabs_live, gemini_live, images
from apps.openai_compat import routes as openai_routes
from utils.billing import finance


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "language", "expected"),
    [
        ("standard", "fa", {"model": "standard", "language": "fa"}),
        ("enhanced", "fa", {"model": "enhanced", "language": "fa"}),
        ("melia-1", "fa", {"model": "melia-1", "language": "fa"}),
    ],
)
async def test_speechmatics_uses_supported_batch_model_configuration(
    model, language, expected
):
    created = MagicMock()
    created.json.return_value = {"id": "job-1"}
    status = MagicMock()
    status.json.return_value = {"job": {"status": "done"}}
    transcript = MagicMock()
    transcript.text = "recognized words"
    client = AsyncMock()
    client.post = AsyncMock(return_value=created)
    client.get = AsyncMock(side_effect=[status, transcript])

    result = await audio._transcribe_speechmatics(
        client, model, b"audio", "audio.wav", "audio/wav", language
    )

    config = json.loads(client.post.await_args.kwargs["files"]["config"][1])
    assert config["transcription_config"] == expected
    assert result == "recognized words"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_gemini_transcription_uses_interactions_and_deletes_uploaded_audio():
    requests = []

    async def respond(request):
        requests.append(request)
        if request.url.host == "upload.example":
            return httpx.Response(
                200, json={"file": {"name": "files/temp-audio", "uri": "gs://audio"}}
            )
        if request.url.path == "/upload/v1beta/files":
            return httpx.Response(
                200, headers={"x-goog-upload-url": "https://upload.example/finalize"}
            )
        if request.url.path == "/v1beta/interactions":
            return httpx.Response(
                200,
                json={
                    "steps": [
                        {"type": "model_output", "content": [{"text": "hello there"}]}
                    ],
                    "usage": {"total_input_tokens": 12},
                },
            )
        if request.method == "DELETE":
            return httpx.Response(200, json={})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        with patch.object(audio.Settings, "gemini_api_key", "gemini-test-key"):
            text, usage = await audio._transcribe_gemini(
                client, "gemini-3.5-transcribe", b"audio", "audio/mpeg", None
            )

    assert text == "hello there"
    assert usage == {"total_input_tokens": 12}
    interaction = next(
        request for request in requests if request.url.path.endswith("interactions")
    )
    assert interaction.read()
    assert any(request.method == "DELETE" for request in requests)


@pytest.mark.unit
def test_tts_resolves_openai_voice_aliases_for_gemini_and_soniox():
    assert (
        audio._resolve_voice("alloy", "gemini", "gemini/gemini-3.8-flash-tts")
        == "Zephyr"
    )
    assert (
        audio._resolve_voice("coral", "gemini", "gemini/gemini-3.8-flash-tts") == "Kore"
    )
    assert (
        audio._resolve_voice(
            "alloy", "soniox", "soniox/tts-rt-v2", {"supported_voices": ["Adrian"]}
        )
        == "Adrian"
    )


@pytest.mark.unit
def test_catalog_maps_soniox_voice_details_to_supported_voice_ids():
    model = catalog._apply_source_metadata(
        catalog._model("soniox", "tts-rt-v2", "speech"),
        {"voices": [{"id": "Adrian"}, {"id": "Nina"}, {"description": "no id"}]},
    )

    assert model["supported_voices"] == ["Adrian", "Nina"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_audio_duration_probe_reads_uploaded_wav_duration():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(8000)
        wav.writeframes(b"\0\0" * 8000)

    duration = await audio._probe_audio_duration(buffer.getvalue(), "voice.wav")

    assert duration == pytest.approx(1.0)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_audio_duration_probe_rejects_invalid_audio():
    with pytest.raises(Exception) as exc:
        await audio._probe_audio_duration(b"not audio", "voice.wav")

    assert exc.value.status_code == 400


@pytest.mark.unit
@pytest.mark.asyncio
async def test_openrouter_image_quality_uses_supported_openrouter_value(monkeypatch):
    upstream = MagicMock()
    upstream.raise_for_status = MagicMock()
    upstream.json.return_value = {
        "data": [{"b64_json": "AQID", "media_type": "image/png"}],
        "usage": {"cost": 0.04},
    }
    client = AsyncMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=None)
    client.post = AsyncMock(return_value=upstream)
    monkeypatch.setattr(images.Settings, "openrouter_api_key", "key")
    monkeypatch.setattr(images.httpx, "AsyncClient", MagicMock(return_value=client))

    monkeypatch.setattr(
        images.catalog_api,
        "list_models",
        AsyncMock(
            return_value={
                "data": [
                    {
                        "id": "openrouter/model/image",
                        "capabilities": ["image"],
                        "supported_parameters": {
                            "aspect_ratio": {"type": "enum", "values": ["1:1"]},
                            "output_format": {"type": "enum", "values": ["png"]},
                        },
                    }
                ]
            }
        ),
    )
    monkeypatch.setattr(images.finance, "check_quota_or_error", AsyncMock())
    meter_cost = AsyncMock()
    monkeypatch.setattr(images.finance, "meter_cost", meter_cost)

    result = await images.create_generation(
        {
            "model": "openrouter/model/image",
            "prompt": "blue circle",
            "size": "512x512",
            "aspect_ratio": "1:1",
            "output_format": "png",
            "response_format": "url",
            "unsupported_option": "drop-me",
        },
        user_id="user-1",
    )

    assert result.status_code == 200
    assert client.post.await_args.args[0] == "https://openrouter.ai/api/v1/images"
    assert client.post.await_args.kwargs["json"]["quality"] == "auto"
    assert client.post.await_args.kwargs["json"]["aspect_ratio"] == "1:1"
    assert client.post.await_args.kwargs["json"]["output_format"] == "png"
    assert "unsupported_option" not in client.post.await_args.kwargs["json"]
    response_body = json.loads(result.body)
    assert response_body["data"][0]["url"] == "data:image/png;base64,AQID"
    assert "b64_json" not in response_body["data"][0]
    assert meter_cost.await_args.kwargs["meta_data"]["upstream_cost"] == pytest.approx(
        0.04
    )


@pytest.mark.unit
def test_gemini_image_size_maps_to_provider_image_configuration():
    assert images._gemini_image_config("gemini-3.1-flash-image", "2048x1024") == {
        "responseModalities": ["TEXT", "IMAGE"],
        "imageConfig": {"aspectRatio": "16:9", "imageSize": "2K"},
    }
    assert images._gemini_image_config("gemini-2.5-flash-image", "1024x1024") == {
        "responseModalities": ["TEXT", "IMAGE"],
        "imageConfig": {"aspectRatio": "1:1"},
    }


@pytest.mark.unit
@pytest.mark.asyncio
async def test_catalog_namespaces_models_and_keeps_chat_capability(monkeypatch):
    monkeypatch.setattr(
        catalog,
        "_openrouter_models",
        AsyncMock(
            return_value=[
                catalog._model("openrouter", "openai/whisper-1", "transcription"),
                catalog._model("openrouter", "openai/tts-1", "speech"),
            ]
        ),
    )
    monkeypatch.setattr(
        catalog,
        "_openai_models",
        AsyncMock(
            return_value=[
                catalog._model("openai", "whisper-1", "transcription"),
            ]
        ),
    )
    monkeypatch.setattr(catalog, "_gemini_models", AsyncMock(return_value=[]))
    monkeypatch.setattr(catalog, "_soniox_models", AsyncMock(return_value=[]))
    monkeypatch.setattr(catalog, "_elevenlabs_models", AsyncMock(return_value=[]))
    monkeypatch.setattr(catalog, "_xai_models", AsyncMock(return_value=[]))
    monkeypatch.setattr(catalog.Settings, "openai_compat_models", "")
    monkeypatch.setattr(catalog.Settings, "default_model", "openai/gpt-5.6-luna")
    monkeypatch.setattr(catalog.Settings, "speechmatics_api_key", None)
    monkeypatch.setattr(catalog.Settings, "openai_compat_replicate_image_models", "")
    monkeypatch.setattr(catalog.Settings, "openai_compat_fal_image_models", "")

    response = await catalog.list_models()
    rows = {row["id"]: row for row in response["data"]}

    assert rows["openrouter/openai/whisper-1"]["capabilities"] == ["transcription"]
    assert rows["openai/whisper-1"]["capabilities"] == ["transcription"]
    assert rows["openrouter/openai/tts-1"]["capabilities"] == ["speech"]
    assert rows["openai/gpt-5.6-luna"]["capabilities"] == ["chat"]
    assert rows["openrouter/openai/whisper-1"]["input_modalities"] == ["audio"]
    assert rows["openrouter/openai/whisper-1"]["output_modalities"] == ["text"]
    assert rows["openrouter/openai/whisper-1"]["transports"] == ["rest", "websocket"]
    assert rows["openrouter/openai/whisper-1"]["websocket_protocols"] == [
        "request.create",
    ]
    assert catalog._model("openai", "whisper-1", "transcription")[
        "websocket_protocols"
    ] == ["request.create"]
    assert rows["openai/gpt-5.6-luna"]["endpoints"] == ["/openai/v1/chat/completions"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_speechmatics_catalog_uses_callable_batch_model_ids(monkeypatch):
    for provider in (
        "_openrouter_models",
        "_openai_models",
        "_groq_models",
        "_gemini_models",
        "_soniox_models",
        "_elevenlabs_models",
        "_xai_models",
    ):
        monkeypatch.setattr(catalog, provider, AsyncMock(return_value=[]))
    monkeypatch.setattr(catalog.Settings, "speechmatics_api_key", "credential")
    monkeypatch.setattr(catalog.Settings, "openai_compat_models", "")
    monkeypatch.setattr(catalog.Settings, "default_model", "openai/chat")

    response = await catalog.list_models()
    rows = {row["id"]: row for row in response["data"]}

    assert {model_id for model_id in rows if model_id.startswith("speechmatics/")} == {
        "speechmatics/standard",
        "speechmatics/enhanced",
        "speechmatics/melia-1",
    }
    melia = rows["speechmatics/melia-1"]
    assert "language" in melia["request_fields"]
    assert melia["language_mode"] == "hint"
    assert melia["supports_streaming"] is False


@pytest.mark.unit
@pytest.mark.asyncio
async def test_elevenlabs_catalog_exposes_verified_realtime_transcription(monkeypatch):
    monkeypatch.setattr(catalog.Settings, "elevenlabs_api_key", "credential")
    monkeypatch.setattr(
        catalog,
        "_get_rows",
        AsyncMock(
            side_effect=[
                [{"model_id": "eleven_multilingual_v2", "can_do_text_to_speech": True}],
                [{"voice_id": "account-voice", "is_owner": True}],
            ]
        ),
    )

    rows = await catalog._elevenlabs_models()
    model = next(row for row in rows if row["id"] == "elevenlabs/scribe_v2_realtime")

    assert model["capabilities"] == ["transcription"]
    assert model["transports"] == ["realtime"]
    assert model["endpoints"] == ["/openai/v1/realtime"]
    assert model["realtime_protocols"] == ["elevenlabs.realtime.transcription"]
    speech = next(
        row for row in rows if row["id"] == "elevenlabs/eleven_multilingual_v2"
    )
    assert speech["supported_voices"] == ["account-voice"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_elevenlabs_catalog_hides_tts_without_account_voice(monkeypatch):
    monkeypatch.setattr(catalog.Settings, "elevenlabs_api_key", "credential")
    monkeypatch.setattr(
        catalog,
        "_get_rows",
        AsyncMock(
            side_effect=[
                [{"model_id": "eleven_multilingual_v2", "can_do_text_to_speech": True}],
                [{"voice_id": "public-voice", "is_owner": False}],
            ]
        ),
    )

    rows = await catalog._elevenlabs_models()

    assert "elevenlabs/eleven_multilingual_v2" not in {row["id"] for row in rows}
    assert "elevenlabs/scribe_v2_realtime" in {row["id"] for row in rows}


@pytest.mark.unit
def test_elevenlabs_realtime_parses_openai_pcm_session():
    rate, language = elevenlabs_live._config({
        "type": "session.update",
        "session": {
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": 16000},
                    "transcription": {"language": "fa"},
                }
            }
        },
    })

    assert (rate, language) == (16000, "fa")


@pytest.mark.unit
def test_gemini_live_maps_openai_voice_to_supported_provider_voice():
    assert gemini_live._provider_voice("alloy") == "Zephyr"
    assert gemini_live._provider_voice("Kore") == "Kore"
    assert gemini_live._provider_voice("unsupported") is None


@pytest.mark.unit
def test_gemini_live_requires_provider_pcm_rates_and_maps_audio_output():
    config, sample_rate, error = gemini_live._setup_config(
        {
            "type": "session.update",
            "session": {
                "audio": {
                    "input": {"format": {"type": "audio/pcm", "rate": 16000}},
                    "output": {
                        "format": {"type": "audio/pcm", "rate": 24000},
                        "voice": "alloy",
                    },
                }
            },
        },
        "gemini-3.8-live",
        False,
    )

    assert error is None
    assert sample_rate == 16000
    assert config is not None
    assert (
        config["generationConfig"]["speechConfig"]["voiceConfig"][
            "prebuiltVoiceConfig"
        ]["voiceName"]
        == "Zephyr"
    )
    bad_config, _, error = gemini_live._setup_config(
        {
            "type": "session.update",
            "session": {
                "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000}}}
            },
        },
        "gemini-3.8-live",
        False,
    )
    assert bad_config is None
    assert error == "Gemini Live requires 16 kHz PCM input"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_soniox_realtime_tts_model_advertises_native_transport(monkeypatch):
    monkeypatch.setattr(catalog.Settings, "soniox_api_key", "key")
    monkeypatch.setattr(
        catalog,
        "_get_rows",
        AsyncMock(side_effect=[[], [{"id": "tts-rt-v2"}]]),
    )

    rows = await catalog._soniox_models()

    assert len(rows) == 1
    assert rows[0]["transports"] == ["rest", "websocket", "realtime"]
    assert "/openai/v1/realtime" in rows[0]["endpoints"]
    assert rows[0]["realtime_protocols"] == ["openai.realtime.speech"]


@pytest.mark.unit
def test_soniox_realtime_transcription_config_uses_mono_pcm():
    from apps.openai_compat.websocket import _soniox_realtime_config

    config = _soniox_realtime_config(
        {
            "type": "session.update",
            "session": {
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": 16000},
                        "transcription": {"language": "fa"},
                    }
                }
            },
        },
        "provider-key",
        "user-1",
    )

    assert config is not None
    assert config["model"] == "stt-rt-v5"
    assert config["audio_format"] == "pcm_s16le"
    assert config["num_channels"] == 1
    assert config["sample_rate"] == 16000
    assert config["language_hints"] == ["fa"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_openrouter_catalog_preserves_model_components(monkeypatch):
    monkeypatch.setattr(catalog.Settings, "openrouter_api_key", "key")
    monkeypatch.setattr(
        catalog,
        "_get_rows",
        AsyncMock(
            side_effect=[
                [
                    {
                        "id": "deepgram/flux-tts:free",
                        "name": "Flux TTS",
                        "architecture": {
                            "input_modalities": ["text"],
                            "output_modalities": ["speech"],
                        },
                        "supported_voices": ["flux-alexis-en", "flux-bree-en"],
                        "default_parameters": {"voice": "flux-alexis-en"},
                        "pricing": {"prompt": "0", "completion": "0"},
                        "supported_parameters": ["voice"],
                        "description": "Low latency English TTS",
                        "supports_streaming": True,
                    }
                ],
                [],
                [
                    {
                        "id": "black-forest-labs/flux.2-klein-4b",
                        "name": "Flux Klein",
                        "architecture": {
                            "input_modalities": ["text", "image"],
                            "output_modalities": ["image"],
                        },
                        "supported_parameters": {"aspect_ratio": {"type": "enum"}},
                        "description": "Fast image model",
                    }
                ],
                [
                    {
                        "provider_name": "Black Forest Labs",
                        "provider_slug": "black-forest-labs",
                        "provider_tag": "black-forest-labs",
                        "supported_parameters": {
                            "aspect_ratio": {"type": "enum", "values": ["1:1"]}
                        },
                        "allowed_passthrough_parameters": ["steps"],
                        "supports_streaming": False,
                        "pricing": [
                            {
                                "billable": "output_image",
                                "unit": "image",
                                "cost_usd": 0.025,
                            }
                        ],
                    }
                ],
            ]
        ),
    )

    rows = await catalog._openrouter_models()
    by_id = {row["id"]: row for row in rows}

    assert by_id["openrouter/deepgram/flux-tts:free"]["supported_voices"] == [
        "flux-alexis-en",
        "flux-bree-en",
    ]
    assert by_id["openrouter/deepgram/flux-tts:free"]["pricing"] == {
        "prompt": "0",
        "completion": "0",
    }
    image = by_id["openrouter/black-forest-labs/flux.2-klein-4b"]
    assert image["input_modalities"] == ["text", "image"]
    assert image["supported_parameters"] == {"aspect_ratio": {"type": "enum"}}
    assert "aspect_ratio" in image["request_fields"]
    assert image["provider_endpoints"][0]["provider_slug"] == "black-forest-labs"
    assert image["provider_endpoints"][0]["pricing"][0]["cost_usd"] == pytest.approx(
        0.025
    )


@pytest.mark.unit
def test_filter_models_by_capability_provider_search_and_cursor():
    models = [
        catalog._model("openai", "whisper-1", "transcription"),
        catalog._model("openrouter", "openai/whisper-1", "transcription"),
        catalog._model("elevenlabs", "eleven_turbo_v2_5", "speech"),
        catalog._model("fal", "fal-ai/flux", "image", editable=True),
    ]

    speech_page = catalog.filter_models(
        models, capability="speech", provider="elevenlabs"
    )
    assert [row["id"] for row in speech_page["data"]] == [
        "elevenlabs/eleven_turbo_v2_5"
    ]
    assert speech_page["has_more"] is False

    image_page = catalog.filter_models(
        models, capability="image_edit", search="flux", limit=1
    )
    assert [row["id"] for row in image_page["data"]] == ["fal/fal-ai/flux"]
    assert image_page["data"][0]["input_modalities"] == ["text", "image"]
    assert "image" in image_page["data"][0]["request_fields"]
    assert "mask" in image_page["data"][0]["request_fields"]

    transcription_page = catalog.filter_models(
        models, capability="transcription", limit=1
    )
    realtime_model = catalog._model("openai", "gpt-live-transcribe", "transcription")
    realtime_models = catalog.filter_models([realtime_model], transport="realtime")
    websocket_models = catalog.filter_models(models, transport="websocket")
    rest_models = catalog.filter_models(models, transport="rest")
    next_page = catalog.filter_models(
        models,
        capability="transcription",
        after=transcription_page["last_id"],
        limit=1,
    )
    assert transcription_page["has_more"] is True
    assert [row["id"] for row in next_page["data"]] == ["openrouter/openai/whisper-1"]
    assert len(websocket_models["data"]) == 4
    assert len(rest_models["data"]) == 4
    assert [row["id"] for row in realtime_models["data"]] == [
        "openai/gpt-live-transcribe"
    ]


@pytest.mark.unit
def test_models_endpoint_filters_models_and_returns_component_metadata():
    app = FastAPI()
    app.include_router(openai_routes.router)
    app.dependency_overrides[openai_routes.auth] = lambda: SimpleNamespace(
        user_id="user-1"
    )
    rows = [
        catalog._model("openrouter", "openai/tts-1", "speech"),
        catalog._model("openrouter", "black-forest-labs/flux", "image"),
    ]
    with (
        patch.object(
            openai_routes.catalog_api,
            "list_models",
            AsyncMock(return_value={"object": "list", "data": rows}),
        ),
        TestClient(app) as client,
    ):
        response = client.get(
            "/openai/v1/models?capability=image&provider=openrouter&search=flux&transport=websocket"
        )

    assert response.status_code == 200
    body = response.json()
    assert [row["id"] for row in body["data"]] == ["openrouter/black-forest-labs/flux"]
    assert body["data"][0]["endpoints"] == ["/openai/v1/images/generations"]
    assert body["data"][0]["request_fields"] == [
        "prompt",
        "model",
        "n",
        "size",
        "quality",
    ]
    assert body["data"][0]["transports"] == ["rest", "websocket"]
    assert body["data"][0]["websocket_path"] == "/openai/v1/ws"
    assert body["data"][0]["websocket_protocols"] == ["request.create"]
    assert body["data"][0]["websocket_modes"] == ["request_response"]
    assert body["has_more"] is False


@pytest.mark.unit
@pytest.mark.asyncio
async def test_catalog_returns_stale_provider_rows_when_refresh_fails(monkeypatch):
    stale_rows = [{"id": "cached/model"}]
    monkeypatch.setitem(catalog._RAW_CACHE, "test-provider", (0.0, stale_rows))
    monkeypatch.setattr(
        catalog.httpx,
        "AsyncClient",
        MagicMock(side_effect=httpx.ConnectError("offline")),
    )

    rows = await catalog._get_rows(
        "test-provider", "https://catalog.example/models", headers={}
    )

    assert rows == stale_rows


@pytest.mark.unit
@pytest.mark.asyncio
async def test_catalog_hides_configured_image_models_without_provider_credentials(
    monkeypatch,
):
    for provider in (
        "_openrouter_models",
        "_openai_models",
        "_groq_models",
        "_gemini_models",
        "_soniox_models",
        "_elevenlabs_models",
        "_xai_models",
    ):
        monkeypatch.setattr(catalog, provider, AsyncMock(return_value=[]))
    monkeypatch.setattr(catalog.Settings, "openai_compat_models", "")
    monkeypatch.setattr(catalog.Settings, "default_model", "openai/gpt-5.6-luna")
    monkeypatch.setattr(catalog.Settings, "speechmatics_api_key", None)
    monkeypatch.setattr(catalog.Settings, "replicate_api_key", None)
    monkeypatch.setattr(catalog.Settings, "fal_api_key", None)
    monkeypatch.setattr(
        catalog.Settings, "openai_compat_replicate_image_models", "owner/model"
    )
    monkeypatch.setattr(
        catalog.Settings, "openai_compat_fal_image_models", "owner/model"
    )

    response = await catalog.list_models()
    model_ids = {row["id"] for row in response["data"]}

    assert "replicate/owner/model" not in model_ids
    assert "fal/owner/model" not in model_ids


@pytest.mark.unit
@pytest.mark.asyncio
async def test_catalog_exposes_configured_image_models_with_provider_credentials(
    monkeypatch,
):
    for provider in (
        "_openrouter_models",
        "_openai_models",
        "_groq_models",
        "_gemini_models",
        "_soniox_models",
        "_elevenlabs_models",
        "_xai_models",
    ):
        monkeypatch.setattr(catalog, provider, AsyncMock(return_value=[]))
    monkeypatch.setattr(catalog.Settings, "openai_compat_models", "")
    monkeypatch.setattr(catalog.Settings, "default_model", "openai/gpt-5.6-luna")
    monkeypatch.setattr(catalog.Settings, "speechmatics_api_key", None)
    monkeypatch.setattr(catalog.Settings, "replicate_api_key", "replicate-key")
    monkeypatch.setattr(catalog.Settings, "fal_api_key", "fal-key")
    monkeypatch.setattr(
        catalog.Settings, "openai_compat_replicate_image_models", "owner/model"
    )
    monkeypatch.setattr(
        catalog.Settings, "openai_compat_fal_image_models", "owner/model"
    )

    response = await catalog.list_models()
    model_ids = {row["id"] for row in response["data"]}

    assert "replicate/owner/model" in model_ids
    assert "fal/owner/model" in model_ids


@pytest.mark.unit
@pytest.mark.asyncio
async def test_groq_catalog_exposes_benchmark_transcription_models(monkeypatch):
    monkeypatch.setattr(catalog.Settings, "groq_api_key", "key")
    monkeypatch.setattr(
        catalog,
        "_get_rows",
        AsyncMock(
            return_value=[
                {"id": "whisper-large-v3"},
                {"id": "whisper-large-v3-turbo"},
                {"id": "distil-whisper-large-v3-en"},
            ]
        ),
    )

    rows = await catalog._groq_models()

    assert [row["id"] for row in rows] == [
        "groq/whisper-large-v3",
        "groq/whisper-large-v3-turbo",
    ]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_gemini_catalog_sends_api_key_in_header(monkeypatch):
    get_rows = AsyncMock(return_value=[])
    monkeypatch.setattr(catalog.Settings, "gemini_api_key", "private-key")
    monkeypatch.setattr(catalog, "_get_rows", get_rows)

    await catalog._gemini_models()

    assert get_rows.await_args.kwargs["headers"] == {"x-goog-api-key": "private-key"}
    assert "params" not in get_rows.await_args.kwargs


@pytest.mark.unit
@pytest.mark.asyncio
async def test_gemini_image_catalog_requires_explicit_quota_allowlist(monkeypatch):
    monkeypatch.setattr(catalog.Settings, "gemini_api_key", "private-key")
    monkeypatch.setattr(catalog.Settings, "gemini_image_models", "")
    monkeypatch.setattr(
        catalog,
        "_get_rows",
        AsyncMock(
            return_value=[
                {"name": "models/gemini-3.1-flash-image"},
                {"name": "models/gemini-3.1-flash-tts-preview"},
                {"name": "models/gemini-3.5-transcribe"},
            ]
        ),
    )

    hidden_rows = await catalog._gemini_models()
    assert "gemini/gemini-3.1-flash-image" not in {row["id"] for row in hidden_rows}

    monkeypatch.setattr(
        catalog.Settings, "gemini_image_models", "gemini-3.1-flash-image"
    )
    rows = await catalog._gemini_models()

    assert {row["id"] for row in rows} == {
        "gemini/gemini-3.1-flash-image",
        "gemini/gemini-3.1-flash-tts-preview",
        "gemini/gemini-3.5-transcribe",
    }


@pytest.mark.unit
@pytest.mark.asyncio
async def test_openai_catalog_lists_native_realtime_and_hides_tool_only_models(
    monkeypatch,
):
    monkeypatch.setattr(catalog.Settings, "openai_direct_api_key", "key")
    monkeypatch.setattr(
        catalog,
        "_get_rows",
        AsyncMock(
            return_value=[
                {"id": "whisper-1"},
                {"id": "gpt-realtime-whisper"},
                {"id": "gpt-live-transcribe"},
                {"id": "gpt-transcribe"},
                {"id": "gpt-realtime-2.1"},
                {"id": "gpt-live-1"},
                {"id": "gpt-image-2"},
                {"id": "chatgpt-image-latest"},
            ]
        ),
    )

    rows = await catalog._openai_models()

    assert [(row["id"], row["capabilities"]) for row in rows] == [
        ("openai/whisper-1", ["transcription"]),
        ("openai/gpt-realtime-whisper", ["transcription"]),
        ("openai/gpt-live-transcribe", ["transcription"]),
        ("openai/gpt-transcribe", ["transcription"]),
        ("openai/gpt-realtime-2.1", ["transcription", "speech"]),
        ("openai/gpt-live-1", ["transcription", "speech"]),
        ("openai/gpt-image-2", ["image", "image_edit"]),
    ]
    realtime = rows[1]
    assert realtime["transports"] == ["realtime"]
    assert realtime["endpoints"] == ["/openai/v1/realtime"]
    assert realtime["realtime_protocols"] == ["openai.realtime.transcription"]
    assert realtime["websocket_path"] is None
    realtime_rest_model = rows[3]
    assert realtime_rest_model["transports"] == ["rest", "websocket", "realtime"]
    session_model = rows[4]
    assert session_model["transports"] == ["realtime"]
    assert session_model["realtime_protocols"] == ["openai.realtime.session"]
    live_model = rows[5]
    assert live_model["realtime_protocols"] == ["openai.live.session"]


@pytest.mark.unit
def test_transcription_cost_uses_model_override(monkeypatch):
    monkeypatch.setattr(
        finance,
        "pricing_config",
        lambda: {
            "transcribe": {
                "markup": 1.2,
                "providers": {
                    "groq": {
                        "per_minute": 0.5,
                        "models": {"whisper-large-v3": {"per_minute": 0.2}},
                    }
                },
            }
        },
    )

    amount = finance.estimate_transcribe_cost(
        minutes=3, provider="groq", model="whisper-large-v3"
    )

    assert amount == pytest.approx(0.72)


@pytest.mark.unit
def test_speech_cost_uses_model_override(monkeypatch):
    monkeypatch.setattr(
        finance,
        "pricing_config",
        lambda: {
            "speech": {
                "markup": 1.2,
                "providers": {
                    "elevenlabs": {
                        "per_1k_chars": 2.0,
                        "models": {"eleven_multilingual_v2": {"per_1k_chars": 1.5}},
                    }
                },
            }
        },
    )

    amount = finance.estimate_speech_cost(
        chars=1000,
        provider="elevenlabs",
        model="eleven_multilingual_v2",
    )

    assert amount == pytest.approx(1.8)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_openrouter_transcription_uses_selected_model_and_text_response():
    upstream = MagicMock()
    upstream.raise_for_status = MagicMock()
    upstream.json.return_value = {"text": "ترجمه"}
    client = AsyncMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=None)
    client.post = AsyncMock(return_value=upstream)
    quota = AsyncMock()
    meter = AsyncMock()

    with (
        patch.object(audio.Settings, "openrouter_api_key", "secret"),
        patch.object(
            audio.catalog_api,
            "list_models",
            AsyncMock(
                return_value={
                    "data": [
                        {
                            "id": "openrouter/google/gemini-3.5-transcribe",
                            "capabilities": ["transcription"],
                        }
                    ]
                }
            ),
        ),
        patch.object(audio, "_probe_audio_duration", AsyncMock(return_value=12.0)),
        patch.object(audio.finance, "check_quota_or_error", quota),
        patch.object(audio.finance, "meter_cost", meter),
        patch.object(audio.httpx, "AsyncClient", return_value=client),
    ):
        result = await audio.create_transcription(
            b"audio",
            filename="voice.wav",
            user_id="user",
            model="openrouter/google/gemini-3.5-transcribe",
            response_format="text",
        )

    assert result == {"text": "ترجمه"}
    args, kwargs = client.post.await_args
    assert args == ("https://openrouter.ai/api/v1/audio/transcriptions",)
    assert kwargs["data"]["model"] == "google/gemini-3.5-transcribe"
    assert kwargs["files"]["file"][1] == b"audio"
    assert quota.await_args.args[1] == pytest.approx(0.24)
    assert meter.await_args.args[1] == pytest.approx(0.24)
    assert meter.await_args.kwargs["meta_data"][
        "audio_duration_seconds"
    ] == pytest.approx(12.0)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_groq_transcription_uses_selected_benchmark_model():
    upstream = MagicMock()
    upstream.raise_for_status = MagicMock()
    upstream.json.return_value = {"text": "متن"}
    client = AsyncMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=None)
    client.post = AsyncMock(return_value=upstream)

    with (
        patch.object(audio.Settings, "groq_api_key", "key"),
        patch.object(
            audio.catalog_api,
            "list_models",
            AsyncMock(
                return_value={
                    "data": [
                        {
                            "id": "groq/whisper-large-v3-turbo",
                            "capabilities": ["transcription"],
                        }
                    ]
                }
            ),
        ),
        patch.object(audio, "_probe_audio_duration", AsyncMock(return_value=10.0)),
        patch.object(audio.finance, "check_quota_or_error", AsyncMock()),
        patch.object(audio.finance, "meter_cost", AsyncMock()),
        patch.object(audio.httpx, "AsyncClient", return_value=client),
    ):
        result = await audio.create_transcription(
            b"audio",
            filename="voice.wav",
            user_id="user",
            model="groq/whisper-large-v3-turbo",
            language="fa",
        )

    assert result == {"text": "متن"}
    args, kwargs = client.post.await_args
    assert args == ("https://api.groq.com/openai/v1/audio/transcriptions",)
    assert kwargs["data"]["model"] == "whisper-large-v3-turbo"
    assert kwargs["data"]["language"] == "fa"


@pytest.mark.unit
def test_default_tts_model_resolves_legacy_google_prefix(monkeypatch):
    monkeypatch.setattr(
        audio.Settings,
        "default_tts_model",
        "google/gemini-3.1-flash-tts-preview",
    )
    models = {
        "data": [
            {
                "id": "openrouter/bytedance-seed/seed-audio-1-0",
                "capabilities": ["speech"],
            },
            {
                "id": "gemini/gemini-3.1-flash-tts-preview",
                "capabilities": ["speech"],
            },
        ]
    }

    model = audio._resolve_speech_model(None, models)

    assert model == "gemini/gemini-3.1-flash-tts-preview"


@pytest.mark.unit
def test_openrouter_deepgram_models_resolve_provider_voices():
    assert (
        audio._resolve_voice(
            None,
            "openrouter",
            "openrouter/deepgram/flux-tts:free",
            {
                "supported_voices": ["flux-alexis-en", "flux-bree-en"],
                "default_parameters": {"voice": "flux-bree-en"},
            },
        )
        == "flux-bree-en"
    )
    assert (
        audio._resolve_voice(
            None,
            "openrouter",
            "openrouter/deepgram/aura-2",
            {"supported_voices": ["aura-2-thalia-en"]},
        )
        == "aura-2-thalia-en"
    )


@pytest.mark.unit
def test_tts_forwards_only_model_supported_openrouter_parameters():
    assert audio._supported_parameters(
        {
            "speed": 1.2,
            "input": "hello",
            "model": "openrouter/model",
            "voice": "alloy",
            "unknown": True,
        },
        {"supported_parameters": ["speed", "voice"]},
    ) == {"speed": 1.2}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_unknown_transcription_model_is_rejected_before_quota_check():
    quota = AsyncMock()
    with (
        patch.object(audio.Settings, "openrouter_api_key", "secret"),
        patch.object(
            audio.catalog_api, "list_models", AsyncMock(return_value={"data": []})
        ),
        patch.object(audio.finance, "check_quota_or_error", quota),
        pytest.raises(Exception) as exc,
    ):
        await audio.create_transcription(
            b"audio",
            filename="voice.wav",
            user_id="user",
            model="openrouter/provider/unknown-stt",
        )

    assert exc.value.status_code == 400
    quota.assert_not_awaited()


def _routes_app() -> FastAPI:
    from fastapi_mongo_base.core.exceptions import BaseHTTPException
    from fastapi_mongo_base.errors.handlers import base_http_exception_handler

    app = FastAPI()
    app.add_exception_handler(BaseHTTPException, base_http_exception_handler)
    app.include_router(openai_routes.router)
    app.dependency_overrides[openai_routes.auth] = lambda: SimpleNamespace(
        user_id="user-1"
    )
    return app


@pytest.mark.unit
@pytest.mark.parametrize("field", ["image", "image[]", "file"])
def test_image_edits_route_accepts_openai_sdk_image_field(field):
    # The OpenAI SDK uploads the source image as `image` (or `image[]` for lists).
    create_edit = AsyncMock(return_value={"data": []})
    with (
        patch.object(openai_routes.images_api, "create_edit", create_edit),
        TestClient(_routes_app()) as client,
    ):
        response = client.post(
            "/openai/v1/images/edits",
            data={"prompt": "make it blue", "model": "openai/gpt-image-1-mini"},
            files={field: ("in.png", b"png-bytes", "image/png")},
        )

    assert response.status_code == 200, response.text
    assert create_edit.await_args.kwargs["image_bytes"] == b"png-bytes"
    assert create_edit.await_args.args[0]["model"] == "openai/gpt-image-1-mini"


@pytest.mark.unit
def test_image_edits_route_requires_image_with_openai_error():
    with TestClient(_routes_app()) as client:
        response = client.post(
            "/openai/v1/images/edits",
            data={"prompt": "make it blue", "model": "openai/gpt-image-1-mini"},
        )

    assert response.status_code == 400
    assert response.json()["error"]["param"] == "image"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("asked", "forwarded"),
    [("none", "none"), ("low", "low"), ("huge", None), (None, None)],
)
def test_chat_route_forwards_a_known_reasoning_effort(asked, forwarded):
    # A thinking model takes seconds longer; a caller may turn that off.
    reply = AsyncMock(return_value={"choices": []})
    body = {"model": "mirza-chat", "messages": [{"role": "user", "content": "hi"}]}
    if asked:
        body["reasoning_effort"] = asked
    with (
        patch.object(openai_routes.services, "handle_non_stream_chat", reply),
        TestClient(_routes_app()) as client,
    ):
        response = client.post("/openai/v1/chat/completions", json=body)

    assert response.status_code == 200, response.text
    assert reply.await_args.args[0].get("reasoning_effort") == forwarded


@pytest.mark.unit
def test_openai_errors_include_openai_error_object():
    error = openai_routes.services.openai_error(
        400, "invalid_request_error", "Unknown or unavailable speech model"
    )

    assert error.data["error"] == {
        "message": "Unknown or unavailable speech model",
        "type": "invalid_request_error",
        "param": None,
        "code": "invalid_request_error",
    }


@pytest.mark.unit
@pytest.mark.asyncio
async def test_speechmatics_without_language_uses_auto_detection():
    created = MagicMock()
    created.json.return_value = {"id": "job-1"}
    status = MagicMock()
    status.json.return_value = {"job": {"status": "done"}}
    transcript = MagicMock()
    transcript.text = "hello"
    client = AsyncMock()
    client.post = AsyncMock(return_value=created)
    client.get = AsyncMock(side_effect=[status, transcript])

    await audio._transcribe_speechmatics(
        client, "standard", b"audio", "audio.wav", "audio/wav", None
    )

    config = json.loads(client.post.await_args.kwargs["files"]["config"][1])
    assert config["transcription_config"]["language"] == "auto"


@pytest.mark.unit
def test_image_edits_route_passes_quality_and_omitted_response_format():
    create_edit = AsyncMock(return_value={"data": []})
    with (
        patch.object(openai_routes.images_api, "create_edit", create_edit),
        TestClient(_routes_app()) as client,
    ):
        response = client.post(
            "/openai/v1/images/edits",
            data={
                "prompt": "make it blue",
                "model": "openai/gpt-image-1-mini",
                "quality": "medium",
            },
            files={"image": ("in.png", b"png-bytes", "image/png")},
        )

    assert response.status_code == 200, response.text
    body = create_edit.await_args.args[0]
    assert body["quality"] == "medium"
    assert "response_format" not in body


@pytest.mark.unit
@pytest.mark.asyncio
async def test_realtime_only_transcription_model_is_rejected_on_file_endpoint():
    # GlitchTip AI-TOOLKIT-2N: a client sent soniox/stt-rt-v5 to
    # /audio/transcriptions. The catalog lists it only for /openai/v1/realtime,
    # but it passed the check, Soniox refused it, and the client got a 500.
    realtime_row = catalog._model("soniox", "stt-rt-v5", "transcription")
    assert "/openai/v1/audio/transcriptions" not in realtime_row["endpoints"]
    quota = AsyncMock()
    with (
        patch.object(audio.Settings, "soniox_api_key", "secret"),
        patch.object(
            audio.catalog_api,
            "list_models",
            AsyncMock(return_value={"data": [realtime_row]}),
        ),
        patch.object(audio.finance, "check_quota_or_error", quota),
        pytest.raises(Exception) as exc,
    ):
        await audio.create_transcription(
            b"audio",
            filename="voice.wav",
            user_id="user",
            model="soniox/stt-rt-v5",
        )

    assert exc.value.status_code == 400
    assert "/openai/v1/realtime" in str(exc.value.detail)
    quota.assert_not_awaited()
