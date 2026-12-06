"""Keyboard quality telemetry: POST /dictation/quality and the Rybbit forwarder."""

import json
import logging
import uuid
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from usso.exceptions import USSOException
from usso.integrations.fastapi import usso_exception_handler

from apps.dictation import quality, routes
from server.config import Settings

pytestmark = pytest.mark.unit

# Contract "Schema v1": the only keys the backend may accept.
CONTRACT_TYPING_KEYS = {
    "schema", "id", "kind", "platform", "keyboard", "app_version", "window_ms",
    "typed_chars", "deleted_chars", "active_ms", "long_pauses", "swipe_chars",
    "paste_chars", "voice_chars", "rewrites", "rewrites_same_word",
    "rewrites_same_word_known", "swipe_supported", "swipe_attempts",
    "swipe_inserted", "swipe_accepted", "swipe_corrected", "swipe_deleted",
    "swipe_unknown",
}  # fmt: skip
CONTRACT_VOICE_KEYS = {
    "schema", "id", "kind", "platform", "keyboard", "app_version", "window_ms",
    "turn", "stages", "change_pct_bucket", "result_ms",
}  # fmt: skip
FORBIDDEN_KEYS = [
    "text", "word", "app", "package", "user_id", "hash", "ip_address",
    "device_id", "clipboard", "key_codes", "swipe_path", "result_text",
]  # fmt: skip


def typing_item(**over: object) -> dict:
    item = {
        "schema": 1,
        "id": str(uuid.uuid4()),
        "kind": "typing",
        "platform": "android",
        "keyboard": "full",
        "app_version": "1.4.2",
        "window_ms": 60000,
        "typed_chars": 40,
        "deleted_chars": 3,
        "active_ms": 9000,
        "long_pauses": 1,
        "swipe_chars": 5,
        "paste_chars": 0,
        "voice_chars": 0,
        "rewrites": 1,
        "rewrites_same_word": 0,
        "rewrites_same_word_known": False,
        "swipe_supported": True,
        "swipe_attempts": 2,
        "swipe_inserted": 2,
        "swipe_accepted": 1,
        "swipe_corrected": 1,
        "swipe_deleted": 0,
        "swipe_unknown": 0,
    }
    item.update(over)
    return item


def voice_item(**over: object) -> dict:
    item = {
        "schema": 1,
        "id": str(uuid.uuid4()),
        "kind": "voice",
        "platform": "android",
        "keyboard": "full",
        "app_version": "1.4.2",
        "window_ms": 12000,
        "turn": str(uuid.uuid4()),
        "stages": ["start", "result", "edit_enter", "back_to_typing", "insert_edited"],
        "change_pct_bucket": "11-30",
        "result_ms": 900,
    }
    item.update(over)
    return item


@pytest.fixture(autouse=True)
async def _isolated(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(Settings, "quality_telemetry_enabled", True)
    monkeypatch.setattr(Settings, "rybbit_url", "https://rybbit.test")
    monkeypatch.setattr(Settings, "rybbit_api_key", "rk-test-key")
    monkeypatch.setattr(Settings, "rybbit_quality_site_id", "site-test")
    monkeypatch.setattr(quality, "DEDUPE", quality.Dedupe())
    monkeypatch.setattr(quality, "RATE_LIMITER", quality.RateLimiter())
    monkeypatch.setattr(quality, "FORWARDER", quality.Forwarder())
    monkeypatch.setattr(quality, "TRANSPORT", None)
    yield
    await quality.FORWARDER.aclose()


@pytest.fixture
def rybbit(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Capture every outbound Rybbit request with a fake transport."""
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append({
            "url": str(request.url),
            "auth": request.headers.get("authorization"),
            "json": json.loads(request.content),
        })
        return httpx.Response(200, json={})

    monkeypatch.setattr(quality, "TRANSPORT", httpx.MockTransport(handler))
    return sent


def _app(uid: str | None) -> FastAPI:
    app = FastAPI()
    app.add_exception_handler(USSOException, usso_exception_handler)
    app.include_router(routes.router)
    if uid is not None:
        app.dependency_overrides[routes.auth] = lambda: SimpleNamespace(uid=uid)
    return app


@pytest.fixture
async def client():
    transport = httpx.ASGITransport(app=_app("user-1"))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.fixture
async def anonymous_client():
    transport = httpx.ASGITransport(app=_app(None))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


def _post(client: httpx.AsyncClient, items: list) -> httpx.Response:
    return client.post("/dictation/quality", json={"items": items})


async def test_valid_typing_and_voice_batch_is_accepted_and_counted(
    client, rybbit
) -> None:
    typed_before = quality.TYPED_CHARS.value(
        platform="android", app_version="1.4.2", keyboard="full"
    )
    response = await _post(client, [typing_item(), voice_item()])
    assert response.status_code == 204, response.text
    await quality.FORWARDER.flush()

    assert (
        quality.TYPED_CHARS.value(
            platform="android", app_version="1.4.2", keyboard="full"
        )
        == typed_before + 40
    )
    stage_count = quality.VOICE_STAGES.value(
        platform="android", app_version="1.4.2", keyboard="full", stage="insert_edited"
    )
    assert stage_count >= 1
    names = sorted(r["json"]["event_name"] for r in rybbit)
    assert names == sorted(
        ["typing_summary"]
        + [
            f"voice_{s}"
            for s in (
                "start",
                "result",
                "edit_enter",
                "back_to_typing",
                "insert_edited",
            )
        ]
    )


async def test_voice_only_turn_maps_stage_events_with_turn_as_anonymous_id(
    client, rybbit
) -> None:
    item = voice_item(
        keyboard="voice", stages=["start", "result", "insert"], change_pct_bucket=None
    )
    assert (await _post(client, [item])).status_code == 204
    await quality.FORWARDER.flush()
    assert [r["json"]["event_name"] for r in rybbit] == [
        "voice_start",
        "voice_result",
        "voice_insert",
    ]
    assert {r["json"]["anonymous_id"] for r in rybbit} == {item["turn"]}


@pytest.mark.parametrize("key", FORBIDDEN_KEYS)
async def test_raw_or_identifying_fields_are_rejected(client, rybbit, key: str) -> None:
    for item in (
        typing_item(**{key: "secret value"}),
        voice_item(**{key: "secret value"}),
    ):
        response = await _post(client, [item])
        assert response.status_code == 422, key
    await quality.FORWARDER.flush()
    assert rybbit == []


def _schema_keys(model: type) -> set[str]:
    return {
        "schema" if name == "schema_version" else name for name in model.model_fields
    }


def test_models_accept_exactly_the_contract_keys() -> None:
    """Fails if a model gains or loses a key the contract does not list."""
    assert quality.TypingSummary.model_config["extra"] == "forbid"
    assert quality.VoiceSummary.model_config["extra"] == "forbid"
    assert _schema_keys(quality.TypingSummary) == CONTRACT_TYPING_KEYS
    assert _schema_keys(quality.VoiceSummary) == CONTRACT_VOICE_KEYS
    assert not (CONTRACT_TYPING_KEYS | CONTRACT_VOICE_KEYS) & set(FORBIDDEN_KEYS)


@pytest.mark.parametrize(
    "change",
    [
        {"typed_chars": -1},
        {"typed_chars": quality.MAX_COUNT + 1},
        {"active_ms": quality.MAX_MS + 1},
        {"typed_chars": "40"},
        {"typed_chars": True},
        {"schema": 2},
        {"kind": "other"},
        {"keyboard": "swipe"},
        {"platform": "ios"},
        {"id": "not-a-uuid"},
        {"app_version": ""},
        {"window_ms": -5},
    ],
)
async def test_out_of_range_or_wrong_type_is_rejected(
    client, rybbit, change: dict
) -> None:
    response = await _post(client, [typing_item(**change)])
    assert response.status_code == 422, change
    await quality.FORWARDER.flush()
    assert rybbit == []


@pytest.mark.parametrize(
    "change",
    [
        {"stages": ["bogus"]},
        {"stages": []},
        {"stages": ["start", "start"]},
        {"stages": ["start"] * 9},
        {"change_pct_bucket": "50"},
        {"turn": "not-a-uuid"},
    ],
)
async def test_invalid_voice_is_rejected(client, change: dict) -> None:
    assert (await _post(client, [voice_item(**change)])).status_code == 422, change


async def test_batch_is_capped_at_twenty_items(client) -> None:
    items = [typing_item() for _ in range(21)]
    assert (await _post(client, items)).status_code == 422
    assert (await _post(client, items[:20])).status_code == 204


async def test_anonymous_request_is_rejected(anonymous_client, rybbit) -> None:
    response = await _post(anonymous_client, [typing_item()])
    assert response.status_code == 401
    await quality.FORWARDER.flush()
    assert rybbit == []


async def test_flag_off_answers_204_and_sends_nothing(
    client, rybbit, monkeypatch
) -> None:
    monkeypatch.setattr(Settings, "quality_telemetry_enabled", False)
    disabled_before = quality.BATCHES.value(outcome="disabled")
    response = await _post(client, [typing_item(), voice_item()])
    assert response.status_code == 204
    await quality.FORWARDER.flush()
    assert rybbit == []
    assert quality.BATCHES.value(outcome="disabled") == disabled_before + 1


async def test_second_identical_id_is_not_counted_or_forwarded(client, rybbit) -> None:
    item = typing_item()
    assert (await _post(client, [item])).status_code == 204
    assert (await _post(client, [item, item])).status_code == 204
    await quality.FORWARDER.flush()
    assert [r["json"]["event_name"] for r in rybbit] == ["typing_summary"]


def test_dedupe_expires_after_ttl_and_is_bounded() -> None:
    now = [0.0]
    dedupe = quality.Dedupe(ttl=100, max_size=2, clock=lambda: now[0])
    assert dedupe.first_time("a")
    assert not dedupe.first_time("a")
    now[0] = 101
    assert dedupe.first_time("a")
    dedupe.first_time("b")
    dedupe.first_time("c")  # evicts "a", the oldest
    assert len(dedupe._seen) == 2


async def test_outgoing_payload_has_only_allowed_fields(client, rybbit) -> None:
    item = typing_item()
    assert (
        await _post(
            client,
            [
                item,
                voice_item(keyboard="voice", stages=["start"], change_pct_bucket=None),
            ],
        )
    ).status_code == 204
    await quality.FORWARDER.flush()

    assert len(rybbit) == 2
    for call in rybbit:
        assert call["url"] == "https://rybbit.test/api/track"
        assert call["auth"] == "Bearer rk-test-key"
        payload = call["json"]
        assert set(payload) <= quality.ALLOWED_PAYLOAD_KEYS
        assert "user_id" not in payload and "ip_address" not in payload
        assert payload["hostname"] == "keyboard.mirza"
        assert payload["user_agent"] == "mirza-keyboard"
        assert payload["type"] == "custom_event"
        assert payload["site_id"] == "site-test"
        assert len(payload["properties"]) <= quality.RYBBIT_PROPERTY_LIMIT
        props = json.loads(payload["properties"])
        assert set(props) <= quality.ALLOWED_PROPERTY_KEYS, set(props)
        assert "user-1" not in json.dumps(payload)

    typing_call = next(r for r in rybbit if r["json"]["event_name"] == "typing_summary")
    assert typing_call["json"]["anonymous_id"] == item["id"]


async def test_validation_errors_and_logs_never_echo_the_body(client, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    marker = "PRIVATE-MARKER-7431"
    bad = typing_item(text=marker, typed_chars=-99)
    response = await _post(client, [bad])
    assert response.status_code == 422
    assert marker not in response.text
    assert "-99" not in response.text
    assert marker not in caplog.text

    good = typing_item()
    assert (await _post(client, [good])).status_code == 204
    assert good["id"] not in caplog.text
    assert marker not in caplog.text


async def test_non_json_body_is_rejected_without_echo(client, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    response = await client.post(
        "/dictation/quality",
        content=b'{"items": [{"text": "PRIVATE-XYZ"',
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 422
    assert "PRIVATE-XYZ" not in response.text
    assert "PRIVATE-XYZ" not in caplog.text


@pytest.mark.parametrize("failure", ["status", "exception"])
async def test_rybbit_failure_still_answers_2xx(
    client, monkeypatch, caplog, failure: str
) -> None:
    caplog.set_level(logging.DEBUG)

    def handler(request: httpx.Request) -> httpx.Response:
        if failure == "exception":
            raise httpx.ConnectError("refused")
        return httpx.Response(500, text="rybbit body with rk-test-key")

    monkeypatch.setattr(quality, "TRANSPORT", httpx.MockTransport(handler))
    failed_before = quality.FORWARDS.value(outcome="failed")
    response = await _post(client, [typing_item()])
    assert response.status_code == 204
    await quality.FORWARDER.flush()
    assert quality.FORWARDS.value(outcome="failed") == failed_before + 1
    assert "rk-test-key" not in caplog.text
    assert "rybbit body" not in caplog.text


async def test_rate_limit_is_per_user(client, monkeypatch) -> None:
    monkeypatch.setattr(quality, "RATE_LIMITER", quality.RateLimiter(limit=2))
    assert (await _post(client, [typing_item()])).status_code == 204
    assert (await _post(client, [typing_item()])).status_code == 204
    assert (await _post(client, [typing_item()])).status_code == 429
    other = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_app("user-2")), base_url="http://test"
    )
    async with other:
        assert (await _post(other, [typing_item()])).status_code == 204


def test_app_version_label_is_sanitised_and_capped(monkeypatch) -> None:
    monkeypatch.setattr(quality, "_seen_versions", set())
    assert quality.version_label("1.4.2") == "1.4.2"
    assert quality.version_label("1.4.2-beta.1") == "1.4.2-beta.1"
    assert quality.version_label("user-42@example") == "other"
    assert quality.version_label("9" * 40) == "other"
    for n in range(quality.MAX_VERSION_LABELS):
        quality.version_label(f"2.0.{n}")
    assert quality.version_label("3.0.0") == "other"
    assert quality.version_label("2.0.0") == "2.0.0"


def test_metrics_are_exposed_in_the_registry() -> None:
    rendered = quality.REGISTRY.render()
    assert "mirza_toolkit_keyboard_typed_chars_total" in rendered
    assert "mirza_toolkit_keyboard_swipe_total" in rendered
    assert "mirza_toolkit_keyboard_voice_stage_total" in rendered
    assert "mirza_toolkit_keyboard_change_bucket_total" in rendered
