"""Keyboard quality telemetry: POST /dictation/quality and the Rybbit forwarder."""

import collections
import copy
import json
import logging
import uuid
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from usso.exceptions import USSOException
from usso.integrations.fastapi import usso_exception_handler

from apps.dictation import quality, routes
from apps.dictation.quality import TypingSummary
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
    "del_after_letter", "del_after_space", "del_after_swipe", "del_after_suggest",
    "del_after_voice", "del_after_paste", "del_after_other", "quick_fixes", "suggest_picked",
}  # fmt: skip
CONTRACT_TYPING_KEYS |= {
    f"redo_{origin}_{outcome}"
    for origin in ("swipe", "auto", "typed")
    for outcome in ("same", "own", "first", "second", "later", "affix", "none")
}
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
    assert quality.version_label("1.0.37-alpha80-lmtest") == "1.0.37-alpha80-lmtest"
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


# --- Behaviour trace (contract "kind = trace") -------------------------------


def trace_item(events: list[str] | None = None, **over: object) -> dict:
    item = {
        "schema": 1,
        "id": str(uuid.uuid4()),
        "kind": "trace",
        "platform": "android",
        "keyboard": "voice",
        "app_version": "1.4.2",
        "window_ms": 8000,
        "events": events if events is not None else ["L0", "S1", "V24", "B1", "B0"],
    }
    item.update(over)
    return item


def test_voice_after_outcomes_decide_by_the_next_event() -> None:
    assert quality.voice_after_outcomes(["V24", "B1"]) == ["deleted"]
    assert quality.voice_after_outcomes(["V24", "D03"]) == ["deleted"]
    assert quality.voice_after_outcomes(["V24", "L2"]) == ["continued"]
    assert quality.voice_after_outcomes(["V24", "B5"]) == ["idle"]  # 5 s or more
    assert quality.voice_after_outcomes(["L0", "V24"]) == ["idle"]  # nothing follows
    assert quality.voice_after_outcomes(["L0", "S1"]) == []
    assert quality.voice_after_outcomes(["V11", "B0", "V12", "S3"]) == [
        "deleted",
        "continued",
    ]


async def test_trace_is_accepted_counted_and_forwarded(client, rybbit) -> None:
    labels = {"platform": "android", "app_version": "1.4.2", "keyboard": "voice"}
    deleted_before = quality.VOICE_AFTER.value(outcome="deleted", **labels)
    back_before = quality.TRACE_EVENTS_TOTAL.value(event_class="B", **labels)
    item = trace_item()
    assert (await _post(client, [item])).status_code == 204
    await quality.FORWARDER.flush()

    assert quality.VOICE_AFTER.value(outcome="deleted", **labels) == deleted_before + 1
    assert (
        quality.TRACE_EVENTS_TOTAL.value(event_class="B", **labels) == back_before + 2
    )
    assert [r["json"]["event_name"] for r in rybbit] == ["typing_trace"]
    sent = rybbit[0]["json"]
    assert sent["anonymous_id"] == item["id"]
    assert set(sent) <= quality.ALLOWED_PAYLOAD_KEYS | {"site_id"}
    props = json.loads(sent["properties"])
    assert props["events"] == "L0,S1,V24,B1,B0"
    assert set(props) <= quality.ALLOWED_PROPERTY_KEYS


@pytest.mark.parametrize(
    "events",
    [
        [],
        ["a0"],  # a letter is never a class
        ["L6"],  # gap digit out of range
        ["L"],  # no gap digit
        ["L01"],  # size digit on an unsized class
        ["V2"],  # sized class without size digit
        ["V25"],  # size digit out of range
        ["L0"] * (quality.TRACE_MAX_EVENTS + 1),
    ],
)
async def test_invalid_trace_events_are_rejected(client, events: list[str]) -> None:
    assert (await _post(client, [trace_item(events)])).status_code == 422


@pytest.mark.parametrize("key", ["text", "word", "key_codes", "positions"])
async def test_trace_with_extra_key_is_rejected(client, key: str) -> None:
    assert (await _post(client, [trace_item(**{key: "x"})])).status_code == 422


def test_trace_model_accepts_exactly_the_contract_keys() -> None:
    assert quality.TraceSummary.model_config["extra"] == "forbid"
    assert _schema_keys(quality.TraceSummary) == {
        "schema", "id", "kind", "platform", "keyboard", "app_version", "window_ms",
        "events",
    }  # fmt: skip


# --- Device contract fixtures ------------------------------------------------
# The bodies come from the keyboard side (QualityContractFixtureTest in the flow repo,
# dictation/src/test/resources/quality-fixtures/). The copies in fixtures/quality/ are
# identical. To regenerate, follow the "regenerate" key in each file and copy both sides.

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "quality"
FIXTURES = sorted(FIXTURE_DIR.glob("*.json"))
SWIPE_EVENTS = ("attempts", "inserted", "accepted", "corrected", "deleted", "unknown")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _delivered_bodies(doc: dict) -> list[dict]:
    """Bodies the device got a 2xx for. Failed attempts never reached the server."""
    return [post["body"] for post in doc["posts"] if post["delivered"]]


def _delivered_items(doc: dict) -> list[dict]:
    return [item for body in _delivered_bodies(doc) for item in body["items"]]


def _keytrace_event_names(item: dict) -> list[str]:
    names = ["kb_trace_summary"] + ["kb_key_stats"] * len(item["keys"])
    names += ["kb_correction"] * len(item["episodes"])
    for name, field in (
        ("kb_problem_backspace_burst", "bs_bursts"),
        ("kb_problem_missed_key", "missed_suspects"),
        ("kb_problem_slow_key", "slow_keys"),
    ):
        if item[field] > 0:
            names.append(name)
    if "env" in item:
        names.append("kb_env")
    ui = item.get("ui")
    if ui:
        names.append("kb_session_story")
        names += ["kb_struggle"] * len(ui["sig"])
        actions = {entry.split("@")[0] for entry in ui["tl"]}
        for opens, done in quality.FEATURE_STEPS.values():
            names += ["kb_feature_open"] * (opens in actions)
            names += ["kb_feature_done"] * (done in actions)
        names += ["kb_feature_time"] * len(ui["ttf"])
    return names


def _expected_events(item: dict) -> list[tuple[str, str]]:
    """(event_name, anonymous_id) for each Rybbit event one summary must produce."""
    if item["kind"] == "typing":
        return [("typing_summary", item["id"])]
    if item["kind"] == "trace":
        return [("typing_trace", item["id"])]
    if item["kind"] == "keytrace":
        return [(name, item["anon"]) for name in _keytrace_event_names(item)]
    return [(f"voice_{stage}", item["turn"]) for stage in item["stages"]]


def _add_trace_moves(add, base: dict[str, str], events: list[str]) -> None:
    for event in events:
        add(quality.TRACE_EVENTS_TOTAL, {**base, "event_class": event[0]}, 1)
    for outcome in quality.voice_after_outcomes(events):
        add(quality.VOICE_AFTER, {**base, "outcome": outcome}, 1)


def _add_keytrace_moves(add, base: dict[str, str], item: dict) -> None:
    add(quality.KEYTRACE_TOTAL, base, 1)
    for problem, field in (
        ("bs_burst", "bs_bursts"),
        ("missed_key", "missed_suspects"),
        ("slow_key", "slow_keys"),
        ("extra_key", "extra_keys"),
    ):
        add(quality.KEYTRACE_PROBLEMS, {**base, "problem": problem}, item[field])
    for episode in item["episodes"]:
        add(quality.KEYTRACE_EPISODES, {**base, "edit_type": episode["et"]}, 1)
    host = item.get("host", {}).get("cat", "other")
    device = item.get("env", {}).get("model", "other")
    # Host and device counters drop the version (series count stays bounded).
    coarse = {**base, "app_version": "other"}
    add(quality.KEYTRACE_HOST_TOTAL, {**coarse, "host": host}, 1)
    add(quality.KEYTRACE_DEVICE_TOTAL, {**coarse, "device": device}, 1)
    ui = item.get("ui")
    if ui:
        add(quality.KEYTRACE_FRICTION, base, ui["fr"])
        for signal, count in ui["sig"].items():
            add(quality.KEYTRACE_STRUGGLE, {**base, "signal": signal}, count)
            add(
                quality.KEYTRACE_STRUGGLE_HOST,
                {**coarse, "signal": signal, "host": host},
                count,
            )
            add(
                quality.KEYTRACE_STRUGGLE_DEVICE,
                {**coarse, "signal": signal, "device": device},
                count,
            )


def _expected_moves(items: list[dict]) -> collections.Counter:
    """Counter increments one batch must cause, keyed by (counter, sorted labels)."""
    moves: collections.Counter = collections.Counter()

    def add(counter, labels: dict[str, str], amount: float) -> None:
        moves[counter, tuple(sorted(labels.items()))] += amount

    for item in items:
        base = {
            "platform": item["platform"],
            "app_version": item["app_version"],
            "keyboard": item["keyboard"],
        }
        if item["kind"] == "typing":
            add(quality.TYPED_CHARS, base, item["typed_chars"])
            add(quality.DELETED_CHARS, base, item["deleted_chars"])
            add(quality.ACTIVE_MS, base, item["active_ms"])
            add(quality.LONG_PAUSES, base, item["long_pauses"])
            for source in ("swipe", "paste", "voice"):
                add(
                    quality.INSERTED_CHARS,
                    {**base, "source": source},
                    item[f"{source}_chars"],
                )
            for event in SWIPE_EVENTS:
                add(
                    quality.SWIPE_EVENTS_TOTAL,
                    {**base, "event": event},
                    item[f"swipe_{event}"],
                )
        elif item["kind"] == "trace":
            _add_trace_moves(add, base, item["events"])
        elif item["kind"] == "keytrace":
            _add_keytrace_moves(add, base, item)
        else:
            for stage in item["stages"]:
                add(quality.VOICE_STAGES, {**base, "stage": stage}, 1)
            if "change_pct_bucket" in item:
                add(
                    quality.CHANGE_BUCKETS,
                    {**base, "bucket": item["change_pct_bucket"]},
                    1,
                )
    return moves


def _read(moves: collections.Counter) -> dict:
    return {key: key[0].value(**dict(key[1])) for key in moves}


def _assert_forwarded(rybbit: list[dict], items: list[dict]) -> None:
    expected = sorted(pair for item in items for pair in _expected_events(item))
    actual = sorted(
        (call["json"]["event_name"], call["json"]["anonymous_id"]) for call in rybbit
    )
    assert actual == expected

    for call in rybbit:
        payload = call["json"]
        assert call["url"] == "https://rybbit.test/api/track"
        assert call["auth"] == "Bearer rk-test-key"
        assert set(payload) <= quality.ALLOWED_PAYLOAD_KEYS, set(payload)
        assert not {"user_id", "ip_address"} & set(payload)
        assert payload["type"] == "custom_event"
        assert payload["site_id"] == "site-test"
        assert payload["hostname"] == "keyboard.mirza"
        assert payload["user_agent"] == "mirza-keyboard"
        assert len(payload["properties"]) <= quality.RYBBIT_PROPERTY_LIMIT
        props = json.loads(payload["properties"])
        assert set(props) <= quality.ALLOWED_PROPERTY_KEYS, set(props)

    # Each forwarded event carries the values of the summary it came from.
    for item in items:
        if item["kind"] == "typing":
            calls = [
                c["json"] for c in rybbit if c["json"]["anonymous_id"] == item["id"]
            ]
            assert [c["event_name"] for c in calls] == ["typing_summary"]
            props = json.loads(calls[0]["properties"])
            for field in quality.TYPING_FIELDS:
                assert props[field] == item.get(field, 0), field
            assert props["schema"] == item["schema"]
            assert props["window_ms"] == item["window_ms"]
        elif item["kind"] == "keytrace":
            calls = [
                c["json"] for c in rybbit if c["json"]["anonymous_id"] == item["anon"]
            ]
            assert sorted(c["event_name"] for c in calls) == sorted(
                _keytrace_event_names(item)
            )
            corrections = [
                json.loads(c["properties"])
                for c in calls
                if c["event_name"] == "kb_correction"
            ]
            assert [c.get("wrong") for c in corrections] == [
                e.get("w") for e in item["episodes"]
            ]
        elif item["kind"] == "trace":
            calls = [
                c["json"] for c in rybbit if c["json"]["anonymous_id"] == item["id"]
            ]
            assert [c["event_name"] for c in calls] == ["typing_trace"]
            props = json.loads(calls[0]["properties"])
            assert props["events"] == ",".join(item["events"])
            assert props["window_ms"] == item["window_ms"]
        else:
            calls = [
                c["json"] for c in rybbit if c["json"]["anonymous_id"] == item["turn"]
            ]
            assert len(calls) == len(item["stages"])
            for call in calls:
                props = json.loads(call["properties"])
                assert props["window_ms"] == item["window_ms"]
                assert props.get("change_pct_bucket") == item.get("change_pct_bucket")


def test_fixture_set_is_complete() -> None:
    assert len(FIXTURES) == 21


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
async def test_device_fixture_is_accepted_counted_and_forwarded(
    path: Path, client, rybbit
) -> None:
    doc = _load(path)
    bodies = _delivered_bodies(doc)
    items = [i for i in _delivered_items(doc) if i["kind"] != "keytrace"]
    moves = _expected_moves(items)
    before = _read(moves)
    accepted_before = quality.BATCHES.value(outcome="accepted")
    sent_before = quality.FORWARDS.value(outcome="sent")

    for body in bodies:
        response = await client.post("/dictation/quality", json=body)
        assert response.status_code == 204, path.name
    await quality.FORWARDER.flush()

    events = [pair for item in items for pair in _expected_events(item)]
    assert quality.BATCHES.value(outcome="accepted") == accepted_before + len(bodies)
    assert quality.FORWARDS.value(outcome="sent") == sent_before + len(events)
    after = _read(moves)
    for key, amount in moves.items():
        assert after[key] - before[key] == amount, key
    _assert_forwarded(rybbit, items)


@pytest.mark.parametrize(
    "path",
    [p for p in FIXTURES if _delivered_bodies(_load(p))],
    ids=lambda p: p.stem,
)
async def test_resent_device_batch_is_not_counted_or_forwarded_again(
    path: Path, client, rybbit
) -> None:
    for body in _delivered_bodies(_load(path)):
        assert (await client.post("/dictation/quality", json=body)).status_code == 204
        await quality.FORWARDER.flush()
        moves = _expected_moves(body["items"])
        counted = _read(moves)
        forwarded = len(rybbit)
        assert (await client.post("/dictation/quality", json=body)).status_code == 204
        await quality.FORWARDER.flush()
        assert _read(moves) == counted
        assert len(rybbit) == forwarded


@pytest.mark.parametrize("key", ["text", "package", "user_id"])
@pytest.mark.parametrize("where", ["item", "batch"])
async def test_injected_identifying_key_is_422_and_never_echoed(
    client, rybbit, caplog, key: str, where: str
) -> None:
    caplog.set_level(logging.DEBUG)
    doc = _load(FIXTURE_DIR / "01-typing-persian-deletes.json")
    body = copy.deepcopy(_delivered_bodies(doc)[0])
    sentinel = f"SENTINEL-7731-{key}"
    if where == "item":
        body["items"][0][key] = sentinel
    else:
        body[key] = sentinel
    moves = _expected_moves(_delivered_items(doc))
    before = _read(moves)

    response = await client.post("/dictation/quality", json=body)
    await quality.FORWARDER.flush()

    assert response.status_code == 422
    assert response.json() == {"detail": "invalid keyboard quality batch"}
    assert sentinel not in response.text
    assert sentinel not in caplog.text
    assert rybbit == []
    assert _read(moves) == before


async def test_duplicate_voice_stage_is_422(client, rybbit) -> None:
    item = voice_item(
        stages=[
            "start",
            "result",
            "edit_enter",
            "back_to_typing",
            "edit_enter",
            "back_to_typing",
            "insert_edited",
        ],
    )
    response = await _post(client, [item])
    await quality.FORWARDER.flush()
    assert response.status_code == 422
    assert rybbit == []


# --- Detailed trace (contract "kind = keytrace", schema 2, opt-in) -----------


def keytrace_item(**over: object) -> dict:
    item = {
        "schema": 2,
        "id": str(uuid.uuid4()),
        "kind": "keytrace",
        "platform": "android",
        "keyboard": "full",
        "app_version": "1.4.2",
        "window_ms": 9000,
        "anon": str(uuid.uuid4()),
        "lang": "fa",
        "field": "text",
        **dict.fromkeys(quality.KEYTRACE_COUNTS, 0),
        "taps": 12,
        "backspaces": 3,
        "bs_bursts": 1,
        "missed_suspects": 1,
        "extra_keys": 4,
        "keys": [
            {"k": "ر", "n": 4, "dx": 70, "dy": 3, "edge": 0, "out": 2, "bs": 1,
             "miss": 1, "gap": 300},
            {"k": "space", "n": 2, "dx": 0, "dy": 0, "edge": 0, "out": 0, "bs": 0,
             "miss": 0, "gap": 250},
        ],
        "episodes": [
            {"w": "eh", "f": "he", "del": 2, "cost": 4, "ov": 0, "ms": 700,
             "et": "transposition"},
            {"del": 5, "cost": 10, "ov": 0, "ms": 900, "et": "removed", "td": True},
        ],
    }  # fmt: skip
    item.update(over)
    return item


async def test_mixed_legacy_trace_is_discarded(client, rybbit, monkeypatch) -> None:
    from unittest.mock import AsyncMock

    from apps.dictation import quality_store

    persist = AsyncMock()
    monkeypatch.setattr(quality_store, "persist", persist)
    legacy = typing_item()
    items = _product_pair()
    response = await _post(client, [keytrace_item(), legacy, *items])
    assert response.status_code == 204
    await quality.FORWARDER.flush()
    assert [row.id for row in persist.await_args.args[0]] == [i["id"] for i in items]
    _assert_forwarded(rybbit, [legacy])


@pytest.mark.parametrize(
    "episode",
    [
        {
            "w": "mail me@example.com",
            "del": 2,
            "cost": 4,
            "ov": 0,
            "ms": 1,
            "et": "other",
        },
        {"w": "call 09123456789", "del": 2, "cost": 4, "ov": 0, "ms": 1, "et": "other"},
        {"w": "pin 1234", "del": 2, "cost": 4, "ov": 0, "ms": 1, "et": "other"},
        {
            "f": "see https://x.org",
            "del": 2,
            "cost": 4,
            "ov": 0,
            "ms": 1,
            "et": "other",
        },
        {"w": "mirza.ir", "del": 2, "cost": 4, "ov": 0, "ms": 1, "et": "other"},
        {"w": "x" * 30, "del": 2, "cost": 4, "ov": 0, "ms": 1, "et": "other"},
        {"w": "a" * 200, "del": 2, "cost": 4, "ov": 0, "ms": 1, "et": "other"},
        {"w": "ab", "del": 2, "cost": 4, "ov": 0, "ms": 1, "et": "other", "td": True},
        {"w": "", "del": 2, "cost": 4, "ov": 0, "ms": 1, "et": "other"},
        {"del": 0, "cost": 0, "ov": 0, "ms": 1, "et": "other"},
        {"del": 2, "cost": 4, "ov": 0, "ms": 1, "et": "guess"},
    ],
)
async def test_keytrace_refuses_text_the_device_should_have_scrubbed(
    client, rybbit, episode: dict
) -> None:
    response = await _post(client, [keytrace_item(episodes=[episode])])
    assert response.status_code == 422
    assert "example" not in response.text and "0912" not in response.text
    await quality.FORWARDER.flush()
    assert rybbit == []


async def test_keytrace_accepts_masked_digits() -> None:
    quality.Episode.model_validate({
        "w": "ساعت ##",
        "f": "ساعت ##",
        "del": 2,
        "cost": 4,
        "ov": 0,
        "ms": 1,
        "et": "other",
    })


@pytest.mark.parametrize(
    "change",
    [
        {"schema": 1},  # a detailed item is schema 2
        {"anon": "not-a-uuid"},
        {"anon": None},
        {"lang": "de"},
        {"field": "password"},
        {"user_id": "u1"},
        {"account": "a"},
        {"device_id": "d"},
        {"text": "hello"},
        {"keys": [{"k": "5", "n": 1, "dx": 0, "dy": 0, "edge": 0, "out": 0, "bs": 0, "miss": 0, "gap": 0}]},
        {"keys": [{"k": "hello", "n": 1, "dx": 0, "dy": 0, "edge": 0, "out": 0, "bs": 0, "miss": 0, "gap": 0}]},
        {"keys": [{"k": "a", "n": 1, "dx": 999, "dy": 0, "edge": 0, "out": 0, "bs": 0, "miss": 0, "gap": 0}]},
        {"keys": [{"k": "a", "n": 1, "dx": 0, "dy": 0, "edge": 0, "out": 0, "bs": 0, "miss": 0, "gap": 0, "order": 1}]},
        {"taps": -1},
        {"episodes": [None]},
    ],
)  # fmt: skip
async def test_invalid_keytrace_is_rejected(client, change: dict) -> None:
    assert (await _post(client, [keytrace_item(**change)])).status_code == 422


async def test_keytrace_lists_are_capped(client) -> None:
    key = {
        "k": "a",
        "n": 1,
        "dx": 0,
        "dy": 0,
        "edge": 0,
        "out": 0,
        "bs": 0,
        "miss": 0,
        "gap": 0,
    }
    too_many_keys = [dict(key)] * (quality.KEYTRACE_MAX_KEYS + 1)
    episode = {"del": 1, "cost": 1, "ov": 0, "ms": 1, "et": "unknown"}
    too_many_episodes = [dict(episode)] * (quality.KEYTRACE_MAX_EPISODES + 1)
    assert (await _post(client, [keytrace_item(keys=too_many_keys)])).status_code == 422
    assert (
        await _post(client, [keytrace_item(episodes=too_many_episodes)])
    ).status_code == 422


def test_keytrace_model_accepts_exactly_the_contract_keys() -> None:
    assert quality.KeyTraceSummary.model_config["extra"] == "forbid"
    assert _schema_keys(quality.KeyTraceSummary) == {
        "schema", "id", "kind", "platform", "keyboard", "app_version", "window_ms",
        "anon", "lang", "field", "keys", "episodes", "host", "env", "ui",
        *quality.KEYTRACE_COUNTS,
    }  # fmt: skip
    assert not {"user_id", "account", "device_id", "ip"} & _schema_keys(
        quality.KeyTraceSummary
    )


async def test_keytrace_flag_off_answers_204_and_forwards_nothing(
    client, rybbit, monkeypatch
) -> None:
    monkeypatch.setattr(Settings, "quality_telemetry_enabled", False)
    assert (await _post(client, [keytrace_item()])).status_code == 204
    await quality.FORWARDER.flush()
    assert rybbit == []


# --- Host app, env block and struggle signals (design doc, sections h to j) --


def env_block(**over: object) -> dict:
    env = {
        "maker": "samsung", "model": "SM-A546E", "sdk": 34, "os": "14", "w": 411,
        "h": 914, "dpi": 420, "locale": "fa-IR", "build": 131,
        "set": {"layout": "persian_full", "theme": "dark", "dark": True,
                "key_font": 100, "langs": "en-fa", "offline_model": False},
        "imes": ["com.google.android.inputmethod.latin"],
    }  # fmt: skip
    env.update(over)
    return env


def ui_block(**over: object) -> dict:
    ui = {
        "tl": ["emoji_open@0", "emoji_tab@1", "emoji_tab@2", "emoji_tab@3",
               "emoji_close@4"],
        "sig": {"emoji_not_found": 1},
        "ttf": {},
        "fr": 3,
    }  # fmt: skip
    ui.update(over)
    return ui


async def test_legacy_debug_context_is_not_counted_or_forwarded(client, rybbit) -> None:
    labels = {"platform": "android", "app_version": "other", "keyboard": "full"}
    host = {"cat": "bale", "pkg": "ir.nasim"}
    before = (
        quality.KEYTRACE_STRUGGLE_HOST.value(
            signal="emoji_not_found", host="bale", **labels
        ),
        quality.KEYTRACE_STRUGGLE_DEVICE.value(
            signal="emoji_not_found", device="SM-A546E", **labels
        ),
        quality.KEYTRACE_HOST_TOTAL.value(host="bale", **labels),
    )
    item = keytrace_item(host=host, env=env_block(), ui=ui_block())
    assert (await _post(client, [item])).status_code == 204
    await quality.FORWARDER.flush()
    after = (
        quality.KEYTRACE_STRUGGLE_HOST.value(
            signal="emoji_not_found", host="bale", **labels
        ),
        quality.KEYTRACE_STRUGGLE_DEVICE.value(
            signal="emoji_not_found", device="SM-A546E", **labels
        ),
        quality.KEYTRACE_HOST_TOTAL.value(host="bale", **labels),
    )
    assert after == before
    assert not rybbit


async def test_old_device_without_context_is_still_accepted(client, rybbit) -> None:
    assert (await _post(client, [keytrace_item()])).status_code == 204
    await quality.FORWARDER.flush()
    names = {c["json"]["event_name"] for c in rybbit}
    assert not names & {"kb_env", "kb_session_story", "kb_struggle"}


@pytest.mark.parametrize(
    "change",
    [
        {"host": {"cat": "bale", "pkg": "org.telegram.messenger"}},
        {"host": {"cat": "other", "pkg": "com.bank.secret.app"}},
        {"host": {"cat": "banking"}},
        {"host": {"cat": "bale", "extra": 1}},
        {"env": env_block(set={"note": "my text"})},
        {"env": env_block(set={"layout": "my own layout"})},
        {"env": env_block(set={"key_font": 9999})},
        {"env": env_block(set={"sound": "yes"})},
        {"env": env_block(imes=["hello world"])},
        {"env": env_block(imes=["com.a.b"] * 9)},
        {"env": env_block(model="SM-A546E; serial=1234")},
        {"env": env_block(device_id="abc")},
        {"env": env_block(maker="Samsung")},
        {"ui": ui_block(tl=["my secret text@3"])},
        {"ui": ui_block(tl=["emoji_open@1"] * 41)},
        {"ui": ui_block(sig={"made_up": 1})},
        {"ui": ui_block(ttf={"keyboard": 5})},
        {"ui": ui_block(fr=101)},
        {"ui": ui_block(extra=1)},
    ],
)
async def test_context_outside_the_allow_lists_is_rejected(client, change) -> None:
    assert (await _post(client, [keytrace_item(**change)])).status_code == 422


def test_device_label_is_capped_and_well_formed() -> None:
    assert quality.device_label("SM-A546E") == "SM-A546E"
    assert quality.device_label("bad model;drop") == quality.OTHER
    quality._seen_devices.clear()
    for index in range(quality.MAX_DEVICE_LABELS):
        quality.device_label(f"Model{index}")
    assert quality.device_label("OneTooMany") == quality.OTHER
    assert quality.device_label("Model0") == "Model0"
    quality._seen_devices.clear()


def test_every_host_package_is_in_exactly_one_category() -> None:
    seen: dict[str, str] = {}
    for cat, packages in quality.HOST_PACKAGES.items():
        for package in packages:
            assert package not in seen, (package, cat, seen[package])
            seen[package] = cat


def test_delete_cause_counts_are_optional_and_read_as_zero_from_older_apps():
    item = TypingSummary.model_validate(typing_item())
    assert item.del_after_letter == 0 and item.quick_fixes == 0
    item = TypingSummary.model_validate(
        typing_item(del_after_swipe=2, quick_fixes=1, suggest_picked=3)
    )
    assert (item.del_after_swipe, item.quick_fixes, item.suggest_picked) == (2, 1, 3)


def test_redo_counts_are_optional_and_accepted():
    assert TypingSummary.model_validate(typing_item()).redo_swipe_first == 0
    item = TypingSummary.model_validate(
        typing_item(redo_swipe_first=2, redo_auto_own=1, redo_typed_none=3)
    )
    assert (item.redo_swipe_first, item.redo_auto_own, item.redo_typed_none) == (2, 1, 3)


def test_suggestion_event_class_is_accepted_in_a_trace():
    from pydantic import TypeAdapter

    from apps.dictation.quality import TraceEvent

    assert TypeAdapter(TraceEvent).validate_python("P12") == "P12"


def _product_pair():
    common = {
        "schema": 3,
        "session_id": str(uuid.uuid4()),
        "language": "fa",
        "context": "prose",
        "device": "phone",
        "os_major": 15,
        "app_version": "1.0.37-alpha104",
    }
    return [
        typing_item(
            **common,
            suggest_shown=1,
            suggest_missing=0,
            auto_applied=1,
            auto_reversed=1,
            swipe_retry=1,
            swipe_manual=0,
            voice_manual=1,
            voice_retry=0,
            delete_bursts=0,
            swipe_ms=40,
            swipe_timed=2,
            send_failures=0,
            dropped=0,
        ),
        voice_item(
            **common, stages=["start", "failed"], result_ms=None, change_pct_bucket=None
        ),
    ]


async def test_product_retry_and_privacy(client, rybbit, monkeypatch):
    from unittest.mock import AsyncMock

    from pymongo.errors import AutoReconnect

    from apps.dictation import quality_store

    items = _product_pair()
    coll = AsyncMock()
    get = AsyncMock(side_effect=[AutoReconnect("private"), coll, coll])
    monkeypatch.setattr(quality_store, "collection", get)
    failure = await _post(client, items)
    assert failure.status_code == 503
    assert "private" not in failure.text
    for _ in range(2):
        assert (await _post(client, items)).status_code == 204
    for call, item in zip(coll.update_one.await_args_list, items, strict=False):
        assert call.args[0] == {"_id": item["id"]}
        doc = call.args[1]["$setOnInsert"]
        assert doc["session_id"] == item["session_id"]
        assert doc["schema"] == 3
        assert "created_at" in doc
        assert not set(FORBIDDEN_KEYS).intersection(doc)
        assert call.kwargs["upsert"]
    assert coll.update_one.await_count == 4
    await quality.FORWARDER.flush()
    assert not rybbit


@pytest.mark.parametrize(
    "bad",
    [
        {"context": "private"},
        {"app_version": "private"},
        {"schema": 2},
        {"language": "private"},
        {"typed_chars": True},
        {"auto_reversed": -1},
        {"text": "private"},
        {"session_id": "private"},
        {"os_major": 100},
    ],
)
async def test_product_rejects_unbounded_data(client, bad):
    response = await _post(client, [_product_pair()[0] | bad])
    assert response.status_code == 422
    assert "private" not in response.text


async def test_product_disposable_mongo(client, rybbit, monkeypatch):
    """Exercise concurrent HTTP retries on a local disposable Mongo container."""
    import asyncio
    import os

    from pymongo import AsyncMongoClient

    from apps.dictation import quality_store

    port = os.getenv("QUALITY_TEST_MONGO_PORT")
    if not port:
        pytest.skip("set QUALITY_TEST_MONGO_PORT to an isolated loopback Mongo")
    async with AsyncMongoClient("127.0.0.1", int(port), timeoutMS=5000) as mongo:
        database = f"quality_test_{uuid.uuid4().hex}"
        monkeypatch.setattr(
            quality_store, "_client", {"keyboard_quality": mongo[database]}
        )
        monkeypatch.setattr(quality_store, "_ready", False)
        items = _product_pair()
        try:
            responses = await asyncio.gather(*(_post(client, items) for _ in range(4)))
            assert all(response.status_code == 204 for response in responses)
            coll = await quality_store.collection()
            assert await coll.count_documents({}) == 2
            assert await coll.distinct("session_id") == [items[0]["session_id"]]
            indexes = await coll.index_information()
            assert indexes["created_at_1"]["expireAfterSeconds"] == 35 * 86400
            assert not rybbit
        finally:
            await mongo.drop_database(database)


@pytest.mark.parametrize(
    "bad",
    [
        {"model": "123456789"},
        {"model": "192.168.1.1"},
        {"network_type": "my-router"},
        {
            "actions": [
                {
                    "kind": "delete",
                    "source": "auto",
                    "target": "manual",
                    "at_ms": 100,
                    "text": "private",
                }
            ]
        },
        {
            "actions": [
                {"kind": "switch", "source": "voice", "target": "voice", "at_ms": 100}
            ]
        },
        {
            "actions": [
                {"kind": "delete", "source": "manual", "target": "manual", "at_ms": 101}
            ]
        },
        {
            "actions": [
                {"kind": "delete", "source": "manual", "target": "manual", "at_ms": 100}
            ]
            * 129
        },
    ],
)
async def test_bad_action_metadata(client, bad):
    response = await _post(
        client, [_product_pair()[0] | {"work_ms": 0, "actions": []} | bad]
    )
    assert response.status_code == 422
    assert "private" not in response.text
