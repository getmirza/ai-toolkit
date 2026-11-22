"""
Keyboard subscription: this service is a thin client of the saas sessions.

A realtime session that says ``purpose: "dictation"`` is run by saas: it is
opened there, reports its seconds, obeys the cap, and is finished there. saas
charges it. Every other session is a coin session of this service, exactly as
before. The rules themselves (who has seconds, how many sessions, one charge
per dictation) are saas's and are tested there.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from apps.transcribe import dictation_sub, realtime
from tests.unit import test_transcribe_realtime_bridge as bridge_tests
from tests.unit.test_transcribe_realtime_bridge import (
    PCM_CONFIG,
    SONIOX_URL,
    FakeClient,
    FakeProviderWs,
    frame,
    soniox_script,
)
from utils.billing import attempts, finance

pytestmark = pytest.mark.unit

SECONDS = dictation_sub.ASSET
# The real waits between the tries of a finish (tests shorten them).
DEFAULT_FINISH_WAITS = getattr(dictation_sub, "FINISH_WAITS", ())
# Soniox at the default price: 1 coin a minute with a 1.2 markup.
PER_SECOND = 1.2 / 60
DOWN = "saas is down"
# The bridge fixture: providers, persistence and uploads are faked.
bridge = bridge_tests.bridge
_real_meter = realtime.meter_realtime_session
_real_sleep = asyncio.sleep


class Client(FakeClient):
    """A client that remembers the close code."""

    close_code: int | None = None

    async def close(self, code: int | None = None) -> None:
        await super().close(code)
        self.close_code = code


class FakeSaas:
    """The saas routes this service calls; each test says what saas answers."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, object]]] = []
        self.coins: dict[str, Decimal] = {}
        # What POST /sessions answers (billing, units_available, cap_units,
        # reason); an Exception or a status code makes it fail.
        self.opens: object = {"billing": "subscription", "units_available": "3600"}
        self.open_delay = 0.0
        # Answers of the heartbeats, in order; the last one repeats.
        self.beats: list[object] = [{"status": "open", "billing": "subscription"}]
        # How many finishes fail before one works.
        self.finish_failures = 0
        self.operations: set[str] = set()
        self.coverage_fails = False
        self.coverage_missing = False
        # A 404 that is not saas's own (the proxy, while saas restarts).
        self.coverage_404: httpx.Response | None = None
        self.usage_answer: dict[str, object] | None = None

    def paths(self, method: str, suffix: str) -> list[dict[str, object]]:
        return [
            body
            for m, path, body in self.calls
            if m == method and path.endswith(suffix)
        ]

    @property
    def opened(self) -> list[dict[str, object]]:
        return self.paths("POST", "/sessions")

    @property
    def heartbeats(self) -> list[dict[str, object]]:
        return self.paths("POST", "/heartbeat")

    @property
    def finishes(self) -> list[dict[str, object]]:
        return self.paths("POST", "/finish")

    @property
    def usages(self) -> list[dict[str, object]]:
        return self.paths("POST", "/usages")

    def _answer(self, path: str, answer: object) -> httpx.Response:
        request = httpx.Request("POST", f"https://saas.test{path}")
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, int):
            return httpx.Response(answer, json={}, request=request)
        return httpx.Response(200, json=answer, request=request)

    async def get(self, path: str, params: dict[str, object]) -> httpx.Response:
        self.calls.append(("GET", path, dict(params)))
        if path.endswith("/coverage"):
            if self.coverage_fails:
                raise httpx.ConnectError(DOWN)
            request = httpx.Request("GET", f"https://saas.test{path}")
            if self.coverage_404 is not None:
                self.coverage_404.request = request
                return self.coverage_404
            if self.coverage_missing:
                # FastAPI's own answer for a route it does not have.
                return httpx.Response(
                    404, json={"detail": "Not Found"}, request=request
                )
            key = path.split("/")[-2]
            return self._answer(
                path, {"operation_key": key, "exists": key in self.operations}
            )
        # The coin quota of the pre-check.
        left = self.coins.get(str(params["user_id"]), Decimal(0))
        return self._answer(
            path,
            {
                "asset": "coin",
                "quota": str(left),
                "available": str(left),
                "leftover": str(left),
            },
        )

    async def post(
        self,
        path: str,
        json: dict[str, object],
        timeout: float | None = None,  # ruff: ignore[async-function-with-timeout] - httpx's signature
    ) -> httpx.Response:
        self.calls.append(("POST", path, json))
        if path == "/sessions":
            if self.open_delay:
                await _real_sleep(self.open_delay)
            answer = self.opens
            if isinstance(answer, dict):
                answer = {
                    "session_id": f"saas-{uuid4().hex[:8]}",
                    "reason": None,
                    **answer,
                }
            return self._answer(path, answer)
        if path.endswith("/heartbeat"):
            beat = self.beats[min(len(self.heartbeats) - 1, len(self.beats) - 1)]
            return self._answer(path, beat)
        if path.endswith("/finish"):
            if self.finish_failures > 0:
                self.finish_failures -= 1
                return self._answer(path, 503)
            return self._answer(
                path,
                {
                    "status": "finished",
                    "settled": True,
                    "asset_units_drawn": str(json["units_used"]),
                    "fallback_units": "0",
                    "fallback_amount": "0",
                    "fallback_unpaid": "0",
                },
            )
        # POST /usages
        answer = self.usage_answer or {**json, "uid": str(uuid4())}
        return self._answer(path, answer)


@pytest.fixture(autouse=True)
def _module_loggers_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings.config_logger (dictConfig) disables loggers imported before it."""
    for name in (
        "apps.transcribe.realtime",
        "apps.transcribe.dictation_sub",
        "utils.billing.finance",
    ):
        monkeypatch.setattr(logging.getLogger(name), "disabled", False)


@pytest.fixture
def saas(monkeypatch: pytest.MonkeyPatch) -> FakeSaas:
    fake = FakeSaas()

    @asynccontextmanager
    async def client() -> AsyncGenerator[FakeSaas]:
        yield fake

    monkeypatch.setattr(finance.Settings, "finance_api_key", "test-key")
    monkeypatch.setattr(finance.Settings, "pricing", None, raising=False)
    monkeypatch.setattr(finance, "get_ufaas_client", client)
    monkeypatch.setattr(
        finance.UsageSchema,
        "model_validate",
        staticmethod(
            lambda body: SimpleNamespace(
                uid=body["uid"], amount=Decimal(str(body["amount"]))
            )
        ),
    )
    monkeypatch.setattr(dictation_sub, "FINISH_WAITS", (0.001, 0.001, 0.001))
    monkeypatch.setattr(finance, "COVERAGE_BACKOFF_SECONDS", 0.001)
    return fake


@pytest.fixture
def live(
    bridge: SimpleNamespace,
    saas: FakeSaas,
    monkeypatch: pytest.MonkeyPatch,
    db: None,
) -> SimpleNamespace:
    """Return the realtime bridge with its real metering and a user with coins."""
    user = SimpleNamespace(
        uid=f"user-{uuid4()}", tenant_id="tenant-1", workspace_id=None
    )
    saas.coins[user.uid] = Decimal(100)
    monkeypatch.setattr(realtime, "authenticate_websocket", lambda ws: user)
    monkeypatch.setattr(realtime, "meter_realtime_session", _real_meter)
    return SimpleNamespace(bridge=bridge, saas=saas, user=user, uid=user.uid)


async def run(client: FakeClient) -> None:
    await asyncio.wait_for(realtime.handle_realtime_session(client), timeout=5)
    await asyncio.wait_for(realtime.drain_after_finish(), timeout=5)
    await asyncio.wait_for(dictation_sub.drain(), timeout=5)


def a_session(live: SimpleNamespace, seconds: float = 1, **config: object) -> Client:
    """Return a client that sends ``seconds`` of audio and ends."""
    live.bridge.providers[SONIOX_URL].append(FakeProviderWs(soniox_script()))
    client = Client().config(**PCM_CONFIG, **config)
    return client.audio(*(frame(n % 200) for n in range(round(seconds * 10)))).end()


# --- sessions that are not a keyboard dictation ------------------------------


async def test_a_session_without_purpose_is_a_coin_session_as_before(
    live: SimpleNamespace,
) -> None:
    client = a_session(live)

    await run(client)

    assert client.of_type("finished")
    assert client.of_type("session") == []
    assert client.of_type("error") == []
    # saas is asked for the coin quota and for one coin usage, as before.
    assert [(m, path) for m, path, _ in live.saas.calls] == [
        ("GET", "/enrollments/quotas"),
        ("POST", "/usages"),
    ]
    [usage] = live.saas.usages
    assert usage == {
        "user_id": live.uid,
        "workspace_id": None,
        "enrollment_id": None,
        "asset": "coin",
        "amount": usage["amount"],
        "variant": finance.resource_variant,
        "meta_data": usage["meta_data"],
        "idempotency_key": "ai-toolkit:transcribe:task-1",
    }
    assert float(usage["amount"]) == pytest.approx(1.0 * PER_SECOND)
    assert "billing" not in live.bridge.persist.await_args.kwargs["session_meta"]


@pytest.mark.parametrize("purpose", ["meeting", "", 7, None, ["dictation"]])
async def test_an_unknown_purpose_is_ignored(
    live: SimpleNamespace, purpose: object
) -> None:
    client = a_session(live, purpose=purpose)

    await run(client)

    assert client.of_type("finished")
    assert client.of_type("session") == []
    assert live.saas.opened == []
    assert len(live.saas.usages) == 1


async def test_a_meeting_link_in_segments_mode_stays_a_coin_session(
    live: SimpleNamespace,
) -> None:
    client = a_session(
        live, purpose="dictation", attempt_id="meeting-1", attempt_mode="segments"
    )

    await run(client)

    assert client.of_type("session") == [
        {"type": "session", "billing": "coin", "reason": "attempt"}
    ]
    assert live.saas.opened == []
    [usage] = live.saas.usages
    assert usage["meta_data"]["attempt_id"] == "meeting-1"


async def test_without_billing_a_dictation_runs_as_before(
    bridge: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(finance.Settings, "finance_api_key", None)
    bridge.providers[SONIOX_URL].append(FakeProviderWs(soniox_script()))
    client = Client().config(**PCM_CONFIG, purpose="dictation")

    await run(client.audio(frame(1)).end())

    assert client.of_type("finished")
    assert client.of_type("session") == [
        {"type": "session", "billing": "coin", "reason": "unavailable"}
    ]
    assert bridge.meter.await_args.kwargs["subscription"] is None


# --- a dictation is a saas session -------------------------------------------


async def test_a_dictation_opens_reports_and_finishes_a_saas_session(
    live: SimpleNamespace, caplog: pytest.LogCaptureFixture
) -> None:
    client = a_session(live, purpose="dictation", attempt_id="dictation-1")

    with caplog.at_level(logging.INFO):
        await run(client)

    assert client.of_type("finished")
    assert client.sent[0] == {
        "type": "session",
        "billing": "subscription",
        "seconds_left": 3600,
    }
    [opened] = live.saas.opened
    assert opened == {
        "user_id": live.uid,
        "workspace_id": None,
        "asset": "dictation_seconds",
        "fallback": {
            "asset": "coin",
            "unit_price": str(round(PER_SECOND, 9)),
            "precheck_units": 60,
        },
        "meta_data": {"service": "transcribe", "realtime": True},
        # One dictation, its retries and its file are one saas operation.
        "operation_key": "dictation-1",
    }
    [(_, path, finish)] = [c for c in live.saas.calls if c[1].endswith("/finish")]
    saas_session = path.split("/")[2]
    assert finish["units_used"] == pytest.approx(1.0)
    assert finish["idempotency_key"] == f"ai-toolkit:rt-session:{saas_session}"
    assert finish["meta_data"]["service"] == "transcribe"
    assert finish["meta_data"]["task_uid"] == "task-1"
    assert finish["meta_data"]["attempt_id"] == "dictation-1"
    # saas charges it: this service records no usage and keeps no ledger.
    assert live.saas.usages == []
    assert await attempts.find(live.uid, "dictation-1") is None
    meta = live.bridge.persist.await_args.kwargs["session_meta"]
    assert meta["billing"] == "subscription"
    assert meta["saas_session_id"] == saas_session
    assert "dictation_sub.session_started" in caplog.text
    assert "dictation_sub.metered" in caplog.text
    assert "salam" not in caplog.text


async def test_a_dictation_without_an_attempt_names_no_operation(
    live: SimpleNamespace,
) -> None:
    await run(a_session(live, purpose="dictation"))

    assert "operation_key" not in live.saas.opened[0]


async def test_purpose_is_not_sent_to_the_provider(live: SimpleNamespace) -> None:
    provider = FakeProviderWs(soniox_script())
    live.bridge.providers[SONIOX_URL].append(provider)
    client = Client().config(**PCM_CONFIG, purpose="dictation")

    await run(client.audio(frame(1)).end())

    assert "purpose" not in provider.json_sent()[0]


@pytest.mark.parametrize(
    ("saas_reason", "app_reason"),
    [("no_units", "no_seconds"), ("session_limit", "session_limit")],
)
async def test_a_session_saas_puts_on_the_fallback_is_still_charged_by_saas(
    live: SimpleNamespace, saas_reason: str, app_reason: str
) -> None:
    live.saas.opens = {
        "billing": "fallback",
        "units_available": "0",
        "reason": saas_reason,
    }
    client = a_session(live, purpose="dictation")

    await run(client)

    assert client.of_type("finished")
    assert client.of_type("session") == [
        {"type": "session", "billing": "coin", "reason": app_reason}
    ]
    # saas charges the coins at its finish, at the price sent at the start.
    assert len(live.saas.finishes) == 1
    assert live.saas.usages == []
    assert live.bridge.persist.await_args.kwargs["session_meta"]["billing"] == "coin"


# --- saas cannot be asked: the coin path, as before --------------------------


@pytest.mark.parametrize(
    "failure", [503, httpx.ConnectError(DOWN)], ids=["503", "no-connection"]
)
async def test_when_saas_cannot_open_the_session_it_runs_on_coins(
    live: SimpleNamespace, caplog: pytest.LogCaptureFixture, failure: object
) -> None:
    live.saas.opens = failure
    client = a_session(live, purpose="dictation")

    with caplog.at_level(logging.WARNING):
        await run(client)

    assert client.of_type("finished")
    assert client.of_type("error") == []
    assert client.of_type("session") == [
        {"type": "session", "billing": "coin", "reason": "unavailable"}
    ]
    assert "dictation_sub.open_failed" in caplog.text
    assert live.saas.finishes == []
    [usage] = live.saas.usages
    assert usage["idempotency_key"] == "ai-toolkit:transcribe:task-1"


async def test_a_slow_saas_does_not_hold_the_dictation(
    live: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    live.saas.open_delay = 1.0
    monkeypatch.setattr(dictation_sub, "OPEN_TIMEOUT_SECONDS", 0.01)
    client = a_session(live, purpose="dictation")

    await run(client)

    assert client.of_type("finished")
    assert client.of_type("session")[0]["reason"] == "unavailable"
    assert len(live.saas.usages) == 1


async def test_a_session_saas_refuses_runs_on_coins_when_this_service_finds_coins(
    live: SimpleNamespace,
) -> None:
    live.saas.opens = {
        "billing": "refused",
        "units_available": "0",
        "reason": "no_units",
    }
    client = a_session(live, purpose="dictation")

    await run(client)

    assert client.of_type("finished")
    assert client.of_type("session")[0] == {
        "type": "session",
        "billing": "coin",
        "reason": "no_seconds",
    }
    assert len(live.saas.usages) == 1


# --- the coin pre-check ------------------------------------------------------


async def test_a_subscription_session_is_not_refused_for_having_no_coins(
    live: SimpleNamespace,
) -> None:
    live.saas.coins[live.uid] = Decimal(0)
    live.saas.opens = {
        "billing": "subscription",
        "units_available": "3600",
        "cap_units": "3600",
    }
    client = a_session(live, purpose="dictation")

    await run(client)

    assert client.of_type("error") == []
    assert client.of_type("finished")
    assert client.of_type("session")[0]["billing"] == "subscription"
    assert len(live.saas.finishes) == 1


@pytest.mark.parametrize(
    ("config", "answer"),
    [
        ({}, None),
        ({"purpose": "dictation"}, {"billing": "refused", "reason": "no_units"}),
        ({"purpose": "dictation"}, {"billing": "fallback", "reason": "no_units"}),
        ({"purpose": "dictation"}, 503),
    ],
    ids=["no-purpose", "saas-refuses", "saas-says-coins", "saas-down"],
)
async def test_no_coins_and_no_subscription_is_refused_as_before(
    live: SimpleNamespace, config: dict[str, object], answer: object
) -> None:
    live.saas.coins[live.uid] = Decimal(0)
    if answer is not None:
        live.saas.opens = answer
    client = Client().config(**PCM_CONFIG, **config).audio(frame(1)).end()

    await run(client)

    assert client.sent[-1]["error_code"] == "insufficient_quota"
    assert "coins" in client.sent[-1]["detail"]
    assert client.close_code == realtime.SONIOX_WS_CLOSE_PAYMENT_REQUIRED
    assert client.of_type("finished") == []
    assert live.bridge.connects == []
    live.bridge.persist.assert_not_awaited()
    assert live.saas.usages == []
    if isinstance(answer, dict) and answer["billing"] == "fallback":
        # The saas session that was opened is closed again, with 0 seconds.
        [closed] = live.saas.finishes
        assert closed["units_used"] == 0


async def test_no_coins_and_a_broken_config_is_refused_as_before(
    live: SimpleNamespace,
) -> None:
    live.saas.coins[live.uid] = Decimal(0)
    client = Client().text("not json")

    await run(client)

    [error] = client.of_type("error")
    assert error["error_code"] == "insufficient_quota"
    assert client.closed


async def test_no_coins_and_no_config_is_refused_after_a_short_wait(
    live: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    live.saas.coins[live.uid] = Decimal(0)
    monkeypatch.setattr(realtime, "NO_COINS_CONFIG_TIMEOUT_SECONDS", 0.05)
    client = Client()  # connects and sends nothing

    await asyncio.wait_for(realtime.handle_realtime_session(client), timeout=2)

    [error] = client.sent
    assert error["error_code"] == "insufficient_quota"
    assert client.close_code == realtime.SONIOX_WS_CLOSE_PAYMENT_REQUIRED


# --- the cap -----------------------------------------------------------------


async def test_a_capped_session_ends_when_its_seconds_are_used(
    live: SimpleNamespace, caplog: pytest.LogCaptureFixture
) -> None:
    live.saas.coins[live.uid] = Decimal(0)
    live.saas.opens = {
        "billing": "subscription",
        "units_available": "6",
        "cap_units": "6",
    }
    provider = FakeProviderWs(soniox_script())
    live.bridge.providers[SONIOX_URL].append(provider)
    client = Client().config(**PCM_CONFIG, purpose="dictation")
    # 10 s of audio and no end from the client.
    client.audio(*(frame(n % 200) for n in range(100)))

    with caplog.at_level(logging.INFO):
        await run(client)

    # The provider got the 6 s saas allows, not more.
    assert len(provider.audio()) == 60 * len(frame(0))
    assert client.of_type("final")
    [error] = client.of_type("error")
    assert error["error_code"] == "subscription_exhausted"
    assert error["retryable"] is False
    assert error["task_uid"] == "task-1"
    assert client.of_type("finished") == []
    assert client.close_code == realtime.SONIOX_WS_CLOSE_PAYMENT_REQUIRED
    kept = live.bridge.persist.await_args.kwargs
    assert kept["failure_reason"] is None
    assert kept["session_meta"]["end_reason"] == "subscription_exhausted"
    [finish] = live.saas.finishes
    assert finish["units_used"] == pytest.approx(6)
    assert "dictation_sub.exhausted" in caplog.text


async def test_a_session_without_a_cap_is_not_cut(live: SimpleNamespace) -> None:
    live.saas.opens = {"billing": "subscription", "units_available": "6"}
    provider = FakeProviderWs(soniox_script())
    live.bridge.providers[SONIOX_URL].append(provider)
    client = Client().config(**PCM_CONFIG, purpose="dictation")

    await run(client.audio(*(frame(n % 200) for n in range(100))).end())

    assert len(provider.audio()) == 100 * len(frame(0))
    assert client.of_type("finished")
    assert live.saas.finishes[0]["units_used"] == pytest.approx(10)


# --- heartbeats --------------------------------------------------------------


def a_long_session(live: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> Client:
    """Return a 1 s session that stays open long enough for heartbeats."""
    monkeypatch.setattr(dictation_sub, "HEARTBEAT_SECONDS", 0.02)
    live.bridge.providers[SONIOX_URL].append(
        FakeProviderWs(soniox_script(finish_delay=0.2))
    )
    client = Client().config(**PCM_CONFIG, purpose="dictation")
    return client.audio(*(frame(n) for n in range(10))).end()


async def test_heartbeats_report_the_seconds_used(
    live: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = a_long_session(live, monkeypatch)

    await run(client)

    assert client.of_type("finished")
    assert len(live.saas.heartbeats) >= 2
    assert {beat["units_used"] for beat in live.saas.heartbeats} == {1.0}
    # They stop when the audio is over: the last call is the finish.
    assert live.saas.calls[-1][1].endswith("/finish")
    count = len(live.saas.heartbeats)
    await _real_sleep(0.1)
    assert len(live.saas.heartbeats) == count


async def test_a_heartbeat_that_answers_fallback_moves_the_session_to_coins(
    live: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Its slot was taken by another session of the user.
    live.saas.beats = [
        {"status": "open", "billing": "subscription"},
        {"status": "open", "billing": "fallback", "cap_units": None},
    ]
    client = a_long_session(live, monkeypatch)

    await run(client)

    assert client.of_type("finished")
    assert client.of_type("error") == []
    assert client.of_type("session") == [
        {"type": "session", "billing": "subscription", "seconds_left": 3600},
        {"type": "session", "billing": "coin", "reason": "session_limit"},
    ]
    # saas still charges it (seconds up to the switch, coins after).
    assert len(live.saas.finishes) == 1
    assert live.saas.usages == []
    assert live.bridge.persist.await_args.kwargs["session_meta"]["billing"] == "coin"


async def test_a_heartbeat_can_set_a_cap_that_ends_the_session(
    live: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Moved to the fallback and the fallback cannot pay: saas caps the session
    # at the seconds it has used.
    live.saas.beats = [{"status": "open", "billing": "fallback", "cap_units": "0.5"}]
    monkeypatch.setattr(dictation_sub, "HEARTBEAT_SECONDS", 0.02)
    provider = FakeProviderWs(soniox_script())
    live.bridge.providers[SONIOX_URL].append(provider)
    client = Client().config(**PCM_CONFIG, purpose="dictation")
    client.audio(*(frame(n) for n in range(5)))

    async def more_audio() -> None:
        await _real_sleep(0.1)
        client.audio(*(frame(n) for n in range(20)))

    feeding = asyncio.create_task(more_audio())
    await run(client)
    await feeding

    assert client.of_type("error")[0]["error_code"] == "subscription_exhausted"
    assert client.close_code == realtime.SONIOX_WS_CLOSE_PAYMENT_REQUIRED
    assert len(provider.audio()) == 6 * len(frame(0))


async def test_a_session_that_is_over_on_the_server_stops_its_heartbeats(
    live: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    live.saas.beats = [{"status": "finished", "billing": "subscription"}]
    client = a_long_session(live, monkeypatch)

    with caplog.at_level(logging.WARNING):
        await run(client)

    assert client.of_type("finished")
    assert len(live.saas.heartbeats) == 1
    assert "dictation_sub.session_over" in caplog.text
    # The finish is still sent; saas answers with what it settled.
    assert len(live.saas.finishes) == 1


async def test_a_failing_heartbeat_does_not_end_the_session(
    live: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    live.saas.beats = [httpx.ConnectError(DOWN)]
    client = a_long_session(live, monkeypatch)

    with caplog.at_level(logging.WARNING):
        await run(client)

    assert client.of_type("finished")
    assert client.of_type("error") == []
    assert "dictation_sub.heartbeat_failed" in caplog.text
    assert len(live.saas.heartbeats) >= 2
    assert len(live.saas.finishes) == 1


# --- the finish --------------------------------------------------------------


async def test_a_finish_that_fails_is_sent_again_with_the_same_key(
    live: SimpleNamespace,
) -> None:
    live.saas.finish_failures = 2
    client = a_session(live, purpose="dictation")

    await run(client)

    assert client.of_type("finished")
    finishes = live.saas.finishes
    assert len(finishes) == 3
    assert len({f["idempotency_key"] for f in finishes}) == 1
    assert {f["units_used"] for f in finishes} == {1.0}
    assert live.saas.usages == []


async def test_a_finish_that_never_arrives_is_reported_and_charges_nothing_here(
    live: SimpleNamespace, caplog: pytest.LogCaptureFixture
) -> None:
    live.saas.finish_failures = 99
    client = a_session(live, purpose="dictation")

    with caplog.at_level(logging.WARNING):
        await run(client)

    # The user has the text; saas settles the session from its last
    # heartbeat when its lease is over.
    assert client.of_type("finished")
    assert len(live.saas.finishes) == len(dictation_sub.FINISH_WAITS) + 1
    assert "dictation_sub.finish_failed" in caplog.text
    assert live.saas.usages == []


async def test_a_failed_session_is_closed_with_no_seconds(
    live: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def our_own_bug(_: object) -> None:
        raise RuntimeError

    monkeypatch.setattr(realtime, "_stream_with_failover", our_own_bug)
    client = Client().config(**PCM_CONFIG, purpose="dictation")

    await run(client.audio(frame(1)).end())

    # A failed session is never billed; its saas session is closed so that
    # its slot is free at once.
    assert client.of_type("error")
    [closed] = live.saas.finishes
    assert closed["units_used"] == 0
    assert live.saas.usages == []


# --- the file of a dictation -------------------------------------------------


def file_meta(
    attempt: str | None = "dictation-1", **extra: object
) -> dict[str, object]:
    meta: dict[str, object] = {
        "service": "transcribe",
        "provider": "soniox",
        "task_uid": f"batch-{uuid4()}",
        "audio_duration_ms": 40_000,
        **extra,
    }
    if attempt:
        meta["attempt_id"] = attempt
    return meta


async def test_the_file_of_a_saas_dictation_is_charged_as_a_part_of_its_operation(
    saas: FakeSaas, db: None
) -> None:
    saas.operations.add("dictation-1")
    price = finance.estimate_transcribe_cost(minutes=40 / 60)
    meta = file_meta(transcription_cost=price)

    usage = await finance.meter_cost("user-1", price + 3.0, meta_data=meta)

    [asked] = [params for m, path, params in saas.calls if m == "GET"]
    assert asked == {"asset": "dictation_seconds", "user_id": "user-1"}
    [sent] = saas.usages
    # The full price and what the usage measures: saas charges what is not
    # paid yet. This service's own attempt ledger is not used.
    assert float(sent["amount"]) == pytest.approx(price + 3.0)
    assert sent["operation_key"] == "dictation-1"
    assert sent["operation_asset"] == "dictation_seconds"
    assert float(sent["units"]) == pytest.approx(40)
    assert float(sent["units_amount"]) == pytest.approx(price)
    assert sent["idempotency_key"] == f"ai-toolkit:transcribe:{meta['task_uid']}"
    assert float(usage.amount) == pytest.approx(price + 3.0)
    assert await attempts.find("user-1", "dictation-1") is None


async def test_a_file_its_operation_covers_in_full_costs_nothing(
    saas: FakeSaas, db: None
) -> None:
    saas.operations.add("dictation-1")
    saas.usage_answer = {"uid": None, "amount": "0", "consumptions": []}

    usage = await finance.meter_cost("user-1", 0.8, meta_data=file_meta())

    # The caller records 0 on its task.
    assert usage.uid is None
    assert float(usage.amount) == pytest.approx(0)


@pytest.mark.parametrize("case", ["not-kept", "no-route", "segments", "no-duration"])
async def test_a_file_of_any_other_attempt_is_charged_as_before(
    saas: FakeSaas, db: None, case: str
) -> None:
    attempt = f"attempt-{uuid4()}"
    meta = file_meta(attempt)
    if case == "no-route":
        # saas without the sessions (not deployed yet) keeps no operations.
        saas.operations.add(attempt)
        saas.coverage_missing = True
    if case == "segments":
        saas.operations.add(attempt)
        meta["attempt_mode"] = "segments"
    if case == "no-duration":
        saas.operations.add(attempt)
        del meta["audio_duration_ms"]

    await finance.meter_cost("user-1", 0.8, meta_data=meta)

    [sent] = saas.usages
    assert not {"operation_key", "operation_asset", "units", "units_amount"} & set(sent)
    # This service's attempt ledger counts it, as before.
    ledger = await attempts.find("user-1", attempt)
    assert ledger["charged"] == pytest.approx(0.8)


async def test_a_charge_without_an_attempt_does_not_ask_saas_anything_more(
    saas: FakeSaas,
) -> None:
    await finance.meter_cost("user-1", 0.8, meta_data=file_meta(attempt=None))

    assert [(m, path) for m, path, _ in saas.calls] == [("POST", "/usages")]
    assert "operation_key" not in saas.usages[0]


# --- review of the thin client (2026-11-16) ----------------------------------


def _failures() -> float:
    return sum(
        finance.METER_FAILURES.value(reason=reason)
        for reason in finance.METER_FAILURE_REASONS
    )


async def test_a_saas_session_that_opens_after_the_timeout_is_closed(
    live: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    # saas answers after this service gave up waiting: the session exists
    # there and would hold a slot (and reserved seconds) for 90 s.
    live.saas.open_delay = 0.2
    monkeypatch.setattr(dictation_sub, "OPEN_TIMEOUT_SECONDS", 0.01)
    client = a_session(live, purpose="dictation")

    await run(client)
    await _real_sleep(0.3)
    await dictation_sub.drain()

    # The dictation ran on coins, as before ...
    assert client.of_type("session")[0]["reason"] == "unavailable"
    assert len(live.saas.usages) == 1
    # ... and the late saas session was closed with 0 seconds.
    [(_, path, closed)] = [c for c in live.saas.calls if c[1].endswith("/finish")]
    assert closed["units_used"] == 0
    assert path.startswith("/sessions/saas-")


async def test_case_a_an_attempt_in_this_services_ledger_stays_there(
    live: SimpleNamespace,
) -> None:
    # A: the first live link was a coin link of this service (an older app,
    # or saas was not reachable). The attempt is in this service's ledger.
    await run(a_session(live, 2, attempt_id="dictation-a"))
    assert (await attempts.find(live.uid, "dictation-a"))["charged"] > 0
    live.bridge.persist.return_value = (SimpleNamespace(uid="task-2"), None, None)

    # The retry declares the purpose. It must not become a saas operation.
    client = a_session(live, 2, purpose="dictation", attempt_id="dictation-a")
    await run(client)

    assert client.of_type("session") == [
        {"type": "session", "billing": "coin", "reason": "attempt"}
    ]
    assert live.saas.opened == []
    assert not any(path.endswith("/coverage") for _, path, _ in live.saas.calls)
    ledger = await attempts.find(live.uid, "dictation-a")
    assert len(ledger["parts"]) == 2
    # One attempt, charged once: the replay of the same 2 s adds nothing.
    assert len(live.saas.usages) == 1
    # And its file stays in this ledger too, although saas would keep it.
    live.saas.operations.add("dictation-a")
    await finance.meter_cost(live.uid, 0.5, meta_data=file_meta("dictation-a"))
    assert "operation_key" not in live.saas.usages[-1]


async def test_case_b_a_coin_link_of_an_operation_saas_keeps_goes_to_saas(
    live: SimpleNamespace,
) -> None:
    # B: saas keeps the dictation (an earlier link was a saas session). This
    # link could not open its saas session and runs on coins here.
    live.saas.operations.add("dictation-b")
    live.saas.opens = 503
    client = a_session(live, 2, purpose="dictation", attempt_id="dictation-b")

    await run(client)

    assert client.of_type("finished")
    [usage] = live.saas.usages
    # Its coin charge names the operation, at its full price: saas, the one
    # ledger of this dictation, charges what is not paid yet.
    assert usage["operation_key"] == "dictation-b"
    assert usage["operation_asset"] == "dictation_seconds"
    assert float(usage["units"]) == pytest.approx(2)
    assert float(usage["amount"]) == pytest.approx(2 * PER_SECOND)
    assert usage["idempotency_key"] == "ai-toolkit:transcribe:task-1"
    assert await attempts.find(live.uid, "dictation-b") is None


async def test_an_older_apps_live_link_never_asks_saas_about_operations(
    live: SimpleNamespace,
) -> None:
    live.saas.operations.add("dictation-old")

    await run(a_session(live, attempt_id="dictation-old"))

    assert [(m, path) for m, path, _ in live.saas.calls] == [
        ("GET", "/enrollments/quotas"),
        ("POST", "/usages"),
    ]
    assert "operation_key" not in live.saas.usages[0]


async def test_case_c_a_failed_coverage_question_is_a_meter_failure(
    saas: FakeSaas, db: None
) -> None:
    # C: saas cannot say whether it keeps the dictation. Charging it in this
    # service's ledger would make two ledgers for one attempt.
    attempt = f"dictation-c-{uuid4()}"
    saas.coverage_fails = True
    before = _failures()

    with pytest.raises(httpx.ConnectError):
        await finance.meter_cost("user-1", 0.8, meta_data=file_meta(attempt))

    # Asked 3 times, nothing charged anywhere, and counted as not recorded.
    assert len([c for c in saas.calls if c[1].endswith("/coverage")]) == 3
    assert saas.usages == []
    assert await attempts.find("user-1", attempt) is None
    assert _failures() == before + 1

    # The same charge again, when saas answers: one ledger, charged once.
    saas.coverage_fails = False
    saas.operations.add(attempt)
    await finance.meter_cost("user-1", 0.8, meta_data=file_meta(attempt))
    assert saas.usages[-1]["operation_key"] == attempt


async def test_a_finish_that_never_arrives_is_counted_as_a_meter_failure(
    live: SimpleNamespace,
) -> None:
    live.saas.finish_failures = 99
    before = _failures()

    await run(a_session(live, purpose="dictation"))

    assert _failures() == before + 1


def test_the_finish_is_tried_for_most_of_the_saas_lease() -> None:
    # saas keeps the session's lease for 90 s: the tries cover a short saas
    # restart and end before the lease does.
    assert 40 <= sum(DEFAULT_FINISH_WAITS) <= 60


async def test_a_short_dictation_has_a_heartbeat_on_record(
    live: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Without one, saas would settle a session whose finish is lost at 0 s.
    monkeypatch.setattr(dictation_sub, "FIRST_HEARTBEAT_SECONDS", 0.02)
    monkeypatch.setattr(dictation_sub, "HEARTBEAT_SECONDS", 30.0)
    live.bridge.providers[SONIOX_URL].append(
        FakeProviderWs(soniox_script(finish_delay=0.2))
    )
    client = Client().config(**PCM_CONFIG, purpose="dictation")

    await run(client.audio(*(frame(n) for n in range(10))).end())

    assert [beat["units_used"] for beat in live.saas.heartbeats] == [1.0]
    assert dictation_sub.FIRST_HEARTBEAT_SECONDS < dictation_sub.HEARTBEAT_SECONDS


async def test_a_session_that_is_over_on_the_server_is_ended(
    live: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Its lease ran out and saas settled it: audio from now on is paid by
    # nothing, so the session ends, like at a cap.
    live.saas.beats = [{"status": "finished", "billing": "subscription"}]
    monkeypatch.setattr(dictation_sub, "HEARTBEAT_SECONDS", 0.02)
    monkeypatch.setattr(dictation_sub, "FIRST_HEARTBEAT_SECONDS", 0.02)
    provider = FakeProviderWs(soniox_script())
    live.bridge.providers[SONIOX_URL].append(provider)
    client = Client().config(**PCM_CONFIG, purpose="dictation")
    client.audio(*(frame(n) for n in range(5)))

    async def more_audio() -> None:
        await _real_sleep(0.15)
        client.audio(*(frame(n) for n in range(20)))

    feeding = asyncio.create_task(more_audio())
    await run(client)
    await feeding

    [error] = client.of_type("error")
    assert error["error_code"] == "session_over"
    assert error["retryable"] is True
    assert client.of_type("finished") == []
    assert len(provider.audio()) == 6 * len(frame(0))
    kept = live.bridge.persist.await_args.kwargs
    assert kept["failure_reason"] is None
    assert kept["session_meta"]["end_reason"] == "session_over"


async def test_the_usage_of_a_file_without_an_operation_is_as_on_main(
    saas: FakeSaas, db: None
) -> None:
    # The file charge names its transcription cost for operations only; a
    # usage that is no part of an operation has the same body as before.
    meta = file_meta(attempt=None, transcription_cost=0.5)

    await finance.meter_cost("user-1", 0.8, meta_data=meta)

    [sent] = saas.usages
    assert "transcription_cost" not in sent["meta_data"]
    assert set(sent) == {
        "user_id",
        "workspace_id",
        "enrollment_id",
        "asset",
        "amount",
        "variant",
        "meta_data",
        "idempotency_key",
    }


async def test_sessions_being_closed_are_waited_for_at_shutdown(
    saas: FakeSaas,
) -> None:
    from utils import lifecycle

    subscription = dictation_sub.Subscription(
        user_id="user-1",
        workspace_id=None,
        session_id="saas-closing",
        billing="subscription",
        seconds_left=60,
    )
    dictation_sub.abandon(subscription)
    lifecycle.request_shutdown()

    await asyncio.wait_for(realtime.run_after_finish_worker(), timeout=5)

    assert [f["units_used"] for f in saas.finishes] == [0]


@pytest.mark.parametrize(
    "answer",
    [
        httpx.Response(404, text="404 page not found"),
        httpx.Response(404, json={"detail": "Operation not found"}),
        httpx.Response(404, json=["Not Found"]),
        httpx.Response(404, content=b""),
    ],
    ids=["proxy-text", "another-detail", "not-an-object", "empty"],
)
async def test_a_404_that_is_not_saas_saying_it_has_no_sessions_is_a_failure(
    saas: FakeSaas, db: None, answer: httpx.Response
) -> None:
    # The proxy answers 404 in plain text while the saas router is absent (a
    # restart). saas may already have charged the live link of this
    # dictation: the file must not go to this service's ledger.
    attempt = f"dictation-404-{uuid4()}"
    saas.operations.add(attempt)
    saas.coverage_404 = answer
    before = _failures()

    with pytest.raises(httpx.HTTPStatusError):
        await finance.meter_cost("user-1", 0.8, meta_data=file_meta(attempt))

    assert len([c for c in saas.calls if c[1].endswith("/coverage")]) == 3
    assert saas.usages == []
    assert await attempts.find("user-1", attempt) is None
    assert _failures() == before + 1

    # saas is back: the same charge is a part of its operation.
    saas.coverage_404 = None
    await finance.meter_cost("user-1", 0.8, meta_data=file_meta(attempt))
    assert saas.usages[-1]["operation_key"] == attempt


async def test_fastapis_own_404_means_a_saas_without_sessions(
    saas: FakeSaas, db: None
) -> None:
    # A saas that does not have the sessions yet: this service's ledger, as
    # before, after one question.
    attempt = f"dictation-old-saas-{uuid4()}"
    saas.coverage_missing = True
    before = _failures()

    await finance.meter_cost("user-1", 0.8, meta_data=file_meta(attempt))

    assert len([c for c in saas.calls if c[1].endswith("/coverage")]) == 1
    assert "operation_key" not in saas.usages[0]
    assert (await attempts.find("user-1", attempt))["charged"] == pytest.approx(0.8)
    assert _failures() == before
