"""
Keyboard subscription (plan step S2): dictation sessions draw seconds.

A realtime session that says ``purpose: "dictation"`` is paid from the user's
``dictation_seconds`` when the user has seconds left and fewer than two live
subscription sessions. Everything else is a coin session, exactly as before.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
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
    run,
    soniox_script,
)
from utils.billing import finance

pytestmark = pytest.mark.unit

SECONDS = dictation_sub.ASSET
# Soniox at the default price: 1 coin a minute with a 1.2 markup.
PER_SECOND = 1.2 / 60
# The bridge fixture: providers, persistence and uploads are faked.
bridge = bridge_tests.bridge
_real_meter = realtime.meter_realtime_session
_real_sleep = asyncio.sleep


class FakeSaas:
    """
    saas quotas and usages: a usage above the balance is refused (402).

    Like saas, a workspace has its own pool, and a usage in a workspace takes
    from that pool first and then from the user's personal one. A workspace
    that is the user's own id is the personal pool.
    """

    def __init__(self) -> None:
        self.balances: dict[tuple[str, str], Decimal] = {}
        self.gets: list[dict[str, Any]] = []
        self.posts: list[dict[str, Any]] = []
        self.usages: dict[str, dict[str, Any]] = {}
        self.by_key: dict[str, str] = {}
        self.fail_quota: dict[str, Exception | int] = {}
        # How many reads of an asset fail before they work again.
        self.fail_quota_times: dict[str, int] = {}
        self.fail_usage: dict[str, int] = {}
        self.fail_usage_times: dict[str, int] = {}
        # How many usages of an asset are recorded but answered with a 503
        # (the response is lost on its way back).
        self.lose_response_times: dict[str, int] = {}
        self.overdue: set[tuple[str, str]] = set()
        # The personal read also returns the workspace's enrollments (a team
        # pack this user bought): the two reads count the same seconds.
        self.personal_read_includes_workspace = False
        # Runs before a usage is recorded (another session spending first).
        self.before_post: Any = None

    def give(self, owner: str, asset: str, amount: float) -> None:
        self.balances[owner, asset] = Decimal(str(amount))

    def left(self, owner: str, asset: str) -> float:
        return float(self.balances.get((owner, asset), Decimal(0)))

    @staticmethod
    def _pools(user_id: str, workspace_id: str | None) -> list[str]:
        if workspace_id and workspace_id != user_id:
            return [workspace_id, user_id]
        return [user_id]

    def _quota_failure(self, asset: str) -> Exception | int | None:
        if self.fail_quota_times.get(asset, 0) > 0:
            self.fail_quota_times[asset] -= 1
            return 503
        return self.fail_quota.get(asset)

    async def get(self, path: str, params: dict[str, Any]) -> httpx.Response:
        request = httpx.Request("GET", f"https://saas.test{path}")
        self.gets.append(dict(params))
        asset = params["asset"]
        failure = self._quota_failure(asset)
        if isinstance(failure, Exception):
            raise failure
        if failure:
            return httpx.Response(failure, json={}, request=request)
        user_id = params["user_id"]
        owner = self._pools(user_id, params.get("workspace_id"))[0]
        left = self.balances.get((owner, asset), Decimal(0))
        if self.personal_read_includes_workspace and owner == user_id:
            left = sum(
                (v for (o, a), v in self.balances.items() if a == asset), Decimal(0)
            )
        overdue = (owner, asset) in self.overdue
        return httpx.Response(
            200,
            json={
                "asset": asset,
                "quota": "0" if overdue else str(left),
                "available": "0" if overdue else str(left),
                "leftover": str(left),
                "billing_mode": "prepaid",
                "overdue": overdue,
            },
            request=request,
        )

    async def post(self, path: str, json: dict[str, Any]) -> httpx.Response:
        request = httpx.Request("POST", f"https://saas.test{path}")
        self.posts.append(json)
        if self.before_post is not None:
            hook, self.before_post = self.before_post, None
            hook(json)
        status, body = self._answer(json)
        return httpx.Response(status, json=body, request=request)

    def _refusal(self, asset: str) -> int | None:
        if self.fail_usage_times.get(asset, 0) > 0:
            self.fail_usage_times[asset] -= 1
            return 503
        return self.fail_usage.get(asset)

    def _answer(self, json: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        asset = json["asset"]
        if status := self._refusal(asset):
            return status, {}
        lost = self.lose_response_times.get(asset, 0) > 0
        if lost:
            self.lose_response_times[asset] -= 1
        key = json.get("idempotency_key")
        usage = self.usages[self.by_key[key]] if key in self.by_key else None
        if usage is None:
            usage = self._record(json)
        if usage is None:
            return 402, {"error_code": "insufficient_enrollment"}
        # A lost answer: the usage is recorded, the caller sees a 503.
        return (503, {}) if lost else (200, usage)

    def _record(self, json: dict[str, Any]) -> dict[str, Any] | None:
        """Record the usage; None when the pools do not hold the amount."""
        asset = json["asset"]
        pools = [
            (owner, asset)
            for owner in self._pools(json["user_id"], json.get("workspace_id"))
        ]
        rest = Decimal(str(json["amount"]))
        have = sum((self.balances.get(pool, Decimal(0)) for pool in pools), Decimal(0))
        if rest > have:
            return None
        for pool in pools:
            take = min(rest, self.balances.get(pool, Decimal(0)))
            if take > 0:
                self.balances[pool] -= take
                rest -= take
        uid = str(uuid4())
        usage = {**json, "uid": uid}
        self.usages[uid] = usage
        if json.get("idempotency_key"):
            self.by_key[json["idempotency_key"]] = uid
        return usage

    def recorded(self, user_id: str, asset: str) -> list[dict[str, Any]]:
        return [
            u
            for u in self.usages.values()
            if u["user_id"] == user_id and u["asset"] == asset
        ]

    def total(self, user_id: str, asset: str) -> float:
        return float(
            sum(Decimal(str(u["amount"])) for u in self.recorded(user_id, asset))
        )

    def quota_reads(self, asset: str) -> int:
        return sum(1 for params in self.gets if params["asset"] == asset)


@pytest.fixture(autouse=True)
def _module_loggers_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings.config_logger (dictConfig) disables loggers imported before it."""
    for name in (
        "apps.transcribe.realtime",
        "apps.transcribe.dictation_sub",
        "utils.billing.finance",
        "utils.billing.attempt_seconds",
    ):
        monkeypatch.setattr(logging.getLogger(name), "disabled", False)


@pytest.fixture
async def leases(db: None) -> Any:
    """Each test starts with no leases (the test database is shared)."""
    from utils.billing import attempt_seconds

    collection = dictation_sub._leases()
    await collection.delete_many({})
    # Open claims of other tests would be picked up by the reconcile pass.
    await attempt_seconds._records().delete_many({})
    return collection


@pytest.fixture
def saas(monkeypatch: pytest.MonkeyPatch, leases: Any) -> FakeSaas:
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
                uid=body["uid"],
                amount=Decimal(str(body["amount"])),
                asset=body["asset"],
            )
        ),
    )
    return fake


def a_user(workspace_id: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        uid=f"user-{uuid4()}", tenant_id="tenant-1", workspace_id=workspace_id
    )


@pytest.fixture
def live(bridge: Any, saas: FakeSaas, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Return the realtime bridge with its real metering and a user with coins."""
    user = a_user()
    saas.give(user.uid, "coin", 100)
    monkeypatch.setattr(realtime, "authenticate_websocket", lambda ws: user)
    monkeypatch.setattr(realtime, "meter_realtime_session", _real_meter)
    return SimpleNamespace(bridge=bridge, saas=saas, user=user, uid=user.uid)


def a_session(live: Any, **config: object) -> FakeClient:
    """One second of audio that Soniox finishes normally."""
    live.bridge.providers[SONIOX_URL].append(FakeProviderWs(soniox_script()))
    client = FakeClient().config(**PCM_CONFIG, **config)
    return client.audio(*(frame(n) for n in range(10))).end()


async def meter(
    user: SimpleNamespace,
    seconds: float,
    *,
    subscription: dictation_sub.Subscription | None = None,
    task_uid: str | None = None,
) -> str:
    """Charge a live session the way the bridge does when it ends."""
    task_uid = task_uid or f"rt-{uuid4()}"
    await realtime.meter_realtime_session(
        user_id=user.uid,
        model="stt-rt",
        final_audio_proc_ms=None,
        total_audio_proc_ms=None,
        task_uid=task_uid,
        workspace_id=user.workspace_id,
        audio_duration_ms=seconds * 1000,
        subscription=subscription,
    )
    return task_uid


def a_subscription(user: SimpleNamespace, seconds_left: float = 0) -> Any:
    return dictation_sub.Subscription(
        user_id=user.uid,
        workspace_id=user.workspace_id,
        session_id=uuid4().hex[:16],
        slot=f"{user.uid}:0",
        seconds_left=seconds_left,
    )


# --- session start -----------------------------------------------------------


async def test_a_session_without_purpose_is_a_coin_session_as_before(live: Any) -> None:
    live.saas.give(live.uid, SECONDS, 3600)
    client = a_session(live)

    await run(client)

    assert client.of_type("finished")
    assert client.of_type("session") == []
    assert client.of_type("error") == []
    # The subscription was not even looked at, and no lease was taken.
    assert live.saas.quota_reads(SECONDS) == 0
    assert live.saas.left(live.uid, SECONDS) == 3600
    [usage] = live.saas.recorded(live.uid, "coin")
    assert float(usage["amount"]) == pytest.approx(1.0 * PER_SECOND)
    assert usage["idempotency_key"] == "ai-toolkit:transcribe:task-1"
    assert "billing" not in usage["meta_data"]
    assert live.bridge.persist.await_args.kwargs["session_meta"].get("billing") is None


async def test_a_dictation_session_with_seconds_is_paid_from_the_subscription(
    live: Any, leases: Any, caplog: pytest.LogCaptureFixture
) -> None:
    live.saas.give(live.uid, SECONDS, 3600)
    client = a_session(live, purpose="dictation")

    with caplog.at_level(logging.INFO):
        await run(client)

    assert client.of_type("finished")
    assert client.of_type("session") == [
        {"type": "session", "billing": "subscription", "seconds_left": 3600}
    ]
    # The session message comes before any text.
    assert client.sent[0]["type"] == "session"
    [usage] = live.saas.recorded(live.uid, SECONDS)
    assert float(usage["amount"]) == pytest.approx(1.0)
    assert usage["idempotency_key"] == "ai-toolkit:transcribe:task-1:dictation_seconds"
    assert usage["meta_data"]["service"] == "transcribe"
    assert usage["meta_data"]["realtime"] is True
    assert usage["meta_data"]["billing"] == "subscription"
    assert live.saas.recorded(live.uid, "coin") == []
    assert live.saas.left(live.uid, "coin") == 100
    # "purpose" is ours: it never reaches the provider.
    sent_config = live.bridge.persist.await_args.kwargs
    assert sent_config["session_meta"]["billing"] == "subscription"
    # The lease is given back when the session ends.
    assert await leases.count_documents({"user_id": live.uid}) == 0
    text = caplog.text
    assert "dictation_sub.session_started" in text
    assert "seconds_left=3600" in text
    assert "leases=1" in text
    assert "dictation_sub.metered" in text
    assert "salam" not in text


async def test_purpose_is_not_sent_to_the_provider(live: Any) -> None:
    live.saas.give(live.uid, SECONDS, 60)
    provider = FakeProviderWs(soniox_script())
    live.bridge.providers[SONIOX_URL].append(provider)
    client = FakeClient().config(**PCM_CONFIG, purpose="dictation")

    await run(client.audio(frame(1)).end())

    assert "purpose" not in provider.json_sent()[0]


async def test_no_seconds_left_is_a_coin_session(live: Any, leases: Any) -> None:
    live.saas.give(live.uid, SECONDS, 0)
    client = a_session(live, purpose="dictation")

    await run(client)

    assert client.of_type("finished")
    assert client.of_type("session") == [
        {"type": "session", "billing": "coin", "reason": "no_seconds"}
    ]
    assert live.saas.recorded(live.uid, SECONDS) == []
    [usage] = live.saas.recorded(live.uid, "coin")
    assert float(usage["amount"]) == pytest.approx(1.0 * PER_SECOND)
    assert usage["idempotency_key"] == "ai-toolkit:transcribe:task-1"
    assert await leases.count_documents({}) == 0


async def test_a_third_session_at_the_same_time_is_a_coin_session(
    live: Any, leases: Any, caplog: pytest.LogCaptureFixture
) -> None:
    live.saas.give(live.uid, SECONDS, 3600)
    assert await dictation_sub.take_lease(live.uid, "first")
    assert await dictation_sub.take_lease(live.uid, "second")
    client = a_session(live, purpose="dictation")

    with caplog.at_level(logging.INFO):
        await run(client)

    assert client.of_type("finished")
    assert client.of_type("session") == [
        {"type": "session", "billing": "coin", "reason": "session_limit"}
    ]
    assert "dictation_sub.limit_reached" in caplog.text
    assert live.saas.recorded(live.uid, SECONDS) == []
    assert len(live.saas.recorded(live.uid, "coin")) == 1
    # The two running sessions keep their leases.
    assert await leases.count_documents({"user_id": live.uid}) == 2


@pytest.mark.parametrize(
    "failure", [503, httpx.ConnectError("saas is down")], ids=["503", "no-connection"]
)
async def test_a_saas_error_while_deciding_is_a_coin_session(
    live: Any, caplog: pytest.LogCaptureFixture, failure: Exception | int
) -> None:
    live.saas.give(live.uid, SECONDS, 3600)
    live.saas.fail_quota[SECONDS] = failure
    client = a_session(live, purpose="dictation")

    with caplog.at_level(logging.WARNING):
        await run(client)

    assert client.of_type("finished")
    assert client.of_type("error") == []
    assert client.of_type("session") == [
        {"type": "session", "billing": "coin", "reason": "unavailable"}
    ]
    assert "dictation_sub.decide_failed" in caplog.text
    assert live.saas.recorded(live.uid, SECONDS) == []
    assert len(live.saas.recorded(live.uid, "coin")) == 1


async def test_a_mongo_error_while_taking_the_lease_is_a_coin_session(
    live: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    live.saas.give(live.uid, SECONDS, 3600)

    async def broken(*_: object, **__: object) -> None:
        raise ConnectionError

    monkeypatch.setattr(dictation_sub, "take_lease", broken)
    client = a_session(live, purpose="dictation")

    with caplog.at_level(logging.WARNING):
        await run(client)

    assert client.of_type("finished")
    assert client.of_type("session")[0]["billing"] == "coin"
    assert "dictation_sub.decide_failed" in caplog.text
    assert live.saas.recorded(live.uid, SECONDS) == []
    assert len(live.saas.recorded(live.uid, "coin")) == 1


async def test_a_slow_saas_while_deciding_is_a_coin_session(
    live: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    live.saas.give(live.uid, SECONDS, 3600)

    async def slow(*_: object, **__: object) -> float:
        await _real_sleep(1)
        return 3600.0

    monkeypatch.setattr(dictation_sub, "seconds_left", slow)
    monkeypatch.setattr(dictation_sub, "DECIDE_TIMEOUT_SECONDS", 0.01)
    client = a_session(live, purpose="dictation")

    await run(client)

    assert client.of_type("finished")
    assert client.of_type("session")[0] == {
        "type": "session",
        "billing": "coin",
        "reason": "unavailable",
    }
    assert len(live.saas.recorded(live.uid, "coin")) == 1


async def test_a_meeting_link_in_segments_mode_stays_on_coins(
    live: Any, leases: Any
) -> None:
    live.saas.give(live.uid, SECONDS, 3600)
    client = a_session(
        live, purpose="dictation", attempt_id="meeting-1", attempt_mode="segments"
    )

    await run(client)

    assert client.of_type("finished")
    assert client.of_type("session") == [
        {"type": "session", "billing": "coin", "reason": "attempt"}
    ]
    assert live.saas.quota_reads(SECONDS) == 0
    assert live.saas.recorded(live.uid, SECONDS) == []
    [usage] = live.saas.recorded(live.uid, "coin")
    assert usage["meta_data"]["attempt_id"] == "meeting-1"
    assert usage["meta_data"]["attempt_mode"] == "segments"
    assert await leases.count_documents({}) == 0


async def test_a_keyboard_dictation_with_an_attempt_is_a_subscription_session(
    live: Any, leases: Any
) -> None:
    # The keyboard names every dictation (attempt_id) and sends no mode.
    from utils.billing import attempts

    live.saas.give(live.uid, SECONDS, 3600)
    client = a_session(live, purpose="dictation", attempt_id="dictation-1")

    await run(client)

    assert client.of_type("finished")
    assert client.of_type("session") == [
        {"type": "session", "billing": "subscription", "seconds_left": 3600}
    ]
    [usage] = live.saas.recorded(live.uid, SECONDS)
    assert float(usage["amount"]) == pytest.approx(1.0)
    assert usage["meta_data"]["attempt_id"] == "dictation-1"
    assert live.saas.recorded(live.uid, "coin") == []
    # Seconds never enter the attempt ledger: it counts coins.
    assert await attempts._ledger().count_documents({"user_id": live.uid}) == 0
    assert await leases.count_documents({"user_id": live.uid}) == 0


async def test_a_keyboard_attempt_without_seconds_is_charged_as_before(
    live: Any,
) -> None:
    from utils.billing import attempts

    live.saas.give(live.uid, SECONDS, 0)
    client = a_session(live, purpose="dictation", attempt_id="dictation-1")

    await run(client)

    assert client.of_type("session") == [
        {"type": "session", "billing": "coin", "reason": "no_seconds"}
    ]
    [usage] = live.saas.recorded(live.uid, "coin")
    assert float(usage["amount"]) == pytest.approx(1.0 * PER_SECOND)
    ledger = await attempts._ledger().find_one({"user_id": live.uid})
    assert ledger["attempt_id"] == "dictation-1"
    assert ledger["charged"] == pytest.approx(1.0 * PER_SECOND)


@pytest.mark.parametrize("purpose", ["meeting", "", 7, None, ["dictation"]])
async def test_an_unknown_purpose_is_ignored(live: Any, purpose: object) -> None:
    live.saas.give(live.uid, SECONDS, 3600)
    client = a_session(live, purpose=purpose)

    await run(client)

    assert client.of_type("finished")
    assert client.of_type("error") == []
    assert client.of_type("session") == []
    assert live.saas.quota_reads(SECONDS) == 0
    assert len(live.saas.recorded(live.uid, "coin")) == 1


async def test_without_billing_a_dictation_session_runs_as_before(
    bridge: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No finance key (development): nothing is read from saas.
    monkeypatch.setattr(finance.Settings, "finance_api_key", None)
    bridge.providers[SONIOX_URL].append(FakeProviderWs(soniox_script()))
    client = FakeClient().config(**PCM_CONFIG, purpose="dictation")

    await run(client.audio(frame(1)).end())

    assert client.of_type("finished")
    assert client.of_type("session") == [
        {"type": "session", "billing": "coin", "reason": "unavailable"}
    ]
    assert bridge.meter.await_args.kwargs["subscription"] is None


# --- the coin pre-check ------------------------------------------------------


async def test_a_subscription_session_is_not_refused_for_having_no_coins(
    live: Any,
) -> None:
    live.saas.give(live.uid, "coin", 0)
    live.saas.give(live.uid, SECONDS, 3600)
    client = a_session(live, purpose="dictation")

    await run(client)

    assert client.of_type("error") == []
    assert client.of_type("finished")
    assert client.of_type("session")[0]["billing"] == "subscription"
    assert live.saas.total(live.uid, SECONDS) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "config",
    [{}, {"purpose": "dictation"}, {"purpose": "dictation", "attempt_id": "a-1"}],
    ids=["no-purpose", "no-seconds", "keyboard-attempt-no-seconds"],
)
async def test_no_coins_and_no_subscription_is_refused_as_before(
    live: Any, leases: Any, config: dict[str, object]
) -> None:
    live.saas.give(live.uid, "coin", 0)
    client = FakeClient().config(**PCM_CONFIG, **config).audio(frame(1)).end()

    await run(client)

    [error] = client.of_type("error")
    assert error["error_code"] == "insufficient_quota"
    assert "coins" in error["detail"]
    assert client.closed
    assert client.of_type("finished") == []
    assert live.bridge.connects == []
    live.bridge.persist.assert_not_awaited()
    assert live.saas.posts == []
    assert await leases.count_documents({}) == 0


async def test_no_coins_and_a_broken_config_is_refused_as_before(live: Any) -> None:
    live.saas.give(live.uid, "coin", 0)
    client = FakeClient().text("not json")

    await run(client)

    [error] = client.of_type("error")
    assert error["error_code"] == "insufficient_quota"
    assert client.closed


async def test_no_coins_and_the_session_limit_is_refused_with_its_reason(
    live: Any,
) -> None:
    live.saas.give(live.uid, "coin", 0)
    live.saas.give(live.uid, SECONDS, 3600)
    await dictation_sub.take_lease(live.uid, "first")
    await dictation_sub.take_lease(live.uid, "second")
    client = FakeClient().config(**PCM_CONFIG, purpose="dictation").audio(frame(1))

    await run(client.end())

    assert [m["type"] for m in client.sent] == ["session", "error"]
    assert client.sent[0]["reason"] == "session_limit"
    assert client.sent[1]["error_code"] == "insufficient_quota"


# --- leases ------------------------------------------------------------------


async def test_only_two_of_many_simultaneous_starts_get_a_lease(leases: Any) -> None:
    user_id = a_user().uid

    slots = await asyncio.gather(
        *(dictation_sub.take_lease(user_id, f"s-{n}") for n in range(8))
    )

    assert len([slot for slot in slots if slot]) == 2
    assert await dictation_sub.live_leases(user_id) == 2
    # Another user is not affected.
    assert await dictation_sub.take_lease(a_user().uid, "other")


async def test_a_released_lease_is_free_again(leases: Any) -> None:
    user_id = a_user().uid
    first = await dictation_sub.take_lease(user_id, "s-1")
    await dictation_sub.take_lease(user_id, "s-2")
    assert await dictation_sub.take_lease(user_id, "s-3") is None

    await dictation_sub.release_lease(first, "s-1")

    assert await dictation_sub.take_lease(user_id, "s-3") == first
    assert await dictation_sub.live_leases(user_id) == 2


async def test_an_expired_lease_does_not_count_and_is_taken_over(leases: Any) -> None:
    user_id = a_user().uid
    long_ago = datetime.now(UTC) - timedelta(minutes=10)
    first = await dictation_sub.take_lease(user_id, "dead-1", now=long_ago)
    await dictation_sub.take_lease(user_id, "dead-2", now=long_ago)

    assert await dictation_sub.live_leases(user_id) == 0
    assert await dictation_sub.take_lease(user_id, "s-1") == first
    assert await dictation_sub.take_lease(user_id, "s-2")
    assert await dictation_sub.take_lease(user_id, "s-3") is None
    # The session whose lease was taken over cannot renew or release it.
    assert await dictation_sub.renew_lease(first, "dead-1") is False
    await dictation_sub.release_lease(first, "dead-1")
    assert await dictation_sub.live_leases(user_id) == 2


async def test_a_renewed_lease_lives_longer(leases: Any) -> None:
    user_id = a_user().uid
    almost_over = datetime.now(UTC) - timedelta(seconds=dictation_sub.LEASE_SECONDS - 1)
    slot = await dictation_sub.take_lease(user_id, "s-1", now=almost_over)
    before = (await leases.find_one({"_id": slot}))["lease_until"]

    assert await dictation_sub.renew_lease(slot, "s-1") is True

    after = (await leases.find_one({"_id": slot}))["lease_until"]
    assert after - before > timedelta(seconds=dictation_sub.LEASE_SECONDS - 5)
    row = await leases.find_one({"_id": slot})
    assert row["user_id"] == user_id
    assert row["session_id"] == "s-1"


async def test_the_lease_is_renewed_while_the_session_runs(
    live: Any, leases: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    live.saas.give(live.uid, SECONDS, 3600)
    monkeypatch.setattr(dictation_sub, "RENEW_SECONDS", 0.01)
    renewed: list[str] = []
    seen_while_running: list[int] = []
    renew = dictation_sub.renew_lease

    async def counting(slot: str, session_id: str) -> bool:
        renewed.append(slot)
        seen_while_running.append(await leases.count_documents({"user_id": live.uid}))
        return await renew(slot, session_id)

    monkeypatch.setattr(dictation_sub, "renew_lease", counting)
    live.bridge.providers[SONIOX_URL].append(
        FakeProviderWs(soniox_script(finish_delay=0.2))
    )
    client = FakeClient().config(**PCM_CONFIG, purpose="dictation")

    await run(client.audio(frame(1)).end())

    assert client.of_type("finished")
    assert len(renewed) >= 2
    assert set(seen_while_running) == {1}
    assert await leases.count_documents({"user_id": live.uid}) == 0


async def test_a_failing_renewal_does_not_end_the_session(
    live: Any,
    leases: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    live.saas.give(live.uid, SECONDS, 3600)
    monkeypatch.setattr(dictation_sub, "RENEW_SECONDS", 0.01)

    async def broken(*_: object) -> bool:
        raise ConnectionError

    monkeypatch.setattr(dictation_sub, "renew_lease", broken)
    live.bridge.providers[SONIOX_URL].append(
        FakeProviderWs(soniox_script(finish_delay=0.1))
    )
    client = FakeClient().config(**PCM_CONFIG, purpose="dictation")

    with caplog.at_level(logging.WARNING):
        await run(client.audio(frame(1)).end())

    assert client.of_type("finished")
    assert client.of_type("error") == []
    assert "dictation_sub.lease_renew_failed" in caplog.text
    assert live.saas.total(live.uid, SECONDS) == pytest.approx(1.0)


async def test_the_lease_is_released_when_the_session_fails(
    live: Any, leases: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    live.saas.give(live.uid, SECONDS, 3600)
    held: list[int] = []

    async def our_own_bug(_: object) -> None:
        held.append(await leases.count_documents({"user_id": live.uid}))
        raise RuntimeError

    monkeypatch.setattr(realtime, "_stream_with_failover", our_own_bug)
    client = FakeClient().config(**PCM_CONFIG, purpose="dictation")

    await run(client.audio(frame(1)).end())

    assert client.of_type("error")
    assert held == [1]
    assert await leases.count_documents({"user_id": live.uid}) == 0
    # A failed session is never billed; that stays so.
    assert live.saas.posts == []


# --- session end -------------------------------------------------------------


async def test_seconds_above_what_is_left_are_paid_in_coins(
    saas: FakeSaas, caplog: pytest.LogCaptureFixture
) -> None:
    user = a_user()
    saas.give(user.uid, SECONDS, 10)
    saas.give(user.uid, "coin", 100)

    with caplog.at_level(logging.INFO):
        task_uid = await meter(user, 25, subscription=a_subscription(user, 10))

    [seconds] = saas.recorded(user.uid, SECONDS)
    assert float(seconds["amount"]) == pytest.approx(10)
    assert seconds["idempotency_key"] == (
        f"ai-toolkit:transcribe:{task_uid}:dictation_seconds"
    )
    [coins] = saas.recorded(user.uid, "coin")
    assert float(coins["amount"]) == pytest.approx(15 * PER_SECOND)
    assert coins["idempotency_key"] == (
        f"ai-toolkit:transcribe:{task_uid}:dictation_overflow"
    )
    assert coins["meta_data"]["billing"] == "subscription_overflow"
    assert coins["meta_data"]["overflow_seconds"] == pytest.approx(15)
    assert coins["meta_data"]["audio_duration_seconds"] == pytest.approx(25)
    assert saas.left(user.uid, SECONDS) == 0
    [line] = [r.getMessage() for r in caplog.records if "sub.metered" in r.message]
    assert "seconds=10" in line
    assert "overflow_seconds=15" in line
    assert f"coin_amount={15 * PER_SECOND:g}" in line


async def test_the_overflow_coins_of_a_keyboard_attempt_are_charged_once(
    saas: FakeSaas,
) -> None:
    from utils.billing import attempts

    user = a_user()
    saas.give(user.uid, SECONDS, 10)
    saas.give(user.uid, "coin", 100)

    # The live link: 25 s, 10 s of them from the subscription.
    await realtime.meter_realtime_session(
        user_id=user.uid,
        model="stt-rt",
        final_audio_proc_ms=None,
        total_audio_proc_ms=None,
        task_uid=f"rt-{uuid4()}",
        audio_duration_ms=25_000,
        attempt_id="dictation-1",
        subscription=a_subscription(user, 10),
    )

    [seconds] = saas.recorded(user.uid, SECONDS)
    assert float(seconds["amount"]) == pytest.approx(10)
    assert seconds["meta_data"]["attempt_id"] == "dictation-1"
    [overflow] = saas.recorded(user.uid, "coin")
    assert float(overflow["amount"]) == pytest.approx(15 * PER_SECOND)
    assert overflow["meta_data"]["attempt_id"] == "dictation-1"
    # Only the coins are in the attempt ledger.
    ledger = await attempts._ledger().find_one({"user_id": user.uid})
    assert ledger["charged"] == pytest.approx(15 * PER_SECOND)
    assert len(ledger["parts"]) == 1

    # The batch fallback of the same dictation (25 s) pays only what the
    # attempt's coins do not cover yet, as before.
    await finance.meter_cost(
        user.uid,
        finance.estimate_transcribe_cost(minutes=25 / 60),
        meta_data={
            "service": "transcribe",
            "provider": "soniox",
            "task_uid": f"batch-{uuid4()}",
            "attempt_id": "dictation-1",
        },
    )

    assert saas.total(user.uid, "coin") == pytest.approx(25 * PER_SECOND)
    assert saas.total(user.uid, SECONDS) == pytest.approx(10)


async def test_a_session_within_the_seconds_left_costs_no_coins(
    saas: FakeSaas,
) -> None:
    user = a_user()
    saas.give(user.uid, SECONDS, 100)
    saas.give(user.uid, "coin", 100)

    await meter(user, 12.5, subscription=a_subscription(user, 100))

    assert saas.total(user.uid, SECONDS) == pytest.approx(12.5)
    assert saas.left(user.uid, SECONDS) == pytest.approx(87.5)
    assert saas.recorded(user.uid, "coin") == []


async def test_seconds_spent_by_another_session_meanwhile_go_to_coins(
    saas: FakeSaas,
) -> None:
    # Both sessions started with 30 s left; the other one ended first.
    user = a_user()
    saas.give(user.uid, SECONDS, 0)
    saas.give(user.uid, "coin", 100)

    await meter(user, 20, subscription=a_subscription(user, 30))

    assert saas.recorded(user.uid, SECONDS) == []
    [coins] = saas.recorded(user.uid, "coin")
    assert float(coins["amount"]) == pytest.approx(20 * PER_SECOND)


async def test_a_402_for_the_seconds_is_tried_once_more_with_what_is_left(
    saas: FakeSaas,
) -> None:
    user = a_user()
    saas.give(user.uid, SECONDS, 30)
    saas.give(user.uid, "coin", 100)

    def another_session_spends(_: dict[str, Any]) -> None:
        saas.give(user.uid, SECONDS, 10)

    # 30 s are read as left, but 20 of them are gone when the usage arrives.
    saas.before_post = another_session_spends

    await meter(user, 30, subscription=a_subscription(user, 30))

    seconds_posts = [p for p in saas.posts if p["asset"] == SECONDS]
    assert [float(p["amount"]) for p in seconds_posts] == [30, 10]
    assert saas.total(user.uid, SECONDS) == pytest.approx(10)
    assert saas.left(user.uid, SECONDS) == 0
    assert saas.total(user.uid, "coin") == pytest.approx(20 * PER_SECOND)
    assert saas.quota_reads(SECONDS) == 2


async def test_a_second_402_puts_the_whole_session_on_coins(saas: FakeSaas) -> None:
    user = a_user()
    saas.give(user.uid, SECONDS, 30)
    saas.give(user.uid, "coin", 100)
    saas.fail_usage[SECONDS] = 402

    await meter(user, 30, subscription=a_subscription(user, 30))

    assert len([p for p in saas.posts if p["asset"] == SECONDS]) == 2
    assert saas.recorded(user.uid, SECONDS) == []
    assert saas.total(user.uid, "coin") == pytest.approx(30 * PER_SECOND)


async def test_metering_the_same_session_again_charges_nothing_more(
    saas: FakeSaas,
) -> None:
    user = a_user()
    saas.give(user.uid, SECONDS, 10)
    saas.give(user.uid, "coin", 100)
    subscription = a_subscription(user, 10)

    task_uid = await meter(user, 25, subscription=subscription)
    # A replay finds 0 s left; the seconds it already took still count.
    saas.give(user.uid, SECONDS, 5)
    await meter(user, 25, subscription=subscription, task_uid=task_uid)

    assert saas.total(user.uid, SECONDS) == pytest.approx(10)
    assert saas.left(user.uid, SECONDS) == 5
    assert saas.total(user.uid, "coin") == pytest.approx(15 * PER_SECOND)


@pytest.mark.parametrize("status", [500, 503])
async def test_seconds_saas_could_not_record_are_not_charged_as_coins(
    saas: FakeSaas, caplog: pytest.LogCaptureFixture, status: int
) -> None:
    # saas may have recorded them: a second charge in coins could be double.
    user = a_user()
    saas.give(user.uid, SECONDS, 100)
    saas.give(user.uid, "coin", 100)
    saas.fail_usage[SECONDS] = status

    with caplog.at_level(logging.WARNING):
        await meter(user, 20, subscription=a_subscription(user, 100))

    assert saas.usages == {}
    assert "dictation_sub.meter_failed" in caplog.text


async def test_a_failed_read_of_the_seconds_left_is_reported(
    saas: FakeSaas, caplog: pytest.LogCaptureFixture
) -> None:
    user = a_user()
    saas.give(user.uid, SECONDS, 100)
    saas.fail_quota[SECONDS] = httpx.ConnectError("saas is down")

    with caplog.at_level(logging.WARNING):
        await meter(user, 20, subscription=a_subscription(user, 100))

    assert saas.posts == []
    assert "dictation_sub.meter_failed" in caplog.text


async def test_missing_coins_for_the_overflow_are_reported_not_raised(
    saas: FakeSaas, caplog: pytest.LogCaptureFixture
) -> None:
    user = a_user()
    saas.give(user.uid, SECONDS, 10)
    saas.give(user.uid, "coin", 0)

    with caplog.at_level(logging.WARNING):
        await meter(user, 25, subscription=a_subscription(user, 10))

    assert saas.total(user.uid, SECONDS) == pytest.approx(10)
    assert saas.recorded(user.uid, "coin") == []
    assert "dictation_sub.meter_failed" in caplog.text


async def test_a_session_without_a_task_is_keyed_by_its_session(
    saas: FakeSaas,
) -> None:
    user = a_user()
    saas.give(user.uid, SECONDS, 10)
    saas.give(user.uid, "coin", 100)
    subscription = a_subscription(user, 10)

    await realtime.meter_realtime_session(
        user_id=user.uid,
        model=None,
        final_audio_proc_ms=None,
        total_audio_proc_ms=None,
        audio_duration_ms=25_000,
        subscription=subscription,
    )

    base = f"ai-toolkit:transcribe:session-{subscription.session_id}"
    assert {u["idempotency_key"] for u in saas.usages.values()} == {
        f"{base}:dictation_seconds",
        f"{base}:dictation_overflow",
    }


async def test_the_workspace_of_the_session_is_read_and_charged_first(
    saas: FakeSaas,
) -> None:
    user = a_user(workspace_id="team-1")
    saas.give("team-1", SECONDS, 100)

    await meter(user, 5, subscription=a_subscription(user, 100))

    assert {p.get("workspace_id") for p in saas.gets if p["asset"] == SECONDS} == {
        "team-1",
        None,
    }
    [usage] = saas.recorded(user.uid, SECONDS)
    assert usage["workspace_id"] == "team-1"
    assert saas.left("team-1", SECONDS) == 95


# --- finance: the asset is a parameter ---------------------------------------


async def test_the_quota_snapshot_reads_coins_unless_told_otherwise(
    saas: FakeSaas,
) -> None:
    user = a_user()
    saas.give(user.uid, "coin", 7)
    saas.give(user.uid, SECONDS, 90)

    coins = await finance.get_quota_snapshot(user.uid)
    seconds = await finance.get_quota_snapshot(user.uid, asset=SECONDS)

    assert [p["asset"] for p in saas.gets] == ["coin", SECONDS]
    assert coins.leftover == 7
    assert seconds.leftover == 90


async def test_meter_cost_charges_coins_unless_told_otherwise(saas: FakeSaas) -> None:
    user = a_user()
    saas.give(user.uid, "coin", 10)
    saas.give(user.uid, SECONDS, 10)

    await finance.meter_cost(user.uid, 1, meta_data={"service": "transcribe"})
    await finance.meter_cost(
        user.uid, 2, meta_data={"service": "transcribe"}, asset=SECONDS
    )

    assert [(p["asset"], float(p["amount"])) for p in saas.posts] == [
        ("coin", 1),
        (SECONDS, 2),
    ]


async def test_seconds_are_kept_out_of_the_coin_ledgers(
    saas: FakeSaas, db: None
) -> None:
    from utils.billing import attempts, refunds

    user = a_user()
    saas.give(user.uid, SECONDS, 100)
    task_uid = f"rt-{uuid4()}"

    await finance.meter_cost(
        user.uid,
        30,
        meta_data={
            "service": "transcribe",
            "task_uid": task_uid,
            "attempt_id": "attempt-1",
        },
        asset=SECONDS,
    )

    assert saas.total(user.uid, SECONDS) == 30
    assert await attempts._ledger().count_documents({"user_id": user.uid}) == 0
    assert await refunds._ledger().count_documents({"task_uid": task_uid}) == 0


def test_seconds_left_never_counts_credit() -> None:
    from utils.billing.saas import QuotaSchema

    def left(**fields: object) -> float:
        return dictation_sub.prepaid_seconds(
            QuotaSchema.model_validate({"asset": SECONDS, "quota": "0", **fields})
        )

    # A postpaid tenant reports credit as available; only bought seconds count.
    assert left(quota="500", available="500", leftover="120.5") == pytest.approx(120.5)
    assert left(quota="500", available="500", leftover="0") == 0
    assert left(quota="500", available="500") == 0
    assert left(quota="500", leftover="120", overdue=True) == 0
    assert left(leftover="-3") == 0
    assert left(leftover="Infinity") == 0
