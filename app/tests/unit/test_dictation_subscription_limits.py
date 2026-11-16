"""
Limits of the keyboard subscription found in review (2026-11-16).

1. An attempt id used again and again must not make dictation free.
2. A user without coins and with a few seconds left must not get a session
   without end.
3. A saas failure must not make an attempt free: draws are tried again, a
   draw without an outcome is settled later, and until then it does not make
   coin parts cheaper.
4. The seconds left are read like saas spends them: the workspace's pool and
   then the user's personal one.
5. A user without coins who sends no config is refused after a short wait.
6. Seconds make only the transcription cheaper, not a translation; a 402 for
   seconds is expected and is not a metering failure.
7. Overdue coin debt does not stop a subscription session.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import httpx
import pytest

from apps.transcribe import dictation_sub, realtime
from tests.unit import test_dictation_attempt_seconds as attempt_tests
from tests.unit import test_dictation_subscription as subscription_tests
from tests.unit.test_dictation_attempt_seconds import (
    ATTEMPT,
    batch_part,
    coins,
    live_part,
    seconds_drawn,
)
from tests.unit.test_dictation_subscription import (
    PCM_CONFIG,
    PER_SECOND,
    SECONDS,
    SONIOX_URL,
    FakeClient,
    FakeProviderWs,
    FakeSaas,
    a_subscription,
    a_user,
    frame,
    meter,
    run,
    soniox_script,
)
from utils.billing import attempt_seconds, attempts, finance

pytestmark = pytest.mark.unit

saas = subscription_tests.saas
leases = subscription_tests.leases
bridge = subscription_tests.bridge
live = subscription_tests.live
payer = attempt_tests.payer
_module_loggers_enabled = subscription_tests._module_loggers_enabled


class Client(FakeClient):
    """A client that remembers the close code."""

    close_code: int | None = None

    async def close(self, code: int | None = None) -> None:
        await super().close(code)
        self.close_code = code


async def _no_sleep(_: float) -> None:
    return None


@pytest.fixture
def fast_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retry waits take no time (only in tests without a running session)."""
    monkeypatch.setattr(finance.asyncio, "sleep", _no_sleep)


# --- 1. an attempt id used again ---------------------------------------------


async def test_a_fifth_live_part_of_one_attempt_draws_its_full_seconds(
    saas: FakeSaas, payer: Any, caplog: pytest.LogCaptureFixture
) -> None:
    saas.give(payer.uid, SECONDS, 3600)

    # One dictation makes at most 4 live links; they cost the longest once.
    for _ in range(4):
        await live_part(payer, 25)
    assert seconds_drawn(saas, payer) == pytest.approx(25)

    # More parts are not one dictation: each is charged on its own.
    with caplog.at_level(logging.WARNING):
        await live_part(payer, 25)
        await live_part(payer, 10)

    assert seconds_drawn(saas, payer) == pytest.approx(25 + 25 + 10)
    assert "billing.attempt_seconds_closed" in caplog.text
    record = await attempt_seconds.find(payer.uid, ATTEMPT)
    assert len(record["claims"]) == attempts.MAX_PARTS["realtime"]


async def test_only_four_of_many_simultaneous_parts_join_the_attempt(
    leases: Any,
) -> None:
    user_id = a_user().uid

    claims = await asyncio.gather(
        *(attempt_seconds.claim(user_id, "a", f"k-{n}", 25) for n in range(9))
    )

    assert len([c for c in claims if c is not None]) == 4
    assert len([c for c in claims if c is None]) == 5


async def test_a_part_after_the_attempts_window_is_charged_on_its_own(
    saas: FakeSaas, payer: Any
) -> None:
    saas.give(payer.uid, SECONDS, 3600)
    await live_part(payer, 25)
    long_ago = datetime.now(UTC) - attempts.WINDOW - timedelta(hours=1)
    await attempt_seconds._records().update_one(
        {"user_id": payer.uid},
        {"$set": {"created_at": long_ago, "expires_at": long_ago + attempts.WINDOW}},
    )

    await live_part(payer, 25)

    assert seconds_drawn(saas, payer) == pytest.approx(50)


async def test_batch_tasks_beyond_one_dictation_pay_their_full_price(
    saas: FakeSaas, payer: Any
) -> None:
    saas.give(payer.uid, SECONDS, 3600)
    await live_part(payer, 60)

    # One dictation makes at most 2 batch tasks; the seconds cover them.
    await batch_part(payer, 60)
    await batch_part(payer, 60)
    assert coins(saas, payer) == 0

    # A third one is not this dictation: the seconds do not make it cheaper.
    await batch_part(payer, 60)
    await batch_part(payer, 30)

    assert coins(saas, payer) == pytest.approx(90 * PER_SECOND)
    last = saas.recorded(payer.uid, "coin")[-1]
    assert "attempt_seconds_covered" not in last["meta_data"]
    assert last["meta_data"]["attempt_closed"] is True


# --- 2. a few seconds and no coins -------------------------------------------


def no_coins(live: Any, seconds: float) -> None:
    live.saas.give(live.uid, "coin", 0)
    live.saas.give(live.uid, SECONDS, seconds)


async def test_no_coins_and_under_five_seconds_left_is_refused(
    live: Any, leases: Any
) -> None:
    no_coins(live, 4.9)
    client = Client().config(**PCM_CONFIG, purpose="dictation").audio(frame(1)).end()

    await run(client)

    assert [m["type"] for m in client.sent] == ["session", "error"]
    assert client.sent[0] == {
        "type": "session",
        "billing": "coin",
        "reason": "no_seconds",
    }
    assert client.sent[1]["error_code"] == "insufficient_quota"
    assert client.close_code == realtime.SONIOX_WS_CLOSE_PAYMENT_REQUIRED
    assert live.bridge.connects == []
    assert live.saas.posts == []
    assert await leases.count_documents({}) == 0


async def test_with_coins_a_few_seconds_left_still_start_a_session(live: Any) -> None:
    live.saas.give(live.uid, SECONDS, 0.4)
    live.bridge.providers[SONIOX_URL].append(FakeProviderWs(soniox_script()))
    client = Client().config(**PCM_CONFIG, purpose="dictation")

    # 3 s of audio: the session is not cut, the rest is paid in coins.
    await run(client.audio(*(frame(n % 200) for n in range(30))).end())

    assert client.of_type("finished")
    assert client.of_type("error") == []
    assert live.saas.total(live.uid, SECONDS) == pytest.approx(0.4)
    assert live.saas.total(live.uid, "coin") == pytest.approx(2.6 * PER_SECOND)


async def test_no_coins_the_session_ends_when_the_seconds_left_are_used(
    live: Any, leases: Any, caplog: pytest.LogCaptureFixture
) -> None:
    no_coins(live, 6)
    provider = FakeProviderWs(soniox_script())
    live.bridge.providers[SONIOX_URL].append(provider)
    client = Client().config(**PCM_CONFIG, purpose="dictation")
    # 10 s of audio and no end from the client.
    client.audio(*(frame(n % 200) for n in range(100)))

    with caplog.at_level(logging.INFO):
        await run(client)

    # The provider got the 6 s the subscription pays, not more.
    assert len(provider.audio()) == 60 * len(frame(0))
    assert client.of_type("final")
    [error] = client.of_type("error")
    assert error["error_code"] == "subscription_exhausted"
    assert error["retryable"] is False
    assert error["task_uid"] == "task-1"
    assert client.of_type("finished") == []
    assert client.sent[-1] is error
    assert client.close_code == realtime.SONIOX_WS_CLOSE_PAYMENT_REQUIRED
    # The session is kept and paid like any other.
    kept = live.bridge.persist.await_args.kwargs
    assert kept["failure_reason"] is None
    assert kept["session_meta"]["end_reason"] == "subscription_exhausted"
    assert live.saas.total(live.uid, SECONDS) == pytest.approx(6)
    assert live.saas.left(live.uid, SECONDS) == 0
    assert "dictation_sub.exhausted" in caplog.text
    assert await leases.count_documents({}) == 0


async def test_no_coins_a_session_within_the_seconds_left_ends_normally(
    live: Any,
) -> None:
    no_coins(live, 6)
    live.bridge.providers[SONIOX_URL].append(FakeProviderWs(soniox_script()))
    client = Client().config(**PCM_CONFIG, purpose="dictation")

    await run(client.audio(*(frame(n) for n in range(20))).end())

    assert client.of_type("error") == []
    assert client.of_type("finished")
    assert live.saas.total(live.uid, SECONDS) == pytest.approx(2)


async def test_with_coins_the_session_is_not_cut_at_the_seconds_left(live: Any) -> None:
    live.saas.give(live.uid, SECONDS, 6)
    provider = FakeProviderWs(soniox_script())
    live.bridge.providers[SONIOX_URL].append(provider)
    client = Client().config(**PCM_CONFIG, purpose="dictation")

    await run(client.audio(*(frame(n % 200) for n in range(100))).end())

    assert len(provider.audio()) == 100 * len(frame(0))
    assert client.of_type("finished")
    assert live.saas.total(live.uid, SECONDS) == pytest.approx(6)
    assert live.saas.total(live.uid, "coin") == pytest.approx(4 * PER_SECOND)


# --- 3. saas failures --------------------------------------------------------


async def test_a_failed_read_of_the_seconds_left_is_tried_again(
    saas: FakeSaas, payer: Any, fast_retries: None
) -> None:
    saas.give(payer.uid, SECONDS, 3600)
    saas.fail_quota_times[SECONDS] = 2

    await live_part(payer, 25)

    assert seconds_drawn(saas, payer) == pytest.approx(25)
    assert coins(saas, payer) == 0


async def test_a_failed_usage_of_seconds_is_tried_again(
    saas: FakeSaas, payer: Any, fast_retries: None
) -> None:
    saas.give(payer.uid, SECONDS, 3600)
    saas.fail_usage_times[SECONDS] = 2

    await live_part(payer, 25)

    assert seconds_drawn(saas, payer) == pytest.approx(25)
    assert len([p for p in saas.posts if p["asset"] == SECONDS]) == 3


async def test_a_draw_without_an_outcome_does_not_make_coin_parts_cheaper(
    saas: FakeSaas, payer: Any, fast_retries: None
) -> None:
    saas.give(payer.uid, SECONDS, 3600)
    saas.fail_usage[SECONDS] = 503

    await live_part(payer, 25)
    await batch_part(payer, 25)

    # Nothing was drawn, so the batch fallback pays its full price.
    assert saas.recorded(payer.uid, SECONDS) == []
    assert coins(saas, payer) == pytest.approx(25 * PER_SECOND)


async def later(minutes: float = 6) -> datetime:
    return datetime.now(UTC) + timedelta(minutes=minutes)


async def test_the_reconciler_draws_seconds_a_failed_metering_left_open(
    saas: FakeSaas, payer: Any, fast_retries: None, caplog: pytest.LogCaptureFixture
) -> None:
    saas.give(payer.uid, SECONDS, 3600)
    saas.fail_usage[SECONDS] = 503
    task_uid = await live_part(payer, 25)
    assert saas.usages == {}
    del saas.fail_usage[SECONDS]

    # Too early: a metering that is still running is left alone.
    assert await dictation_sub.reconcile_claims() == {"settled": 0, "failed": 0}
    assert saas.usages == {}

    with caplog.at_level(logging.INFO):
        counts = await dictation_sub.reconcile_claims(now=await later())

    assert counts == {"settled": 1, "failed": 0}
    [usage] = saas.recorded(payer.uid, SECONDS)
    assert float(usage["amount"]) == pytest.approx(25)
    assert usage["idempotency_key"] == (
        f"ai-toolkit:transcribe:{task_uid}:dictation_seconds"
    )
    assert usage["meta_data"]["task_uid"] == task_uid
    assert usage["meta_data"]["attempt_id"] == ATTEMPT
    assert "dictation_sub.reconciled" in caplog.text
    # Settled: the next pass has nothing to do, and a replay draws nothing.
    assert await dictation_sub.reconcile_claims(now=await later(20)) == {
        "settled": 0,
        "failed": 0,
    }
    await live_part(payer, 25)
    assert seconds_drawn(saas, payer) == pytest.approx(25)
    assert coins(saas, payer) == 0


async def test_the_reconciler_charges_the_overflow_in_coins_too(
    saas: FakeSaas, payer: Any, fast_retries: None
) -> None:
    saas.give(payer.uid, SECONDS, 10)
    saas.fail_usage[SECONDS] = 503
    await live_part(payer, 25)
    del saas.fail_usage[SECONDS]

    await dictation_sub.reconcile_claims(now=await later())

    assert seconds_drawn(saas, payer) == pytest.approx(10)
    assert coins(saas, payer) == pytest.approx(15 * PER_SECOND)


async def test_audio_paid_in_coins_while_a_draw_was_open_is_reported(
    saas: FakeSaas, payer: Any, fast_retries: None, caplog: pytest.LogCaptureFixture
) -> None:
    saas.give(payer.uid, SECONDS, 3600)
    saas.fail_usage[SECONDS] = 503
    await live_part(payer, 25)  # 25 s asked; no answer
    del saas.fail_usage[SECONDS]
    # The batch fallback pays its full price: the seconds are not confirmed.
    await batch_part(payer, 25)

    with caplog.at_level(logging.WARNING):
        counts = await dictation_sub.reconcile_claims(now=await later())

    # The replay must ask saas for the 25 s first asked (saas may have had
    # them all along). Known limit: the audio is then paid in both, nothing
    # is given back by itself, and a person is told.
    assert counts == {"settled": 1, "failed": 0}
    assert seconds_drawn(saas, payer) == pytest.approx(25)
    assert coins(saas, payer) == pytest.approx(25 * PER_SECOND)
    [line] = [r.getMessage() for r in caplog.records if "paid_twice" in r.message]
    assert "twice_seconds=25" in line
    assert r"seconds=25 " in line


async def test_a_claim_never_asked_draws_nothing_for_audio_coins_paid_meanwhile(
    saas: FakeSaas, payer: Any
) -> None:
    # The process stopped before anything was asked from saas.
    saas.give(payer.uid, SECONDS, 3600)
    subscription = a_subscription(payer)
    meta = {
        "service": "transcribe",
        "realtime": True,
        "task_uid": "rt-1",
        "attempt_id": ATTEMPT,
        "audio_duration_seconds": 25.0,
    }
    await attempt_seconds.claim(
        payer.uid,
        ATTEMPT,
        "ai-toolkit:transcribe:rt-1:dictation_seconds",
        25,
        replay=dictation_sub.replay_of(
            subscription,
            duration_s=25,
            priced_as="soniox",
            meta_data=meta,
            task_uid="rt-1",
        ),
    )
    await batch_part(payer, 25)

    counts = await dictation_sub.reconcile_claims(now=await later())

    assert counts == {"settled": 1, "failed": 0}
    assert saas.recorded(payer.uid, SECONDS) == []
    assert coins(saas, payer) == pytest.approx(25 * PER_SECOND)


async def test_a_failed_reconcile_is_reported_and_tried_later(
    saas: FakeSaas, payer: Any, fast_retries: None, caplog: pytest.LogCaptureFixture
) -> None:
    saas.give(payer.uid, SECONDS, 3600)
    saas.fail_usage[SECONDS] = 503
    await live_part(payer, 25)

    with caplog.at_level(logging.WARNING):
        counts = await dictation_sub.reconcile_claims(now=await later())

    assert counts == {"settled": 0, "failed": 1}
    assert "dictation_sub.reconcile_failed" in caplog.text
    # It waits before the next try, then settles when saas is back.
    del saas.fail_usage[SECONDS]
    assert await dictation_sub.reconcile_claims(now=await later(7)) == {
        "settled": 0,
        "failed": 0,
    }
    assert await dictation_sub.reconcile_claims(now=await later(60)) == {
        "settled": 1,
        "failed": 0,
    }
    assert seconds_drawn(saas, payer) == pytest.approx(25)


async def test_the_reconciler_gives_up_after_its_last_try(
    saas: FakeSaas, payer: Any, fast_retries: None, caplog: pytest.LogCaptureFixture
) -> None:
    saas.give(payer.uid, SECONDS, 3600)
    saas.fail_usage[SECONDS] = 503
    await live_part(payer, 25)
    posts = len(saas.posts)

    with caplog.at_level(logging.WARNING):
        for round_ in range(dictation_sub.RECONCILE_MAX_TRIES + 3):
            await dictation_sub.reconcile_claims(
                now=await later(60 * 24 * (round_ + 1))
            )

    tries = (len(saas.posts) - posts) / 3  # each try asks saas 3 times
    assert tries == dictation_sub.RECONCILE_MAX_TRIES
    assert "dictation_sub.reconcile_gave_up" in caplog.text


async def test_a_claim_without_a_draw_after_a_restart_is_settled(
    saas: FakeSaas, payer: Any
) -> None:
    # The process stopped between the claim and the usage.
    saas.give(payer.uid, SECONDS, 3600)
    subscription = a_subscription(payer)
    key = "ai-toolkit:transcribe:rt-1:dictation_seconds"
    await attempt_seconds.claim(
        payer.uid,
        ATTEMPT,
        key,
        25,
        replay=dictation_sub.replay_of(
            subscription,
            duration_s=25,
            priced_as="soniox",
            meta_data={
                "service": "transcribe",
                "task_uid": "rt-1",
                "attempt_id": ATTEMPT,
            },
            task_uid="rt-1",
        ),
    )

    counts = await dictation_sub.reconcile_claims(now=await later())

    assert counts == {"settled": 1, "failed": 0}
    [usage] = saas.recorded(payer.uid, SECONDS)
    assert usage["idempotency_key"] == key
    assert float(usage["amount"]) == pytest.approx(25)


# --- 4. workspace and personal seconds ---------------------------------------


async def test_personal_seconds_pay_a_session_in_a_team_workspace(
    live: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = a_user(workspace_id="team-1")
    live.saas.give(user.uid, "coin", 100)
    live.saas.give(user.uid, SECONDS, 120)
    monkeypatch.setattr(realtime, "authenticate_websocket", lambda ws: user)
    live.bridge.providers[SONIOX_URL].append(FakeProviderWs(soniox_script()))
    client = Client().config(**PCM_CONFIG, purpose="dictation")

    await run(client.audio(*(frame(n) for n in range(10))).end())

    assert client.of_type("session") == [
        {"type": "session", "billing": "subscription", "seconds_left": 120}
    ]
    assert live.saas.total(user.uid, SECONDS) == pytest.approx(1)
    assert live.saas.left(user.uid, SECONDS) == 119
    assert live.saas.recorded(user.uid, "coin") == []


async def test_workspace_and_personal_seconds_add_up(saas: FakeSaas) -> None:
    user = a_user(workspace_id="team-1")
    saas.give("team-1", SECONDS, 30)
    saas.give(user.uid, SECONDS, 50)
    saas.give("team-1", "coin", 100)

    assert await dictation_sub.seconds_left(user.uid, "team-1") == 80
    await meter(user, 70, subscription=a_subscription(user, 80))

    # saas takes the workspace's seconds first, then the personal ones.
    assert saas.total(user.uid, SECONDS) == pytest.approx(70)
    assert saas.left("team-1", SECONDS) == 0
    assert saas.left(user.uid, SECONDS) == 10
    assert saas.recorded(user.uid, "coin") == []


async def test_a_personal_workspace_is_read_once(saas: FakeSaas) -> None:
    user = a_user()
    saas.give(user.uid, SECONDS, 50)

    assert await dictation_sub.seconds_left(user.uid, user.uid) == 50
    assert await dictation_sub.seconds_left(user.uid, None) == 50

    assert saas.quota_reads(SECONDS) == 2


async def test_seconds_counted_in_both_reads_are_drawn_once(saas: FakeSaas) -> None:
    # A team pack this user bought shows in the workspace's read and in the
    # personal one: 50 s look like 100 s.
    user = a_user(workspace_id="team-1")
    saas.give("team-1", SECONDS, 50)
    saas.give("team-1", "coin", 100)
    saas.personal_read_includes_workspace = True
    assert await dictation_sub.seconds_left(user.uid, "team-1") == 100

    await meter(user, 80, subscription=a_subscription(user, 100))

    # saas refuses 80 s; the second try asks for what one read alone shows.
    assert saas.total(user.uid, SECONDS) == pytest.approx(50)
    assert float(saas.recorded(user.uid, "coin")[0]["amount"]) == pytest.approx(
        30 * PER_SECOND
    )


# --- 5. no coins and no config -----------------------------------------------


async def test_no_coins_and_no_config_is_refused_after_a_short_wait(
    live: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    live.saas.give(live.uid, "coin", 0)
    monkeypatch.setattr(realtime, "NO_COINS_CONFIG_TIMEOUT_SECONDS", 0.05)
    client = Client()  # connects and sends nothing

    await asyncio.wait_for(realtime.handle_realtime_session(client), timeout=2)

    [error] = client.sent
    assert error["error_code"] == "insufficient_quota"
    assert client.close_code == realtime.SONIOX_WS_CLOSE_PAYMENT_REQUIRED


async def test_with_coins_a_slow_config_is_waited_for_as_before(
    live: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(realtime, "NO_COINS_CONFIG_TIMEOUT_SECONDS", 0.05)
    live.bridge.providers[SONIOX_URL].append(FakeProviderWs(soniox_script()))
    client = Client()

    async def send_late() -> None:
        await asyncio.sleep(0.2)
        client.config(**PCM_CONFIG).audio(frame(1)).end()

    late = asyncio.create_task(send_late())
    await run(client)
    await late

    assert client.of_type("finished")
    assert client.of_type("error") == []


# --- 6. translation, and an expected 402 -------------------------------------


async def test_seconds_do_not_make_a_translation_cheaper(
    saas: FakeSaas, payer: Any
) -> None:
    saas.give(payer.uid, SECONDS, 3600)
    await live_part(payer, 25)
    transcription = finance.estimate_transcribe_cost(minutes=40 / 60)
    translation = 3.0

    await finance.meter_cost(
        payer.uid,
        transcription + translation,
        meta_data={
            "service": "transcribe",
            "task_uid": f"batch-{uuid4()}",
            "audio_duration_ms": 40_000,
            "transcription_cost": transcription,
            "attempt_id": ATTEMPT,
        },
    )

    # 15 of the 40 s are not covered; the translation is paid in full.
    assert coins(saas, payer) == pytest.approx(15 * PER_SECOND + translation)


def _failures() -> float:
    return sum(
        finance.METER_FAILURES.value(reason=reason)
        for reason in finance.METER_FAILURE_REASONS
    )


async def test_a_402_for_seconds_is_not_a_metering_failure(saas: FakeSaas) -> None:
    user = a_user()
    saas.give(user.uid, SECONDS, 30)
    saas.give(user.uid, "coin", 100)
    saas.fail_usage[SECONDS] = 402
    before = _failures()

    await meter(user, 30, subscription=a_subscription(user, 30))

    assert saas.total(user.uid, "coin") == pytest.approx(30 * PER_SECOND)
    assert _failures() == before


async def test_a_402_for_coins_is_still_a_metering_failure(saas: FakeSaas) -> None:
    user = a_user()
    before = _failures()

    with pytest.raises(httpx.HTTPStatusError):
        await finance.meter_cost(user.uid, 5, meta_data={"service": "transcribe"})

    assert _failures() == before + 1


async def test_seconds_saas_cannot_record_are_a_metering_failure(
    saas: FakeSaas, fast_retries: None
) -> None:
    user = a_user()
    saas.give(user.uid, SECONDS, 30)
    saas.fail_usage[SECONDS] = 503
    before = _failures()

    await meter(user, 30, subscription=a_subscription(user, 30))

    assert _failures() == before + 1


# --- 7. overdue coin debt ----------------------------------------------------


async def test_overdue_coin_debt_does_not_stop_a_subscription_session(
    live: Any,
) -> None:
    # The user paid for the subscription; the debt is in coins.
    live.saas.overdue.add((live.uid, "coin"))
    live.saas.give(live.uid, SECONDS, 3600)
    live.bridge.providers[SONIOX_URL].append(FakeProviderWs(soniox_script()))
    client = Client().config(**PCM_CONFIG, purpose="dictation")

    await run(client.audio(*(frame(n) for n in range(10))).end())

    assert client.of_type("error") == []
    assert client.of_type("finished")
    assert live.saas.total(live.uid, SECONDS) == pytest.approx(1)


async def test_overdue_coin_debt_still_refuses_a_coin_session(live: Any) -> None:
    live.saas.overdue.add((live.uid, "coin"))
    live.saas.give(live.uid, SECONDS, 3600)
    client = Client().config(**PCM_CONFIG).audio(frame(1)).end()

    await run(client)

    assert client.sent[-1]["error_code"] == "insufficient_quota"
    assert client.close_code == realtime.SONIOX_WS_CLOSE_PAYMENT_REQUIRED


# --- a replay asks saas for exactly what was asked ---------------------------


async def test_a_usage_saas_recorded_but_did_not_confirm_is_not_paid_in_coins_too(
    saas: FakeSaas, payer: Any, fast_retries: None
) -> None:
    # 60 s left, 60 s of audio. saas records the usage, the answer is lost.
    saas.give(payer.uid, SECONDS, 60)
    saas.lose_response_times[SECONDS] = 3
    task_uid = await live_part(payer, 60)
    assert seconds_drawn(saas, payer) == pytest.approx(60)
    assert saas.left(payer.uid, SECONDS) == 0
    assert coins(saas, payer) == 0

    # The reconciler reads 0 s left. It must still ask saas, under the same
    # key, and learn that the 60 s were drawn.
    counts = await dictation_sub.reconcile_claims(now=await later())

    assert counts == {"settled": 1, "failed": 0}
    assert coins(saas, payer) == 0
    assert seconds_drawn(saas, payer) == pytest.approx(60)
    record = await attempt_seconds.find(payer.uid, ATTEMPT)
    assert record["claims"][0]["drawn"] == pytest.approx(60)
    assert record["claims"][0]["asked"] == pytest.approx(60)
    last = saas.posts[-1]
    assert last["asset"] == SECONDS
    assert float(last["amount"]) == pytest.approx(60)
    assert last["idempotency_key"] == (
        f"ai-toolkit:transcribe:{task_uid}:dictation_seconds"
    )
    # Its batch fallback is covered by those seconds.
    await batch_part(payer, 60)
    assert coins(saas, payer) == 0


async def test_a_restart_after_the_usage_was_sent_is_not_paid_in_coins_too(
    saas: FakeSaas, payer: Any
) -> None:
    # The process stopped after saas recorded the usage, before it was noted.
    saas.give(payer.uid, SECONDS, 60)
    key = "ai-toolkit:transcribe:rt-1:dictation_seconds"
    meta = {
        "service": "transcribe",
        "realtime": True,
        "task_uid": "rt-1",
        "attempt_id": ATTEMPT,
        "audio_duration_seconds": 60.0,
    }
    subscription = a_subscription(payer)
    await attempt_seconds.claim(
        payer.uid,
        ATTEMPT,
        key,
        60,
        replay=dictation_sub.replay_of(
            subscription,
            duration_s=60,
            priced_as="soniox",
            meta_data=meta,
            task_uid="rt-1",
        ),
        due_at=datetime.now(UTC),
    )
    await attempt_seconds.set_asked(payer.uid, ATTEMPT, key, 60)
    await saas.post(
        "/usages",
        {
            "user_id": payer.uid,
            "workspace_id": None,
            "asset": SECONDS,
            "amount": "60",
            "idempotency_key": key,
            "meta_data": meta,
        },
    )
    assert saas.left(payer.uid, SECONDS) == 0

    counts = await dictation_sub.reconcile_claims(now=await later())

    assert counts == {"settled": 1, "failed": 0}
    assert seconds_drawn(saas, payer) == pytest.approx(60)
    assert coins(saas, payer) == 0
    record = await attempt_seconds.find(payer.uid, ATTEMPT)
    assert record["claims"][0]["drawn"] == pytest.approx(60)


async def test_a_replay_asks_for_the_first_amount_whatever_is_left_now(
    saas: FakeSaas, payer: Any, fast_retries: None
) -> None:
    saas.give(payer.uid, SECONDS, 40)
    saas.fail_usage[SECONDS] = 503
    await live_part(payer, 60)  # asks for 40 s; saas does not answer
    del saas.fail_usage[SECONDS]
    saas.give(payer.uid, SECONDS, 3600)  # the user bought more meanwhile

    await dictation_sub.reconcile_claims(now=await later())

    # The 40 s first asked, not 60: the rest of that session is coins.
    assert seconds_drawn(saas, payer) == pytest.approx(40)
    assert coins(saas, payer) == pytest.approx(20 * PER_SECOND)


async def test_a_replay_that_saas_refuses_draws_what_is_left_then_coins(
    saas: FakeSaas, payer: Any, fast_retries: None
) -> None:
    saas.give(payer.uid, SECONDS, 60)
    saas.fail_usage[SECONDS] = 503
    await live_part(payer, 60)
    del saas.fail_usage[SECONDS]
    saas.give(payer.uid, SECONDS, 10)  # another session spent 50 s meanwhile

    counts = await dictation_sub.reconcile_claims(now=await later())

    # A 402 is a sure "not recorded": the second try takes what is left.
    assert counts == {"settled": 1, "failed": 0}
    assert seconds_drawn(saas, payer) == pytest.approx(10)
    assert coins(saas, payer) == pytest.approx(50 * PER_SECOND)


# --- sessions without an attempt are settled too -----------------------------


async def test_a_failed_draw_of_a_session_without_an_attempt_is_settled_later(
    saas: FakeSaas, payer: Any, fast_retries: None
) -> None:
    saas.give(payer.uid, SECONDS, 40)
    saas.fail_usage[SECONDS] = 503
    task_uid = await live_part(payer, 60, attempt=None)
    assert saas.usages == {}
    del saas.fail_usage[SECONDS]

    counts = await dictation_sub.reconcile_claims(now=await later())

    assert counts == {"settled": 1, "failed": 0}
    [usage] = saas.recorded(payer.uid, SECONDS)
    assert float(usage["amount"]) == pytest.approx(40)
    assert usage["idempotency_key"] == (
        f"ai-toolkit:transcribe:{task_uid}:dictation_seconds"
    )
    assert coins(saas, payer) == pytest.approx(20 * PER_SECOND)
    # Once: another pass, and the same metering again, change nothing.
    assert await dictation_sub.reconcile_claims(now=await later(60)) == {
        "settled": 0,
        "failed": 0,
    }
    await live_part(payer, 60, attempt=None, task_uid=task_uid)
    assert seconds_drawn(saas, payer) == pytest.approx(40)
    assert coins(saas, payer) == pytest.approx(20 * PER_SECOND)


async def test_a_lost_answer_for_a_session_without_an_attempt_is_not_paid_twice(
    saas: FakeSaas, payer: Any, fast_retries: None
) -> None:
    saas.give(payer.uid, SECONDS, 60)
    saas.lose_response_times[SECONDS] = 3
    await live_part(payer, 60, attempt=None)

    await dictation_sub.reconcile_claims(now=await later())

    assert seconds_drawn(saas, payer) == pytest.approx(60)
    assert coins(saas, payer) == 0


async def test_a_failed_draw_of_a_part_above_the_attempts_limit_is_settled_later(
    saas: FakeSaas, payer: Any, fast_retries: None
) -> None:
    saas.give(payer.uid, SECONDS, 3600)
    for _ in range(4):
        await live_part(payer, 25)
    saas.fail_usage[SECONDS] = 503
    await live_part(payer, 30)  # the 5th part: on its own
    del saas.fail_usage[SECONDS]
    assert seconds_drawn(saas, payer) == pytest.approx(25)

    counts = await dictation_sub.reconcile_claims(now=await later())

    assert counts == {"settled": 1, "failed": 0}
    assert seconds_drawn(saas, payer) == pytest.approx(55)


async def test_without_its_record_a_session_without_an_attempt_is_still_drawn(
    saas: FakeSaas,
    payer: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    saas.give(payer.uid, SECONDS, 3600)

    async def broken(*_: object, **__: object) -> None:
        raise ConnectionError

    monkeypatch.setattr(attempt_seconds, "claim", broken)
    with caplog.at_level(logging.WARNING):
        await live_part(payer, 25, attempt=None)

    assert seconds_drawn(saas, payer) == pytest.approx(25)
    assert "dictation_sub.draw_not_durable" in caplog.text


# --- the reconciler is not starved -------------------------------------------


async def test_claims_that_wait_for_their_next_try_do_not_hide_a_due_one(
    saas: FakeSaas, payer: Any, fast_retries: None
) -> None:
    # A long outage left many open claims that are not due yet.
    now = datetime.now(UTC)
    for n in range(60):
        await attempt_seconds.claim(
            f"waiting-{n}", "a", "k", 10, due_at=now + timedelta(hours=5)
        )
    saas.give(payer.uid, SECONDS, 3600)
    saas.fail_usage[SECONDS] = 503
    await live_part(payer, 25)
    del saas.fail_usage[SECONDS]

    counts = await dictation_sub.reconcile_claims(now=await later())

    assert counts == {"settled": 1, "failed": 0}
    assert seconds_drawn(saas, payer) == pytest.approx(25)


async def test_due_claims_are_taken_oldest_first(leases: Any) -> None:
    now = datetime.now(UTC)
    for n in (3, 1, 2):
        await attempt_seconds.claim(
            f"u-{n}", "a", "k", 10, due_at=now - timedelta(minutes=n)
        )
    await attempt_seconds.claim(
        "u-later", "a", "k", 10, due_at=now + timedelta(hours=1)
    )

    due = await attempt_seconds.stale(now, limit=2)

    assert [item["user_id"] for item in due] == ["u-3", "u-2"]


# --- two sessions of a user without coins share the seconds left -------------


async def test_a_second_session_without_coins_gets_only_the_seconds_not_reserved(
    live: Any, leases: Any
) -> None:
    no_coins(live, 60)
    # Another session of the user runs and may use up to 40 s.
    await dictation_sub.take_lease(live.uid, "first", reserved=40)
    provider = FakeProviderWs(soniox_script())
    live.bridge.providers[SONIOX_URL].append(provider)
    client = Client().config(**PCM_CONFIG, purpose="dictation")
    client.audio(*(frame(n % 200) for n in range(300)))

    await run(client)

    # Cut at the 20 s that are not reserved, not at 60 s.
    assert len(provider.audio()) == 200 * len(frame(0))
    assert client.of_type("error")[0]["error_code"] == "subscription_exhausted"
    assert live.saas.total(live.uid, SECONDS) == pytest.approx(20)


async def test_a_second_session_without_coins_is_refused_when_too_little_is_free(
    live: Any, leases: Any
) -> None:
    no_coins(live, 60)
    await dictation_sub.take_lease(live.uid, "first", reserved=57)
    client = Client().config(**PCM_CONFIG, purpose="dictation").audio(frame(1)).end()

    await run(client)

    assert [m["type"] for m in client.sent] == ["session", "error"]
    assert client.sent[0]["reason"] == "no_seconds"
    assert client.sent[1]["error_code"] == "insufficient_quota"
    assert client.close_code == realtime.SONIOX_WS_CLOSE_PAYMENT_REQUIRED
    # Only the running session's lease is left.
    assert await leases.count_documents({"user_id": live.uid}) == 1


async def test_a_running_session_with_coins_reserves_nothing(
    live: Any, leases: Any
) -> None:
    no_coins(live, 60)
    await dictation_sub.take_lease(live.uid, "first")
    provider = FakeProviderWs(soniox_script())
    live.bridge.providers[SONIOX_URL].append(provider)
    client = Client().config(**PCM_CONFIG, purpose="dictation")

    await run(client.audio(*(frame(n) for n in range(20))).end())

    assert client.of_type("finished")


async def test_a_session_without_coins_reserves_its_seconds_while_it_runs(
    live: Any, leases: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    no_coins(live, 60)
    seen: list[float] = []
    stream = realtime._stream_with_failover

    async def watching(session: Any) -> Any:
        row = await leases.find_one({"user_id": live.uid})
        seen.append(row["reserved"])
        return await stream(session)

    monkeypatch.setattr(realtime, "_stream_with_failover", watching)
    live.bridge.providers[SONIOX_URL].append(FakeProviderWs(soniox_script()))
    client = Client().config(**PCM_CONFIG, purpose="dictation")

    await run(client.audio(*(frame(n) for n in range(20))).end())

    assert seen == [60]
    assert client.of_type("finished")
    # Its seconds are drawn: nothing stays reserved.
    assert await dictation_sub.reserved_seconds(live.uid) == 0
    assert live.saas.left(live.uid, SECONDS) == 58


async def test_seconds_stay_reserved_until_the_ended_session_is_metered(
    leases: Any, saas: FakeSaas
) -> None:
    user = a_user()
    saas.give(user.uid, SECONDS, 60)
    saas.give(user.uid, "coin", 0)
    first = await dictation_sub.decide(
        user.uid, None, {"purpose": "dictation"}, no_coins=True
    )
    assert first.subscription.cap_seconds == 60

    # Its audio ended after 45 s; its usage is not recorded yet.
    await dictation_sub.end(first.subscription, used_seconds=45)

    assert await dictation_sub.live_leases(user.uid) == 0
    assert await dictation_sub.reserved_seconds(user.uid) == 45
    second = await dictation_sub.decide(
        user.uid, None, {"purpose": "dictation"}, no_coins=True
    )
    assert second.subscription.cap_seconds == 15
    await dictation_sub.end(second.subscription)

    await dictation_sub.release_hold(first.subscription)
    assert await dictation_sub.reserved_seconds(user.uid) == 0


async def test_two_simultaneous_sessions_without_coins_never_get_more_than_is_left(
    leases: Any, saas: FakeSaas
) -> None:
    user = a_user()
    saas.give(user.uid, SECONDS, 60)

    decisions = await asyncio.gather(
        *(
            dictation_sub.decide(
                user.uid, None, {"purpose": "dictation"}, no_coins=True
            )
            for _ in range(2)
        )
    )

    caps = [d.subscription.cap_seconds for d in decisions if d.subscription]
    assert sum(caps) <= 60
    for decision in decisions:
        await dictation_sub.end(decision.subscription)
