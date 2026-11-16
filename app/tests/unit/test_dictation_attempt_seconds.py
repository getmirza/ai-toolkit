"""
One keyboard dictation is charged once, in seconds and in coins.

The keyboard sends one ``attempt_id`` with every live link and with the batch
fallback of one dictation, and a retry replays the whole audio. Before, each
subscription live link drew its own seconds, and the batch fallback was
charged in coins for audio the seconds had paid.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any
from uuid import uuid4

import pytest

from apps.transcribe import dictation_sub, realtime
from tests.unit import test_dictation_subscription as subscription_tests
from tests.unit.test_dictation_subscription import (
    PER_SECOND,
    SECONDS,
    FakeSaas,
    a_subscription,
    a_user,
)
from utils.billing import attempt_seconds, attempts, finance

pytestmark = pytest.mark.unit

# Fixtures of the subscription tests: fake saas, empty leases.
saas = subscription_tests.saas
leases = subscription_tests.leases
_module_loggers_enabled = subscription_tests._module_loggers_enabled

ATTEMPT = "dictation-1"


@pytest.fixture
def payer(saas: FakeSaas) -> Any:
    """Return a user with coins; each test gives the seconds."""
    user = a_user()
    saas.give(user.uid, "coin", 1000)
    return user


async def live_part(
    user: Any,
    seconds: float,
    *,
    subscription: bool = True,
    attempt: str | None = ATTEMPT,
    task_uid: str | None = None,
) -> str:
    """End one live link of the dictation, as the realtime bridge does."""
    task_uid = task_uid or f"rt-{uuid4()}"
    await realtime.meter_realtime_session(
        user_id=user.uid,
        model="stt-rt",
        final_audio_proc_ms=None,
        total_audio_proc_ms=None,
        task_uid=task_uid,
        workspace_id=user.workspace_id,
        audio_duration_ms=seconds * 1000,
        attempt_id=attempt,
        subscription=a_subscription(user) if subscription else None,
    )
    return task_uid


async def batch_part(
    user: Any,
    seconds: float,
    *,
    attempt: str | None = ATTEMPT,
    duration_in_meta: bool = True,
) -> object:
    """Charge the batch fallback of the dictation when its text is ready."""
    meta: dict[str, Any] = {
        "service": "transcribe",
        "provider": "soniox",
        "task_uid": f"batch-{uuid4()}",
    }
    if duration_in_meta:
        meta["audio_duration_ms"] = int(seconds * 1000)
    if attempt:
        meta["attempt_id"] = attempt
    return await finance.meter_cost(
        user.uid,
        finance.estimate_transcribe_cost(minutes=seconds / 60),
        meta_data=meta,
        workspace_id=user.workspace_id,
    )


def coins(saas: FakeSaas, user: Any) -> float:
    return saas.total(user.uid, "coin")


def seconds_drawn(saas: FakeSaas, user: Any) -> float:
    return saas.total(user.uid, SECONDS)


# --- live parts --------------------------------------------------------------


async def test_a_retry_that_replays_the_whole_audio_draws_nothing_more(
    saas: FakeSaas, payer: Any
) -> None:
    saas.give(payer.uid, SECONDS, 3600)

    await live_part(payer, 25)
    await live_part(payer, 25)

    assert seconds_drawn(saas, payer) == pytest.approx(25)
    assert len(saas.recorded(payer.uid, SECONDS)) == 1
    assert coins(saas, payer) == 0


async def test_a_longer_second_part_draws_only_the_difference(
    saas: FakeSaas, payer: Any, caplog: pytest.LogCaptureFixture
) -> None:
    saas.give(payer.uid, SECONDS, 3600)

    await live_part(payer, 25)
    with caplog.at_level(logging.INFO):
        await live_part(payer, 40)

    assert [float(u["amount"]) for u in saas.recorded(payer.uid, SECONDS)] == [25, 15]
    assert coins(saas, payer) == 0
    line = [r.getMessage() for r in caplog.records if "sub.metered" in r.message][-1]
    assert "seconds=15 " in line
    assert "overflow_seconds=0 " in line
    assert "covered_seconds=40" in line


async def test_a_shorter_later_part_draws_nothing(saas: FakeSaas, payer: Any) -> None:
    saas.give(payer.uid, SECONDS, 3600)

    await live_part(payer, 40)
    await live_part(payer, 10)

    assert seconds_drawn(saas, payer) == pytest.approx(40)
    assert coins(saas, payer) == 0


async def test_three_live_links_cost_the_longest_one(
    saas: FakeSaas, payer: Any
) -> None:
    saas.give(payer.uid, SECONDS, 3600)

    for seconds in (5, 30, 12):
        await live_part(payer, seconds)

    assert seconds_drawn(saas, payer) == pytest.approx(30)
    assert saas.left(payer.uid, SECONDS) == pytest.approx(3570)
    assert coins(saas, payer) == 0


async def test_two_parts_that_end_at_the_same_time_do_not_both_draw(
    saas: FakeSaas, payer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    saas.give(payer.uid, SECONDS, 3600)
    read = dictation_sub.read_seconds

    async def slow_read(user_id: str, workspace_id: str | None) -> object:
        # Both parts have their claim before either one draws.
        await asyncio.sleep(0.05)
        return await read(user_id, workspace_id)

    monkeypatch.setattr(dictation_sub, "read_seconds", slow_read)

    await asyncio.gather(*(live_part(payer, 25) for _ in range(4)))

    assert seconds_drawn(saas, payer) == pytest.approx(25)
    assert len(saas.recorded(payer.uid, SECONDS)) == 1
    assert coins(saas, payer) == 0


async def test_metering_the_same_part_again_draws_nothing_more(
    saas: FakeSaas, payer: Any
) -> None:
    saas.give(payer.uid, SECONDS, 3600)

    task_uid = await live_part(payer, 25)
    await live_part(payer, 25, task_uid=task_uid)

    assert seconds_drawn(saas, payer) == pytest.approx(25)
    assert len([p for p in saas.posts if p["asset"] == SECONDS]) == 1
    record = await attempt_seconds.find(payer.uid, ATTEMPT)
    assert len(record["claims"]) == 1
    assert record["user_id"] == payer.uid
    assert record["attempt_id"] == ATTEMPT
    assert record["expires_at"] - record["created_at"] == attempts.WINDOW


async def test_another_attempt_and_another_user_draw_their_own_seconds(
    saas: FakeSaas, payer: Any
) -> None:
    other = a_user()
    saas.give(payer.uid, SECONDS, 3600)
    saas.give(other.uid, SECONDS, 3600)

    await live_part(payer, 25)
    await live_part(payer, 25, attempt="dictation-2")
    await live_part(other, 25)

    assert seconds_drawn(saas, payer) == pytest.approx(50)
    assert seconds_drawn(saas, other) == pytest.approx(25)


async def test_parts_without_an_attempt_each_draw_their_seconds(
    saas: FakeSaas, payer: Any
) -> None:
    saas.give(payer.uid, SECONDS, 3600)

    await live_part(payer, 25, attempt=None)
    await live_part(payer, 25, attempt=None)

    assert seconds_drawn(saas, payer) == pytest.approx(50)
    # Each has its own record (so a failed draw is settled later), not a
    # shared one.
    records = await attempt_seconds._records().find({"user_id": payer.uid}).to_list()
    assert len(records) == 2
    assert all(r["standalone"] and len(r["claims"]) == 1 for r in records)


# --- seconds and coins together ---------------------------------------------


async def test_a_replay_after_an_overflow_is_not_charged_again(
    saas: FakeSaas, payer: Any
) -> None:
    saas.give(payer.uid, SECONDS, 10)

    # 25 s with 10 s left: 10 s from the subscription, 15 s in coins.
    await live_part(payer, 25)
    assert seconds_drawn(saas, payer) == pytest.approx(10)
    assert coins(saas, payer) == pytest.approx(15 * PER_SECOND)

    # The retry replays the same 25 s; the user has bought more meanwhile.
    saas.give(payer.uid, SECONDS, 3600)
    await live_part(payer, 25)

    assert seconds_drawn(saas, payer) == pytest.approx(10)
    assert saas.left(payer.uid, SECONDS) == 3600
    assert coins(saas, payer) == pytest.approx(15 * PER_SECOND)


async def test_a_longer_replay_after_an_overflow_pays_only_the_new_audio(
    saas: FakeSaas, payer: Any
) -> None:
    saas.give(payer.uid, SECONDS, 10)
    await live_part(payer, 25)

    # 40 s now, nothing left: only the 15 new seconds are charged, in coins.
    await live_part(payer, 40)

    assert seconds_drawn(saas, payer) == pytest.approx(10)
    assert coins(saas, payer) == pytest.approx(30 * PER_SECOND)


async def test_the_batch_fallback_of_covered_audio_costs_no_coins(
    saas: FakeSaas, payer: Any, caplog: pytest.LogCaptureFixture
) -> None:
    saas.give(payer.uid, SECONDS, 3600)
    await live_part(payer, 25)

    with caplog.at_level(logging.INFO):
        usage = await batch_part(payer, 25)

    assert coins(saas, payer) == 0
    assert seconds_drawn(saas, payer) == pytest.approx(25)
    # The caller records 0 on its task, as for a part the attempt covers.
    assert float(usage.amount) == pytest.approx(0)
    assert "billing.attempt_seconds_applied" in caplog.text


async def test_the_batch_fallback_pays_coins_only_for_the_uncovered_audio(
    saas: FakeSaas, payer: Any
) -> None:
    saas.give(payer.uid, SECONDS, 3600)
    await live_part(payer, 25)

    await batch_part(payer, 40)

    [usage] = saas.recorded(payer.uid, "coin")
    assert float(usage["amount"]) == pytest.approx(15 * PER_SECOND)
    assert usage["meta_data"]["attempt_seconds_covered"] == pytest.approx(25)
    assert usage["meta_data"]["attempt_price_before_seconds"] == pytest.approx(
        40 * PER_SECOND
    )
    assert usage["meta_data"]["attempt_id"] == ATTEMPT


async def test_the_batch_fallback_after_seconds_and_overflow_coins(
    saas: FakeSaas, payer: Any
) -> None:
    saas.give(payer.uid, SECONDS, 10)
    # 10 s in seconds and 15 s in coins.
    await live_part(payer, 25)

    await batch_part(payer, 25)
    assert coins(saas, payer) == pytest.approx(15 * PER_SECOND)

    # A second upload of 30 s: 5 s are new.
    await batch_part(payer, 30)
    assert coins(saas, payer) == pytest.approx(20 * PER_SECOND)
    assert seconds_drawn(saas, payer) == pytest.approx(10)


async def test_a_live_coin_session_of_the_attempt_counts_the_seconds_too(
    saas: FakeSaas, payer: Any
) -> None:
    saas.give(payer.uid, SECONDS, 25)
    await live_part(payer, 25)

    # The retry found no seconds left and ran as a coin session.
    await live_part(payer, 25, subscription=False)
    assert coins(saas, payer) == 0

    await live_part(payer, 31, subscription=False)
    assert coins(saas, payer) == pytest.approx(6 * PER_SECOND)


async def test_audio_paid_in_coins_first_is_not_drawn_in_seconds_by_the_replay(
    saas: FakeSaas, payer: Any
) -> None:
    # The first link ran on coins (the session limit was reached).
    await live_part(payer, 25, subscription=False)
    assert coins(saas, payer) == pytest.approx(25 * PER_SECOND)

    # The retry replays the same audio as a subscription session.
    saas.give(payer.uid, SECONDS, 3600)
    await live_part(payer, 25)

    assert seconds_drawn(saas, payer) == 0
    assert coins(saas, payer) == pytest.approx(25 * PER_SECOND)

    # A longer replay draws only the new audio.
    await live_part(payer, 40)

    assert seconds_drawn(saas, payer) == pytest.approx(15)
    assert coins(saas, payer) == pytest.approx(25 * PER_SECOND)


async def test_new_audio_after_an_overflow_is_drawn_when_seconds_are_back(
    saas: FakeSaas, payer: Any
) -> None:
    saas.give(payer.uid, SECONDS, 10)
    # 10 s in seconds, 15 s in coins.
    await live_part(payer, 25)

    saas.give(payer.uid, SECONDS, 3600)
    await live_part(payer, 40)

    # The 15 new seconds come from the subscription, not from coins.
    assert seconds_drawn(saas, payer) == pytest.approx(25)
    assert coins(saas, payer) == pytest.approx(15 * PER_SECOND)


# --- nothing changes without a seconds record --------------------------------


async def test_an_attempt_without_seconds_is_charged_as_before(
    saas: FakeSaas, payer: Any
) -> None:
    await live_part(payer, 25, subscription=False)
    await batch_part(payer, 30)

    # The coin ledger's rule: the attempt costs its most expensive part.
    assert coins(saas, payer) == pytest.approx(30 * PER_SECOND)
    assert [float(u["amount"]) for u in saas.recorded(payer.uid, "coin")] == [
        pytest.approx(25 * PER_SECOND),
        pytest.approx(5 * PER_SECOND),
    ]
    for usage in saas.recorded(payer.uid, "coin"):
        assert "attempt_seconds_covered" not in usage["meta_data"]
    assert await attempt_seconds.find(payer.uid, ATTEMPT) is None


async def test_a_meeting_attempt_never_reads_the_seconds_record(
    saas: FakeSaas, payer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def never(*_: object) -> None:
        raise AssertionError

    monkeypatch.setattr(attempt_seconds, "covered", never)

    await realtime.meter_realtime_session(
        user_id=payer.uid,
        model="stt-rt",
        final_audio_proc_ms=None,
        total_audio_proc_ms=None,
        task_uid=f"rt-{uuid4()}",
        audio_duration_ms=25_000,
        attempt_id="meeting-1",
        attempt_mode="segments",
    )

    assert coins(saas, payer) == pytest.approx(25 * PER_SECOND)


async def test_an_unreadable_seconds_record_keeps_the_price(
    saas: FakeSaas,
    payer: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    saas.give(payer.uid, SECONDS, 3600)
    await live_part(payer, 25)

    async def broken(*_: object) -> None:
        raise ConnectionError

    monkeypatch.setattr(attempt_seconds, "covered", broken)
    with caplog.at_level(logging.WARNING):
        await batch_part(payer, 25)

    assert coins(saas, payer) == pytest.approx(25 * PER_SECOND)
    assert "billing.attempt_seconds_unreadable" in caplog.text


async def test_a_coin_part_without_a_duration_keeps_its_price(
    saas: FakeSaas, payer: Any, caplog: pytest.LogCaptureFixture
) -> None:
    saas.give(payer.uid, SECONDS, 3600)
    await live_part(payer, 25)

    with caplog.at_level(logging.WARNING):
        await batch_part(payer, 25, duration_in_meta=False)

    assert coins(saas, payer) == pytest.approx(25 * PER_SECOND)
    assert "billing.attempt_seconds_no_duration" in caplog.text


# --- failures ----------------------------------------------------------------


async def test_a_refused_draw_goes_to_coins_and_is_not_drawn_by_the_replay(
    saas: FakeSaas, payer: Any
) -> None:
    saas.give(payer.uid, SECONDS, 3600)
    saas.fail_usage[SECONDS] = 402

    await live_part(payer, 25)
    assert coins(saas, payer) == pytest.approx(25 * PER_SECOND)

    del saas.fail_usage[SECONDS]
    await live_part(payer, 25)
    await batch_part(payer, 25)

    assert seconds_drawn(saas, payer) == 0
    assert coins(saas, payer) == pytest.approx(25 * PER_SECOND)


async def test_seconds_with_an_unknown_outcome_are_never_charged_twice(
    saas: FakeSaas, payer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(finance.asyncio, "sleep", no_sleep)
    saas.give(payer.uid, SECONDS, 3600)
    saas.fail_usage[SECONDS] = 503

    # saas may have recorded the 25 s: a replay draws nothing for them.
    task_uid = await live_part(payer, 25)
    del saas.fail_usage[SECONDS]
    await live_part(payer, 25)

    assert saas.usages == {}

    # The same metering again asks saas again, under the same key.
    await live_part(payer, 25, task_uid=task_uid)

    [usage] = saas.recorded(payer.uid, SECONDS)
    assert float(usage["amount"]) == pytest.approx(25)
    assert usage["idempotency_key"] == (
        f"ai-toolkit:transcribe:{task_uid}:dictation_seconds"
    )
    assert coins(saas, payer) == 0


async def test_an_unreachable_seconds_record_charges_nothing_and_is_reported(
    saas: FakeSaas,
    payer: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    saas.give(payer.uid, SECONDS, 3600)

    async def broken(*_: object) -> None:
        raise ConnectionError

    monkeypatch.setattr(attempt_seconds, "claim", broken)
    with caplog.at_level(logging.WARNING):
        await live_part(payer, 25)

    assert saas.posts == []
    assert "dictation_sub.meter_failed" in caplog.text


# --- the record --------------------------------------------------------------


async def test_claims_are_the_audio_above_every_earlier_claim(leases: Any) -> None:
    user_id = a_user().uid

    sizes = [
        (await attempt_seconds.claim(user_id, "a", f"k-{n}", upto)).seconds
        for n, upto in enumerate([10, 4, 25, 31.5])
    ]

    assert sizes == [10, 0, 15, 6.5]
    # For live parts, claims without an outcome count as covered.
    assert await attempt_seconds.covered(user_id, "a") == pytest.approx(31.5)
    # For coin parts, only what saas recorded counts.
    assert await attempt_seconds.covered(user_id, "a", confirmed_only=True) == 0
    await attempt_seconds.set_drawn(user_id, "a", "k-0", 10)
    await attempt_seconds.set_drawn(user_id, "a", "k-2", 3)
    assert await attempt_seconds.covered(user_id, "a") == pytest.approx(10 + 3 + 6.5)
    assert await attempt_seconds.covered(
        user_id, "a", confirmed_only=True
    ) == pytest.approx(13)
    again = await attempt_seconds.claim(user_id, "a", "k-2", 25)
    assert (again.seconds, again.drawn) == (15, 3)
    assert await attempt_seconds.covered(user_id, "missing") is None


async def test_many_simultaneous_claims_share_the_audio_once(leases: Any) -> None:
    user_id = a_user().uid

    claims = await asyncio.gather(
        *(attempt_seconds.claim(user_id, "a", f"k-{n}", 25) for n in range(10))
    )

    joined = [c for c in claims if c is not None]
    assert sorted(c.seconds for c in joined) == [0, 0, 0, 25]
    record = await attempt_seconds.find(user_id, "a")
    assert len(record["claims"]) == attempt_seconds.MAX_CLAIMS
