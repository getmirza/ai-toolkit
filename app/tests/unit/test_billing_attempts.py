"""
One transcription attempt is charged once (owner rule, 2026-11-12).

2026-11-12: a keyboard dictation got no text from the live (realtime) link,
so the keyboard sent the same audio again as a batch task. The live session
and the batch task were each charged: one attempt, two charges.

Now the keyboard sends one ``attempt_id`` with both. All charges of one
attempt together cost what the most expensive part costs, never the sum.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import httpx
import pytest

from apps.transcribe import realtime
from utils.billing import attempts, finance, refunds
from utils.tracing import bind_trace_id, reset_trace_id

pytestmark = pytest.mark.unit

# The saas fixture turns asyncio.sleep off (no retry waits); keep the real one.
_real_sleep = asyncio.sleep

# Soniox at the default price: 1 coin a minute with a 1.2 markup.
PER_SECOND = 1.2 / 60


class FakeSaas:
    """The saas usage API: one usage per idempotency key, like the real one."""

    def __init__(self) -> None:
        self.posts: list[dict[str, Any]] = []
        self.usages: dict[str, dict[str, Any]] = {}
        self.by_key: dict[str, str] = {}
        self.fail_with: int | None = None
        self.delay = 0.0

    async def post(self, path: str, json: dict[str, Any]) -> httpx.Response:
        request = httpx.Request("POST", f"https://saas.test{path}")
        self.posts.append(json)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail_with:
            return httpx.Response(self.fail_with, json={}, request=request)
        key = json.get("idempotency_key")
        if key and key in self.by_key:
            usage = self.usages[self.by_key[key]]
        else:
            uid = str(uuid4())
            usage = {**json, "uid": uid, "cancelled": False}
            self.usages[uid] = usage
            if key:
                self.by_key[key] = uid
        return httpx.Response(200, json=usage, request=request)

    def live(self, user_id: str) -> list[Decimal]:
        return [
            Decimal(str(u["amount"]))
            for u in self.usages.values()
            if u["user_id"] == user_id and not u["cancelled"]
        ]

    def total(self, user_id: str) -> float:
        return float(sum(self.live(user_id), Decimal(0)))


@pytest.fixture
def saas(monkeypatch: pytest.MonkeyPatch) -> FakeSaas:
    fake = FakeSaas()

    @asynccontextmanager
    async def client() -> AsyncGenerator[FakeSaas]:
        yield fake

    async def cancel(usage_id: str | None) -> None:
        fake.usages[str(usage_id)]["cancelled"] = True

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
    monkeypatch.setattr(finance, "cancel_usage", cancel)
    monkeypatch.setattr(refunds.Settings, "refund_failed_tasks_enabled", True)
    monkeypatch.setattr(finance.asyncio, "sleep", _no_sleep)
    return fake


async def _no_sleep(_: float) -> None:
    return None


async def live_charge(
    user: str, attempt: str | None, seconds: float, mode: str | None = None
) -> None:
    """Charge a live session the way the realtime bridge does when it ends."""
    extra = {"attempt_mode": mode} if mode else {}
    await realtime.meter_realtime_session(
        user_id=user,
        model="stt-rt",
        final_audio_proc_ms=None,
        total_audio_proc_ms=None,
        task_uid=f"rt-{uuid4()}",
        audio_duration_ms=seconds * 1000,
        attempt_id=attempt,
        **extra,
    )


async def batch_charge(
    user: str, attempt: str | None, seconds: float, task_uid: str | None = None
) -> object:
    """Charge a batch task the way it is charged when its text is ready."""
    meta: dict[str, Any] = {
        "service": "transcribe",
        "provider": "soniox",
        "task_uid": task_uid or f"batch-{uuid4()}",
    }
    if attempt:
        meta["attempt_id"] = attempt
    return await finance.meter_cost(
        user,
        finance.estimate_transcribe_cost(minutes=seconds / 60),
        meta_data=meta,
    )


def user() -> str:
    return f"user-{uuid4()}"


# --- the reported case -------------------------------------------------------


async def test_live_then_batch_of_one_attempt_is_charged_once(
    db: None, saas: FakeSaas
) -> None:
    # The 2026-11-12 case: 1.1 s went through the live link, then the whole
    # 2.3 s recording was sent again as a batch task.
    payer = user()
    await live_charge(payer, "op-1", 1.1)
    await batch_charge(payer, "op-1", 2.3)

    # One attempt costs its whole audio once (2.3 s), not 1.1 s + 2.3 s.
    assert saas.total(payer) == pytest.approx(2.3 * PER_SECOND)


async def test_a_cheaper_second_part_adds_nothing(db: None, saas: FakeSaas) -> None:
    payer = user()
    await live_charge(payer, "op-1", 3.0)
    await batch_charge(payer, "op-1", 2.0)

    assert len(saas.live(payer)) == 1
    assert saas.total(payer) == pytest.approx(3.0 * PER_SECOND)


async def test_batch_first_then_live_is_also_charged_once(
    db: None, saas: FakeSaas
) -> None:
    payer = user()
    await batch_charge(payer, "op-1", 2.0)
    await live_charge(payer, "op-1", 2.0)

    assert len(saas.live(payer)) == 1
    assert saas.total(payer) == pytest.approx(2.0 * PER_SECOND)


async def test_live_link_retries_of_one_attempt_are_charged_once(
    db: None, saas: FakeSaas
) -> None:
    # A retried live link replays everything recorded so far.
    payer = user()
    await live_charge(payer, "op-1", 1.0)
    await live_charge(payer, "op-1", 2.5)

    assert saas.total(payer) == pytest.approx(2.5 * PER_SECOND)


# --- unchanged behaviour -------------------------------------------------------


async def test_batch_without_attempt_is_charged_as_before(
    db: None, saas: FakeSaas
) -> None:
    payer = user()
    task_uid = f"batch-{uuid4()}"
    await batch_charge(payer, None, 2.0, task_uid=task_uid)

    assert saas.total(payer) == pytest.approx(2.0 * PER_SECOND)
    assert saas.posts[0]["idempotency_key"] == f"ai-toolkit:transcribe:{task_uid}"
    assert "attempt_id" not in saas.posts[0]["meta_data"]


async def test_live_only_is_charged_once(db: None, saas: FakeSaas) -> None:
    payer = user()
    await live_charge(payer, "op-1", 2.0)

    assert len(saas.live(payer)) == 1
    assert saas.total(payer) == pytest.approx(2.0 * PER_SECOND)


async def test_old_clients_two_tasks_without_attempt_are_two_charges(
    db: None, saas: FakeSaas
) -> None:
    # Without an attempt id nothing ties two requests together: as today.
    payer = user()
    await live_charge(payer, None, 1.0)
    await batch_charge(payer, None, 1.0)

    assert len(saas.live(payer)) == 2


async def test_attempts_of_different_users_do_not_mix(db: None, saas: FakeSaas) -> None:
    first, second = user(), user()
    await live_charge(first, "op-1", 2.0)
    await batch_charge(second, "op-1", 2.0)

    assert saas.total(first) == pytest.approx(2.0 * PER_SECOND)
    assert saas.total(second) == pytest.approx(2.0 * PER_SECOND)


async def test_an_invalid_attempt_id_is_ignored(db: None, saas: FakeSaas) -> None:
    payer = user()
    await batch_charge(payer, "x" * 500, 1.0)

    assert saas.total(payer) == pytest.approx(1.0 * PER_SECOND)
    assert "attempt_id" not in saas.posts[0]["meta_data"]


# --- retries, failures, concurrency ------------------------------------------


async def test_a_retried_charge_of_the_same_task_is_not_charged_again(
    db: None, saas: FakeSaas
) -> None:
    payer = user()
    await live_charge(payer, "op-1", 1.0)
    task_uid = f"batch-{uuid4()}"
    first = await batch_charge(payer, "op-1", 3.0, task_uid=task_uid)
    again = await batch_charge(payer, "op-1", 3.0, task_uid=task_uid)

    assert saas.total(payer) == pytest.approx(3.0 * PER_SECOND)
    assert getattr(first, "uid", None) == getattr(again, "uid", None)
    # The retry asked saas for the same usage (same key, same amount).
    assert saas.posts[-1]["idempotency_key"] == saas.posts[-2]["idempotency_key"]
    assert saas.posts[-1]["amount"] == saas.posts[-2]["amount"]


async def test_a_refused_charge_leaves_the_attempt_open(
    db: None, saas: FakeSaas
) -> None:
    payer = user()
    await live_charge(payer, "op-1", 1.0)
    task_uid = f"batch-{uuid4()}"
    saas.fail_with = 402
    with pytest.raises(httpx.HTTPStatusError):
        await batch_charge(payer, "op-1", 3.0, task_uid=task_uid)
    saas.fail_with = None
    await batch_charge(payer, "op-1", 3.0, task_uid=task_uid)

    assert saas.total(payer) == pytest.approx(3.0 * PER_SECOND)


async def test_an_unclear_failure_never_leads_to_a_second_charge(
    db: None, saas: FakeSaas
) -> None:
    # saas down (5xx): it may have recorded the usage, so the reserved part
    # stays and a later part of the attempt is not charged on top of it.
    payer = user()
    task_uid = f"batch-{uuid4()}"
    saas.fail_with = 503
    with pytest.raises(httpx.HTTPStatusError):
        await batch_charge(payer, "op-1", 3.0, task_uid=task_uid)
    saas.fail_with = None
    await live_charge(payer, "op-1", 3.0)

    assert saas.total(payer) == 0


async def test_a_failed_batch_task_refunds_only_its_own_part(
    db: None, saas: FakeSaas
) -> None:
    # The batch task is charged, then fails: its part is refunded, the live
    # part stays. The attempt is still charged once.
    payer = user()
    await live_charge(payer, "op-1", 1.0)
    task_uid = f"batch-{uuid4()}"
    await batch_charge(payer, "op-1", 3.0, task_uid=task_uid)

    await refunds.refund_task(task_uid, reason="task_failed")

    assert saas.total(payer) == pytest.approx(1.0 * PER_SECOND)
    # A later try of the same attempt can charge again up to its full price.
    await batch_charge(payer, "op-1", 3.0)
    assert saas.total(payer) == pytest.approx(3.0 * PER_SECOND)


class _SlowReads:
    """The attempt record, with a pause after each read: parts interleave."""

    def __init__(self, ledger: Any) -> None:
        self._ledger = ledger
        self.lost_races = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ledger, name)

    async def find_one(self, *args: Any, **kwargs: Any) -> Any:
        row = await self._ledger.find_one(*args, **kwargs)
        await _real_sleep(0.005)
        return row

    async def update_one(self, *args: Any, **kwargs: Any) -> Any:
        result = await self._ledger.update_one(*args, **kwargs)
        if "version" in args[0] and not result.modified_count:
            self.lost_races += 1
        return result


async def test_concurrent_parts_of_one_attempt_are_charged_once(
    db: None, saas: FakeSaas, monkeypatch: pytest.MonkeyPatch
) -> None:
    payer = user()
    slow = _SlowReads(attempts._ledger())
    monkeypatch.setattr(attempts, "_ledger", lambda: slow)
    # Up to what one dictation makes: 4 live links and 2 batch tasks.
    await asyncio.gather(
        *(live_charge(payer, "op-1", 2.0) for _ in range(4)),
        *(batch_charge(payer, "op-1", 2.0) for _ in range(2)),
    )

    assert slow.lost_races > 0  # the parts really raced
    assert len(saas.live(payer)) == 1
    assert saas.total(payer) == pytest.approx(2.0 * PER_SECOND)


# --- support can follow the attempt -----------------------------------------


async def test_every_part_is_recorded_with_attempt_trace_amount_and_source(
    db: None, saas: FakeSaas
) -> None:
    payer = user()
    token = bind_trace_id("0190a5d2-3c4b-7d6e-8f90-a1b2c3d4e5f6")
    try:
        await live_charge(payer, "op-1", 1.0)
        await batch_charge(payer, "op-1", 3.0)
        await batch_charge(payer, "op-1", 2.0)
    finally:
        reset_trace_id(token)

    record = await attempts.find(payer, "op-1")
    assert record is not None
    parts = record["parts"]
    assert [p["source"] for p in parts] == ["realtime", "batch", "batch"]
    assert [p["charged"] for p in parts] == pytest.approx([
        1.0 * PER_SECOND,
        2.0 * PER_SECOND,
        0.0,
    ])
    assert [p["requested"] for p in parts] == pytest.approx([
        1.0 * PER_SECOND,
        3.0 * PER_SECOND,
        2.0 * PER_SECOND,
    ])
    assert {p["trace_id"] for p in parts} == {"0190a5d2-3c4b-7d6e-8f90-a1b2c3d4e5f6"}
    assert all(p["task_uid"] for p in parts)
    assert parts[0]["usage_id"] and parts[1]["usage_id"]
    assert parts[2]["usage_id"] is None

    rows = (
        await refunds
        ._ledger()
        .find({"attempt_id": "op-1", "user_id": payer})
        .to_list(None)
    )
    assert sorted(r["source"] for r in rows) == ["batch", "realtime"]
    assert {r["trace_id"] for r in rows} == {"0190a5d2-3c4b-7d6e-8f90-a1b2c3d4e5f6"}

    # Each charge sent to saas names its attempt.
    assert all(p["meta_data"]["attempt_id"] == "op-1" for p in saas.posts)


# --- the attempt record itself fails ------------------------------------------


async def test_a_broken_attempt_record_is_a_counted_failure_not_a_charge(
    db: None, saas: FakeSaas, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Without the record the server cannot know what was already charged;
    # it does not guess (the caller logs it as an unbilled usage).
    async def broken(**_: object) -> float:
        raise ConnectionError

    monkeypatch.setattr(attempts, "reserve", broken)
    before = finance.METER_FAILURES.value(reason="other")
    with pytest.raises(ConnectionError):
        await batch_charge(user(), "op-1", 2.0)

    assert saas.posts == []
    assert finance.METER_FAILURES.value(reason="other") == before + 1


async def test_bookkeeping_helpers_never_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> object:
        raise ConnectionError

    monkeypatch.setattr(attempts, "_ledger", broken)
    await attempts.release("u", "op-1", "k")
    await attempts.remember_usage("u", "op-1", "k", "usage-1")
    await attempts.refunded({"attempt_id": "op-1", "user_id": "u", "charge_key": "k"})
    await attempts.refunded({"attempt_id": "op-1"})  # an old row: nothing to do


def test_attempt_meta_reads_only_a_valid_id() -> None:
    assert attempts.attempt_meta(SimpleNamespace(meta_data={"attempt_id": "a-1"})) == {
        "attempt_id": "a-1"
    }
    assert attempts.attempt_meta(SimpleNamespace(meta_data={"attempt_id": 7})) == {}
    assert attempts.attempt_meta(SimpleNamespace(meta_data=None)) == {}
    assert attempts.attempt_meta(object()) == {}


async def test_releasing_an_unknown_part_changes_nothing(db: None) -> None:
    await attempts.release("nobody", "op-x", "k")
    assert await attempts.find("nobody", "op-x") is None


# --- an attempt is one dictation, not an open discount -------------------------


async def test_a_covered_part_returns_a_zero_usage_for_its_task(
    db: None, saas: FakeSaas
) -> None:
    # The task then records 0 for this part, not the full price.
    payer = user()
    await live_charge(payer, "op-1", 3.0)
    usage = await batch_charge(payer, "op-1", 2.0)

    assert usage is not None
    assert getattr(usage, "amount", None) == Decimal(0)
    assert getattr(usage, "uid", "x") is None
    assert len(saas.posts) == 1


async def test_more_batch_parts_than_one_dictation_makes_are_charged_on_their_own(
    db: None, saas: FakeSaas
) -> None:
    # A changed client reusing one id for many tasks gets no discount past
    # what one dictation can make (batch fallback + one recovery).
    payer = user()
    for _ in range(3):
        await batch_charge(payer, "op-1", 2.0)

    assert saas.total(payer) == pytest.approx(2 * 2.0 * PER_SECOND)
    assert saas.posts[-1]["meta_data"]["attempt_closed"] is True


async def test_an_old_attempt_takes_no_new_parts(db: None, saas: FakeSaas) -> None:
    payer = user()
    await live_charge(payer, "op-1", 2.0)
    await (
        refunds
        ._ledger()
        .database[attempts.COLLECTION]
        .update_one(
            {"_id": f"{payer}:op-1"},
            {"$set": {"created_at": datetime.now(UTC) - timedelta(days=8)}},
        )
    )
    await batch_charge(payer, "op-1", 2.0)

    assert saas.total(payer) == pytest.approx(2 * 2.0 * PER_SECOND)


async def test_a_retry_of_a_refunded_part_charges_nothing(
    db: None, saas: FakeSaas
) -> None:
    payer = user()
    task_uid = f"batch-{uuid4()}"
    await batch_charge(payer, "op-1", 2.0, task_uid=task_uid)
    await refunds.refund_task(task_uid, reason="task_failed")

    await batch_charge(payer, "op-1", 2.0, task_uid=task_uid)

    assert saas.total(payer) == 0
    record = await attempts.find(payer, "op-1")
    assert record is not None
    assert record["charged"] == pytest.approx(0)
    assert len(record["parts"]) == 1


async def test_the_part_charge_is_a_short_decimal(db: None, saas: FakeSaas) -> None:
    payer = user()
    await live_charge(payer, "op-1", 1.1)
    await batch_charge(payer, "op-1", 2.3)

    second = Decimal(str(saas.posts[-1]["amount"]))
    assert -second.as_tuple().exponent <= 6


# --- the Qalam app: live text while recording, then the file -------------------
#
# Owner decision 2026-11-13: a Qalam recording that first gives live text and
# then a file transcription is one attempt, charged once. Unlike the keyboard,
# a reconnect of the Qalam live text does NOT replay the recording: each live
# link carries new audio (``attempt_mode: "segments"``). So the live links add
# up, and the whole attempt costs max(sum of the live links, the file), once.
#
# Observed 2026-11-04 (production, read-only): a 33-minute recording had two
# live links (1108 s + 869.6 s) and then the file (1984.7 s); all three were
# charged in full, about 39.55 coins too much.

SEGMENTS = "segments"


async def test_qalam_live_links_then_the_file_are_charged_once(
    db: None, saas: FakeSaas
) -> None:
    payer = user()
    await live_charge(payer, "rec-1", 1108.0, SEGMENTS)
    await live_charge(payer, "rec-1", 869.6, SEGMENTS)
    await batch_charge(payer, "rec-1", 1984.7)

    assert saas.total(payer) == pytest.approx(1984.7 * PER_SECOND)


async def test_qalam_live_links_alone_are_each_charged(
    db: None, saas: FakeSaas
) -> None:
    # The file never came (deleted, signed out): the live links carried
    # different audio, so each is paid; a reconnect is not a free replay.
    payer = user()
    await live_charge(payer, "rec-1", 60.0, SEGMENTS)
    await live_charge(payer, "rec-1", 40.0, SEGMENTS)

    assert saas.total(payer) == pytest.approx(100.0 * PER_SECOND)


async def test_qalam_many_reconnects_then_the_file_are_charged_once(
    db: None, saas: FakeSaas
) -> None:
    # A long meeting on a weak network: the live text reconnects many times.
    # No live link may fall out of the attempt and be paid twice.
    payer = user()
    for _ in range(8):
        await live_charge(payer, "rec-1", 60.0, SEGMENTS)
    await batch_charge(payer, "rec-1", 480.0)

    assert saas.total(payer) == pytest.approx(480.0 * PER_SECOND)


async def test_qalam_the_more_expensive_side_is_paid_once(
    db: None, saas: FakeSaas
) -> None:
    payer = user()
    await live_charge(payer, "rec-1", 60.0, SEGMENTS)
    await live_charge(payer, "rec-1", 40.0, SEGMENTS)
    await batch_charge(payer, "rec-1", 90.0)

    assert saas.total(payer) == pytest.approx(100.0 * PER_SECOND)


async def test_qalam_a_failed_file_task_and_its_retry_are_charged_once(
    db: None, saas: FakeSaas
) -> None:
    payer = user()
    await live_charge(payer, "rec-1", 30.0, SEGMENTS)
    failed = f"batch-{uuid4()}"
    await batch_charge(payer, "rec-1", 80.0, task_uid=failed)
    await refunds.refund_task(failed, reason="task_failed")
    # The app makes a new task from the same upload, with the same attempt id.
    await batch_charge(payer, "rec-1", 80.0)

    assert saas.total(payer) == pytest.approx(80.0 * PER_SECOND)


async def test_qalam_without_attempt_id_is_charged_as_before(
    db: None, saas: FakeSaas
) -> None:
    # An older Qalam app sends no attempt id: live text and file are each
    # charged, exactly as today.
    payer = user()
    await live_charge(payer, None, 30.0)
    await batch_charge(payer, None, 30.0)

    assert saas.total(payer) == pytest.approx(60.0 * PER_SECOND)


async def test_an_unknown_attempt_mode_is_a_replay_as_before(
    db: None, saas: FakeSaas
) -> None:
    payer = user()
    await live_charge(payer, "op-1", 1.0, "something-else")
    await live_charge(payer, "op-1", 2.5, "something-else")

    assert saas.total(payer) == pytest.approx(2.5 * PER_SECOND)


async def test_qalam_live_parts_are_recorded_as_segments(
    db: None, saas: FakeSaas
) -> None:
    payer = user()
    await live_charge(payer, "rec-1", 60.0, SEGMENTS)
    await live_charge(payer, "rec-1", 40.0, SEGMENTS)

    record = await attempts.find(payer, "rec-1")
    assert record is not None
    assert [p["mode"] for p in record["parts"]] == [SEGMENTS, SEGMENTS]
    assert [p["charged"] for p in record["parts"]] == pytest.approx([
        60.0 * PER_SECOND,
        40.0 * PER_SECOND,
    ])
    assert all(
        saas_post["meta_data"].get("attempt_mode") == SEGMENTS
        for saas_post in saas.posts
    )


async def test_qalam_the_file_between_live_links_is_charged_once(
    db: None, saas: FakeSaas
) -> None:
    payer = user()
    await live_charge(payer, "rec-1", 60.0, SEGMENTS)
    await batch_charge(payer, "rec-1", 100.0)
    await live_charge(payer, "rec-1", 40.0, SEGMENTS)

    assert saas.total(payer) == pytest.approx(100.0 * PER_SECOND)


async def test_qalam_more_file_tasks_than_a_dictation_makes_stay_in_the_attempt(
    db: None, saas: FakeSaas
) -> None:
    # Found in review: the app makes a new task from the same upload after a
    # failed task, a lost task (404) or an empty text. Covered tasks (charge 0)
    # have no charge to refund, so they stay counted; the third task must not
    # be charged on its own on top of the live text.
    payer = user()
    await live_charge(payer, "rec-1", 60.0, SEGMENTS)
    for _ in range(4):
        await batch_charge(payer, "rec-1", 50.0)

    assert saas.total(payer) == pytest.approx(60.0 * PER_SECOND)


async def test_concurrent_qalam_parts_are_charged_once(
    db: None, saas: FakeSaas, monkeypatch: pytest.MonkeyPatch
) -> None:
    payer = user()
    slow = _SlowReads(attempts._ledger())
    monkeypatch.setattr(attempts, "_ledger", lambda: slow)
    await asyncio.gather(
        *(live_charge(payer, "rec-1", 30.0, SEGMENTS) for _ in range(4)),
        batch_charge(payer, "rec-1", 100.0),
    )

    assert slow.lost_races > 0  # the parts really raced
    assert saas.total(payer) == pytest.approx(120.0 * PER_SECOND)


async def test_a_refunded_qalam_live_link_stops_counting(
    db: None, saas: FakeSaas
) -> None:
    payer = user()
    task_uid = f"rt-{uuid4()}"
    await realtime.meter_realtime_session(
        user_id=payer,
        model="stt-rt",
        final_audio_proc_ms=None,
        total_audio_proc_ms=None,
        task_uid=task_uid,
        audio_duration_ms=60_000,
        attempt_id="rec-1",
        attempt_mode=SEGMENTS,
    )
    await refunds.refund_task(task_uid, reason="test")
    await batch_charge(payer, "rec-1", 50.0)

    assert saas.total(payer) == pytest.approx(50.0 * PER_SECOND)
