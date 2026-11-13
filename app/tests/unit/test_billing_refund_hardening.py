"""Review findings on PR #116: overflow, explicit outcomes, load control, ordering."""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
import pytest

from apps.insights import routes as insights_routes
from tests.unit.test_billing_refund_outcomes import (
    NOW,
    TRACE,
    FakeSaas,
    _busy,
    _charged,
    _conflict,
    _row,
    clean_ledgers,
    saas,
)
from utils.billing import attempts, finance, refunds

pytestmark = pytest.mark.unit

# Fixtures shared with the sibling test module (pytest finds them by name here).
SHARED_FIXTURES = (saas, clean_ledgers)


# --- 1. the backoff cannot overflow --------------------------------------


@pytest.mark.parametrize("count", [1, 6, 42, 10_000, 10**12])
def test_the_retry_delay_is_bounded_for_any_attempt_count(count: int) -> None:
    delay = refunds._retry_delay(count, None)
    assert timedelta(0) < delay <= refunds.RETRY_MAX_DELAY
    if count >= 10:
        assert (
            delay == refunds.RETRY_MAX_DELAY or delay >= refunds.RETRY_MAX_DELAY * 0.7
        )


async def test_a_row_failing_for_a_day_keeps_retrying(db: None, saas: FakeSaas) -> None:
    task, usage = await _charged()
    await refunds._ledger().update_one(
        {"_id": usage}, {"$set": {"refund_attempts": 40}}
    )
    saas.answer(_busy())

    await refunds.refund_task(task, reason="task_failed")

    assert (await _row(usage))["refund_state"] == "pending"


# --- 2. an explicit outcome -----------------------------------------------


async def test_the_outcome_says_refunded_pending_or_needs_review(
    db: None, saas: FakeSaas
) -> None:
    task, _ = await _charged()
    saas.answer(httpx.Response(200, json={}))
    done = await refunds.refund_task_outcome(task, reason="undelivered")
    assert (done.outcome, done.refunded, done.pending, done.needs_review) == (
        "refunded",
        1,
        0,
        0,
    )

    task, _ = await _charged()
    saas.answer(_busy())
    waiting = await refunds.refund_task_outcome(task, reason="undelivered")
    assert (waiting.outcome, waiting.refunded, waiting.pending) == ("pending", 0, 1)
    # A repeat before the row is due still says pending (it did not become refunded).
    again = await refunds.refund_task_outcome(task, reason="undelivered")
    assert again.outcome == "pending"

    task, _ = await _charged()
    saas.answer(_conflict())
    stuck = await refunds.refund_task_outcome(task, reason="undelivered")
    assert (stuck.outcome, stuck.needs_review) == ("needs_review", 1)
    assert (await refunds.refund_task_outcome(task, reason="x")).outcome == (
        "needs_review"
    )


async def test_a_task_with_nothing_to_refund_is_refunded(
    db: None, saas: FakeSaas
) -> None:
    out = await refunds.refund_task_outcome(str(uuid4()), reason="undelivered")
    assert out.outcome == "refunded" and out.refunded == 0


KEY = "test-events-key"
HEADERS = {"X-Mirza-Events-Key": KEY}


@pytest.fixture
def events_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(
        insights_routes,
        "get_settings",
        lambda: SimpleNamespace(mirza_events_api_key=KEY),
    )


async def _done_task():
    from fastapi_mongo_base.tasks import TaskStatusEnum

    from tests.unit.test_billing_refund_route import _ocr_task

    return await _ocr_task(TaskStatusEnum.completed)


async def _route_charged(saas_: FakeSaas) -> str:
    from types import SimpleNamespace

    from utils.billing import refunds as r

    task = await _done_task()
    usage = SimpleNamespace(uid=str(uuid4()), amount=2.0)
    await r.remember_charge(usage, {"service": "ocr", "task_uid": task.uid})
    return task.uid


async def test_the_route_does_not_answer_200_for_a_refund_that_is_not_done(
    db: None, client: httpx.AsyncClient, events_key: None, saas: FakeSaas
) -> None:
    url = "/billing/tasks/{}/refund"
    body = {"reason": "undelivered"}

    uid = await _route_charged(saas)
    saas.answer(httpx.Response(200, json={}))
    ok = await client.post(url.format(uid), json=body, headers=HEADERS)
    assert ok.status_code == 200 and ok.json()["outcome"] == "refunded"
    assert ok.json()["refunded"] == 1

    uid = await _route_charged(saas)
    saas.answer(_busy("7"))
    busy = await client.post(url.format(uid), json=body, headers=HEADERS)
    assert busy.status_code == 503
    assert busy.json()["outcome"] == "pending" and busy.json()["refunded"] == 0
    assert busy.headers["Retry-After"]

    uid = await _route_charged(saas)
    saas.answer(_conflict())
    stuck = await client.post(url.format(uid), json=body, headers=HEADERS)
    assert stuck.status_code == 409
    assert stuck.json()["outcome"] == "needs_review"
    assert stuck.json()["needs_review"] == 1


# --- 3. the back office sees refund states ------------------------------------


async def test_backoffice_shows_the_refund_state_and_allowlisted_code(
    db: None, client: httpx.AsyncClient
) -> None:
    from apps.backoffice import tasks as bo
    from tests.unit.backoffice_support import (
        READ_SCOPE,
        as_caller,
        human,
        new_user,
        seed_charge,
        seed_task,
    )

    user = new_user()
    task = await seed_task("OcrTask", user, status="error")
    await seed_charge(
        task, 2.0, refund_state="needs_review", error_code="refund_conflict"
    )
    await seed_charge(task, 1.0, refund_state="pending", error_code="usage_busy")

    with as_caller(human(READ_SCOPE)):
        row = (await client.get("/backoffice/tasks", params={"user_id": user})).json()[
            "items"
        ][0]
        detail = (await client.get(f"/backoffice/tasks/ocr/{task}")).json()
        bo._summary_cache.clear()
        summary = (await client.get("/backoffice/summary")).json()
        bo._summary_cache.clear()  # do not leak a cached summary into other tests

    assert row["refund_state"] == "needs_review"  # the worst state of its charges
    assert row["refund_error"] == "refund_conflict"
    states = sorted(c["refund_state"] for c in detail["cost"]["charges"])
    assert states == ["needs_review", "pending"]
    assert summary["refunds"]["needs_review"] >= 1
    assert summary["refunds"]["pending"] >= 1


# --- 4. load control -----------------------------------------------------------


async def test_a_100_task_outage_sends_far_fewer_than_300_requests(
    db: None, saas: FakeSaas
) -> None:
    tasks = [(await _charged())[0] for _ in range(100)]
    saas.answer(httpx.ReadTimeout("down"))

    for task in tasks:
        await refunds.refund_task(task, reason="task_failed")

    assert len(saas.calls) <= 2 * finance.BREAKER_THRESHOLD < 30
    states = {
        (await _row(u))["refund_state"] for u in [(await _row_of(t)) for t in tasks]
    }
    assert states == {"pending"}


async def _row_of(task: str) -> str:
    row = await refunds._ledger().find_one({"task_uid": task})
    return row["_id"]


async def test_the_breaker_closes_again_after_the_cool_down(
    db: None, saas: FakeSaas
) -> None:
    saas.answer(httpx.ReadTimeout("down"))
    for _ in range(3):  # open the breaker
        task, _ = await _charged()
        await refunds.refund_task(task, reason="task_failed")
    calls = len(saas.calls)
    held, _ = await _charged()
    await refunds.refund_task(held, reason="task_failed")
    assert len(saas.calls) == calls  # open: nothing is sent

    saas.later(seconds=finance.BREAKER_COOLDOWN + 1, hours=1)
    saas.answer(httpx.Response(200, json={}))
    assert await refunds.refund_task(held, reason="sweep") == 1
    assert len(saas.calls) == calls + 1


async def test_a_busy_or_4xx_answer_from_a_live_saas_does_not_trip_the_breaker(
    db: None, saas: FakeSaas
) -> None:
    saas.answer(_conflict())
    for _ in range(finance.BREAKER_THRESHOLD * 2):
        task, _ = await _charged()
        await refunds.refund_task(task, reason="task_failed")
    assert len(saas.calls) == finance.BREAKER_THRESHOLD * 2


async def test_the_sweep_stops_when_the_breaker_is_open_and_is_bounded(
    db: None, saas: FakeSaas
) -> None:
    for _ in range(refunds.SWEEP_MAX_ROWS + 20):
        await _charged()
    await refunds._ledger().update_many(
        {}, {"$set": {"created_at": NOW - timedelta(hours=1)}}
    )
    saas.answer(httpx.Response(200, json={}))
    monkey_status = AsyncMock(return_value="error")
    refunds.task_status, original = monkey_status, refunds.task_status
    try:
        counts = await refunds.sweep_once(now=NOW)
    finally:
        refunds.task_status = original
    assert 0 < counts["refunded"] <= refunds.SWEEP_MAX_ROWS


# --- 5. error codes are normalised -------------------------------------------


@pytest.mark.parametrize(
    "raw",
    ["email=private@example.test\nforged", "a b", "x" * 65, "", "çode", "a;b"],
)
async def test_a_hostile_error_code_is_stored_and_logged_as_unknown(
    db: None, saas: FakeSaas, caplog: pytest.LogCaptureFixture, raw: str
) -> None:
    task, usage = await _charged()
    saas.answer(httpx.Response(409, json={"error_code": raw}))
    with caplog.at_level("WARNING", logger=refunds.__name__):
        await refunds.refund_task(task, reason="task_failed")

    assert (await _row(usage))["last_refund_error"]["error_code"] == "unknown"
    assert "private@example.test" not in caplog.text and "forged" not in caplog.text


async def test_a_normal_error_code_is_kept(db: None, saas: FakeSaas) -> None:
    task, usage = await _charged()
    saas.answer(_conflict())
    await refunds.refund_task(task, reason="task_failed")
    assert (await _row(usage))["last_refund_error"]["error_code"] == "refund_conflict"


# --- (a) a missing finance key --------------------------------------------------


async def test_without_a_finance_key_the_row_stays_pending(
    db: None,
    saas: FakeSaas,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    task, usage = await _charged()
    monkeypatch.setattr(finance.Settings, "finance_api_key", None)
    before = finance.REFUND_MISCONFIGURED.value(reason="finance_key_missing")

    with caplog.at_level("ERROR", logger=finance.__name__):
        assert await refunds.refund_task(task, reason="task_failed") == 0

    row = await _row(usage)
    assert row["refunded_at"] is None and row["refund_state"] == "pending"
    assert saas.calls == []
    assert (
        finance.REFUND_MISCONFIGURED.value(reason="finance_key_missing") == before + 1
    )
    assert "finance_key_missing" in caplog.text


# --- (b) the attempt accounting and the ledger row ------------------------------


async def _attempt_charge(saas_: FakeSaas, amount: float = 3.0):
    """Make a charge of an attempt that the attempt ledger holds as charged."""
    user, attempt, key = str(uuid4()), "b" * 32, f"key-{uuid4()}"
    task, usage = await _charged(attempt_id=attempt)
    await attempts._ledger().insert_one({
        "_id": attempts._doc_id(user, attempt),
        "charged": amount,
        "version": 0,
        "parts": [{"key": key, "charged": amount, "usage_id": usage}],
    })
    await refunds._ledger().update_one(
        {"_id": usage}, {"$set": {"user_id": user, "charge_key": key}}
    )
    return task, usage, user, attempt


async def test_a_crash_after_saas_accepted_leaves_the_row_open_and_it_recovers(
    db: None, saas: FakeSaas, monkeypatch: pytest.MonkeyPatch
) -> None:
    task, usage, user, attempt = await _attempt_charge(saas)
    real = attempts._change_part
    monkeypatch.setattr(
        attempts, "_change_part", AsyncMock(side_effect=RuntimeError("db"))
    )

    assert await refunds.refund_task(task, reason="task_failed") == 0
    row = await _row(usage)
    assert row["refunded_at"] is None and row["refund_state"] == "pending"  # not lost

    monkeypatch.setattr(attempts, "_change_part", real)
    saas.later(hours=1)
    assert await refunds.refund_task(task, reason="sweep") == 1
    doc = await attempts._ledger().find_one({"_id": attempts._doc_id(user, attempt)})
    assert doc["charged"] == 0
    assert (await _row(usage))["refund_state"] == "refunded"


async def test_a_crash_between_the_accounting_and_the_row_is_safe(
    db: None, saas: FakeSaas
) -> None:
    task, usage, user, attempt = await _attempt_charge(saas)
    ledger = refunds._ledger()
    crashed = []

    class CrashOnMark:
        """The ledger, but the write that marks the row refunded fails once."""

        def __getattr__(self, name: str):
            return getattr(ledger, name)

        async def update_one(self, flt, update, *args, **kwargs):
            if not crashed and update.get("$set", {}).get("refund_state") == "refunded":
                crashed.append(True)
                msg = "crash"
                raise RuntimeError(msg)
            return await ledger.update_one(flt, update, *args, **kwargs)

    with patch.object(refunds, "_ledger", return_value=CrashOnMark()):
        assert await refunds.refund_task(task, reason="task_failed") == 0
    doc = await attempts._ledger().find_one({"_id": attempts._doc_id(user, attempt)})
    assert doc["charged"] == 0  # the accounting was done first
    assert (await _row(usage))["refunded_at"] is None  # the row is still open

    saas.later(hours=1)
    assert await refunds.refund_task(task, reason="sweep") == 1  # the row finishes
    doc = await attempts._ledger().find_one({"_id": attempts._doc_id(user, attempt)})
    assert doc["charged"] == 0  # and the part was not given back twice


# --- (c) a finished task's pending row is retried in the same sweep ------------


async def test_a_pending_row_of_a_finished_task_is_retried_in_the_same_sweep(
    db: None, saas: FakeSaas, monkeypatch: pytest.MonkeyPatch
) -> None:
    task, usage = await _charged()
    saas.answer(_busy())
    await refunds.refund_task(task, reason="undelivered", include_kept=True)
    saas.later(hours=1)
    saas.answer(httpx.Response(200, json={}))
    monkeypatch.setattr(refunds, "task_status", AsyncMock(return_value="completed"))

    counts = await refunds.sweep_once(now=saas.clock[0])

    assert counts["retried"] == 1
    assert (await _row(usage))["refund_state"] == "refunded"


# --- review round 2 -------------------------------------------------------------


def _held_transport(monkeypatch: pytest.MonkeyPatch, handler) -> None:
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def client():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://saas.test/"
        ) as c:
            yield c

    monkeypatch.setattr(finance, "get_ufaas_client", client)


async def test_overlapping_refunds_are_bounded_by_the_in_flight_limit(
    db: None, saas: FakeSaas, monkeypatch: pytest.MonkeyPatch
) -> None:
    """100 refunds start together and saas holds every answer: few get sent."""
    import asyncio

    tasks = [(await _charged())[0] for _ in range(100)]
    calls: list[str] = []
    release = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if len(calls) >= finance.CANCEL_IN_FLIGHT:
            release.set()  # the answers come only once the allowed ones are in
        await release.wait()
        return httpx.Response(503, json={"error_code": "cache_unavailable"})

    _held_transport(monkeypatch, handler)

    await asyncio.wait_for(
        asyncio.gather(*(refunds.refund_task(t, reason="end") for t in tasks)), 10
    )

    assert len(calls) <= finance.BREAKER_THRESHOLD + finance.CANCEL_IN_FLIGHT
    pending = await refunds._ledger().count_documents({"refund_state": "pending"})
    assert pending == 100


async def test_usage_busy_is_a_per_user_lock_not_an_outage(
    db: None, saas: FakeSaas
) -> None:
    saas.answer(_busy("1", "usage_busy"))
    for _ in range(finance.BREAKER_THRESHOLD * 2):
        task, _usage = await _charged()
        await refunds.refund_task(task, reason="task_failed")
    # Every refund got its full set of tries; the breaker never opened.
    assert len(saas.calls) == finance.BREAKER_THRESHOLD * 2 * finance.CANCEL_ATTEMPTS
    assert finance.cancel_breaker_wait() == 0


async def test_one_task_with_many_charges_respects_the_sweep_budget(
    db: None, saas: FakeSaas, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = str(uuid4())
    for _ in range(refunds.SWEEP_MAX_ROWS + 25):
        await refunds.remember_charge(
            SimpleNamespace(uid=str(uuid4()), amount=1.0),
            {"service": "ocr", "task_uid": task},
        )
    await refunds._ledger().update_many(
        {}, {"$set": {"created_at": NOW - timedelta(hours=1)}}
    )
    monkeypatch.setattr(refunds, "task_status", AsyncMock(return_value="error"))

    first = await refunds.sweep_once(now=NOW)
    assert first["refunded"] == refunds.SWEEP_MAX_ROWS
    assert len(saas.calls) == refunds.SWEEP_MAX_ROWS

    second = await refunds.sweep_once(now=NOW)  # the rest goes in the next sweep
    assert second["refunded"] == 25


async def test_pending_rows_that_are_not_due_do_not_use_the_budget(
    db: None, saas: FakeSaas, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = refunds._ledger()
    for i in range(200):
        await ledger.insert_one({
            "_id": f"future-{i}",
            "task_uid": f"a{i:03}",
            "amount": 1,
            "refunded_at": None,
            "kept": False,
            "refund_state": "pending",
            "next_retry_at": NOW + timedelta(hours=1),
            "created_at": NOW - timedelta(hours=1),
        })
    await ledger.insert_one({
        "_id": "due",
        "task_uid": "z-due",
        "amount": 1,
        "refunded_at": None,
        "kept": False,
        "refund_state": "pending",
        "next_retry_at": NOW - timedelta(seconds=1),
        "created_at": NOW - timedelta(hours=1),
    })
    monkeypatch.setattr(refunds, "task_status", AsyncMock(return_value="error"))

    await refunds.sweep_once(now=NOW)

    assert (await _row("due"))["refund_state"] == "refunded"
    assert saas.calls == ["/usages/due/cancel"]


async def test_the_oldest_due_rows_go_first(
    db: None, saas: FakeSaas, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = refunds._ledger()
    for i in range(refunds.SWEEP_MAX_ROWS + 1):
        await ledger.insert_one({
            "_id": f"u{i:03}",
            "task_uid": f"t{i:03}",
            "amount": 1,
            "refunded_at": None,
            "kept": True,  # only the due-retry pass sees these
            "refund_state": "pending",
            "next_retry_at": NOW - timedelta(minutes=i),  # u100 is the most overdue
            "created_at": NOW - timedelta(days=5),
        })
    monkeypatch.setattr(refunds, "task_status", AsyncMock(return_value="completed"))

    await refunds.sweep_once(now=NOW)

    assert (await _row(f"u{refunds.SWEEP_MAX_ROWS:03}"))["refund_state"] == "refunded"
    assert (await _row("u000"))["refund_state"] == "pending"  # the freshest waits


# --- review round 3 -------------------------------------------------------------

# Cancel answers captured from the real saas routes (0.1.19 and PR #11).
SAAS_PLAIN_200 = {
    "uid": "01a1d476-3e35-7bfb-9d91-60bbbf1614bd",
    "meta_data": None,
    "amount": "3.125",
    "consumptions": [{"enrollment_id": "e1", "amount": "-3.125"}],
}
SAAS_11_MANUAL_CREDIT = {
    "uid": "01a1d476-3e67-71c2-9c8f-cd5d3e8de4b6",
    "meta_data": {
        "refund_not_given_back": {
            "e1": {
                "amount": "3.125",
                "reason": "invoiced",
                "invoice_id": "inv-1",
                "manual_credit_needed": "true",
            }
        },
        "manual_credit_needed": True,
    },
    "amount": "3.125",
    "consumptions": [{"enrollment_id": "e1", "amount": "-3.125"}],
}


@pytest.mark.parametrize("body", [SAAS_PLAIN_200, {}, None])
async def test_a_plain_200_of_old_and_new_saas_is_refunded(
    db: None, saas: FakeSaas, body: dict | None
) -> None:
    # 0.1.19 and #11 answer the same way when the coins really went back, so the
    # toolkit cannot tell them apart: "refunded" is only true once #11 runs.
    task, usage = await _charged()
    saas.answer(
        httpx.Response(200, json=body) if body is not None else httpx.Response(204)
    )

    assert await refunds.refund_task(task, reason="task_failed") == 1
    assert (await _row(usage))["refund_state"] == "refunded"


async def test_a_200_that_says_manual_credit_is_needed_is_not_a_refund(
    db: None, saas: FakeSaas, caplog: pytest.LogCaptureFixture
) -> None:
    task, usage, user, attempt = await _attempt_charge(saas, amount=3.125)
    saas.answer(httpx.Response(200, json=SAAS_11_MANUAL_CREDIT))

    with caplog.at_level("WARNING", logger=refunds.__name__):
        out = await refunds.refund_task_outcome(task, reason="task_failed")

    assert (out.outcome, out.refunded, out.needs_review) == ("needs_review", 0, 1)
    row = await _row(usage)
    assert row["refunded_at"] is None
    assert row["refund_state"] == "needs_review"
    assert row["last_refund_error"] == {
        "status_code": 200,
        "error_code": "manual_credit_needed",
    }
    assert (row["refund_returned_amount"], row["refund_manual_amount"]) == (
        "0",
        "3.125",
    )
    assert len(saas.calls) == 1  # asking again would return the same reversal
    # The attempt is still charged until a person has given the coins back.
    doc = await attempts._ledger().find_one({"_id": attempts._doc_id(user, attempt)})
    assert doc["charged"] == pytest.approx(3.125)
    line = next(r.getMessage() for r in caplog.records if "needs_review" in r.message)
    for part in (TRACE, task, usage, "3.125", "manual_credit_needed"):
        assert part in line
    # And it is never retried.
    saas.later(days=1)
    assert await refunds.refund_task(task, reason="sweep") == 0
    assert len(saas.calls) == 1


async def test_a_part_given_back_and_a_part_for_a_person_are_both_recorded(
    db: None, saas: FakeSaas
) -> None:
    body = {
        "amount": "4.5",
        "meta_data": {
            "refund_not_given_back": {
                "e1": {
                    "amount": "3.5",
                    "reason": "invoiced",
                    "manual_credit_needed": "true",
                }
            },
            "manual_credit_needed": True,
        },
    }
    task, usage = await _charged(4.5)
    saas.answer(httpx.Response(200, json=body))

    await refunds.refund_task(task, reason="task_failed")

    row = await _row(usage)
    assert row["refund_state"] == "needs_review"
    assert (row["refund_returned_amount"], row["refund_manual_amount"]) == ("1", "3.5")


async def test_the_route_answers_409_for_a_manual_credit(
    db: None, client: httpx.AsyncClient, events_key: None, saas: FakeSaas
) -> None:
    uid = await _route_charged(saas)
    saas.answer(httpx.Response(200, json=SAAS_11_MANUAL_CREDIT))

    reply = await client.post(
        f"/billing/tasks/{uid}/refund", json={"reason": "undelivered"}, headers=HEADERS
    )

    assert reply.status_code == 409
    assert reply.json()["outcome"] == "needs_review"
    assert reply.json()["refunded"] == 0


async def test_oldest_due_row_wins_across_tasks(
    db: None, saas: FakeSaas, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = refunds._ledger()

    async def pending(uid: str, task: str, overdue: timedelta) -> None:
        await ledger.insert_one({
            "_id": uid,
            "task_uid": task,
            "amount": 1,
            "refunded_at": None,
            "kept": False,
            "refund_state": "pending",
            "next_retry_at": NOW - overdue,
            "created_at": NOW - timedelta(hours=5),
        })

    await pending("a-old", "task-a", timedelta(hours=3))
    for i in range(refunds.SWEEP_MAX_ROWS):
        await pending(f"a-new-{i:03}", "task-a", timedelta(minutes=1))
    await pending("b-old", "task-b", timedelta(hours=2))
    monkeypatch.setattr(refunds, "task_status", AsyncMock(return_value="error"))

    await refunds.sweep_once(now=NOW)

    assert (await _row("a-old"))["refund_state"] == "refunded"
    assert (await _row("b-old"))["refund_state"] == "refunded"
    assert len(saas.calls) == refunds.SWEEP_MAX_ROWS
