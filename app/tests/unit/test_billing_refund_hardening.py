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
    FakeSaas,
    _busy,
    _charged,
    _conflict,
    _naive,
    _row,
    clean_ledgers,
    ok,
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
    saas.answer(ok())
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
    saas.answer(ok())
    done = await client.post(url.format(uid), json=body, headers=HEADERS)
    assert done.status_code == 200 and done.json()["outcome"] == "refunded"
    assert done.json()["refunded"] == 1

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
    await seed_charge(
        task,
        5.0,
        refund_state="needs_review",
        error_code="partial",
        amounts=("3", "0", "2"),
    )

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
    assert states == ["needs_review", "needs_review", "pending"]
    mixed = next(c for c in detail["cost"]["charges"] if c["refund_error"] == "partial")
    # coins that came back / are owed / were written to an expired pack
    assert mixed["refund_amounts"] == {"returned": "3", "manual": "0", "unusable": "2"}
    plain = next(c for c in detail["cost"]["charges"] if c["refund_state"] == "pending")
    assert plain["refund_amounts"] is None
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
    saas.answer(ok())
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
    saas.answer(ok())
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
    saas.answer(ok())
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


async def test_the_route_answers_409_for_a_manual_credit(
    db: None, client: httpx.AsyncClient, events_key: None, saas: FakeSaas
) -> None:
    uid = await _route_charged(saas)
    saas.answer(ok("0", outcome="manual_credit", manual_credit_coins="3.125"))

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


# --- review round 4: the strict saas refund contract ----------------------------


def _expect(state: str, code: str | None = None, **amounts: str) -> tuple:
    return (state, code, amounts)


CONTRACT_CASES = [
    # (reply, ledger state, error code, returned, manual, unusable)
    (ok(), "refunded", None, None, None, None),
    (ok(outcome="replay", replay_of="restored"), "refunded", None, None, None, None),
    # something spendable came back AND something is owed
    (
        ok("1", outcome="partial", manual_credit_coins="3.5"),
        "needs_review",
        "partial",
        "1",
        "3.5",
        "0",
    ),
    # the mixed example: 3 spendable, 2 only on an expired pack
    (
        ok("3", outcome="partial", unusable_coins="2", usable=False),
        "needs_review",
        "partial",
        "3",
        "0",
        "2",
    ),
    # nothing came back, part is owed
    (
        ok("0", outcome="manual_credit", manual_credit_coins="4.5"),
        "needs_review",
        "manual_credit",
        "0",
        "4.5",
        "0",
    ),
    # The expired pack got the coins: nothing spendable came back.
    (
        ok("0", outcome="unusable_fallback", unusable_coins="4.5", usable=False),
        "needs_review",
        "unusable_fallback",
        "0",
        "0",
        "4.5",
    ),
    # a replay repeats the numbers and the outcome of the first success
    (
        ok("1", outcome="replay", replay_of="partial", manual_credit_coins="3.5"),
        "needs_review",
        "partial",
        "1",
        "3.5",
        "0",
    ),
    (
        ok(
            "0",
            outcome="replay",
            replay_of="unusable_fallback",
            unusable_coins="4.5",
            usable=False,
        ),
        "needs_review",
        "unusable_fallback",
        "0",
        "0",
        "4.5",
    ),
    # "restored" with something left over is not done, whatever its label says
    (ok("1.4", manual_credit_coins="1"), "needs_review", "partial", "1.4", "1", "0"),
    (
        ok("0", unusable_coins="2.4", usable=False),
        "needs_review",
        "unusable_fallback",
        "0",
        "0",
        "2.4",
    ),
]
UNVERIFIED_CASES = [
    # old saas, and every malformed 200: never done, kept pending
    (httpx.Response(200, json={"uid": "x"}), "refund_contract_missing"),
    (httpx.Response(200, json={}), "refund_contract_missing"),
    (httpx.Response(200, json=[]), "refund_contract_missing"),
    (httpx.Response(200, json=["restored"]), "refund_contract_missing"),
    (httpx.Response(200, text="OK"), "refund_contract_missing"),
    (httpx.Response(204), "refund_contract_missing"),
    (httpx.Response(200, json={"meta_data": None}), "refund_contract_missing"),
    (
        httpx.Response(200, json={"manual_credit_needed": "true"}),
        "refund_contract_missing",
    ),
    (ok(refund_contract=2), "refund_contract_missing"),
    (ok(refund_contract="1"), "refund_contract_missing"),
    (ok(outcome="something_new"), "refund_response_invalid"),
    # the three parts must add up to the refund amount
    (ok("2.4", amount="9"), "refund_response_invalid"),
    (ok("2.4", amount=None), "refund_response_invalid"),
    (
        ok("1", outcome="partial", manual_credit_coins="3.5", amount="5"),
        "refund_response_invalid",
    ),
    # the parts must not exceed the refund amount (a "restored" answer with extra)
    (ok("4.5", manual_credit_coins="1", amount="4.5"), "refund_response_invalid"),
    # usable is true exactly when unusable_coins is 0
    (ok("2", unusable_coins="0.4", usable=True), "refund_response_invalid"),
    (ok("2.4", usable=False), "refund_response_invalid"),
    (ok(unusable_coins=None), "refund_response_invalid"),
    (ok(unusable_coins="-1"), "refund_response_invalid"),
    # a replay must say what it repeats
    (ok(outcome="replay"), "refund_response_invalid"),
    (ok(outcome="replay", replay_of="replay"), "refund_response_invalid"),
    (ok(outcome="replay", replay_of="weird"), "refund_response_invalid"),
    # a reversal saved before the contract: every new field is present but null
    (
        httpx.Response(
            200,
            json={
                "uid": "x",
                "refund_contract": None,
                "returned_coins": None,
                "manual_credit_coins": None,
                "usable": None,
                "outcome": None,
                "replay_of": None,
            },
        ),
        "refund_contract_missing",
    ),
    (ok(outcome=None), "refund_response_invalid"),
    (ok(usable="yes"), "refund_response_invalid"),
    (ok(returned_coins="lots"), "refund_response_invalid"),
    (ok(returned_coins="-1"), "refund_response_invalid"),
    (ok(manual_credit_coins=None), "refund_response_invalid"),
]


@pytest.mark.parametrize(
    ("reply", "state", "code", "returned", "manual", "unusable"), CONTRACT_CASES
)
async def test_only_a_restored_usable_answer_is_a_refund(
    db: None, saas: FakeSaas, reply, state, code, returned, manual, unusable
) -> None:
    task, usage = await _charged()
    saas.answer(reply)

    await refunds.refund_task(task, reason="task_failed")

    row = await _row(usage)
    assert row["refund_state"] == state
    assert (row["refunded_at"] is not None) == (state == "refunded")
    if code:
        assert row["last_refund_error"] == {"status_code": 200, "error_code": code}
        assert (
            row["refund_returned_amount"],
            row["refund_manual_amount"],
            row["refund_unusable_amount"],
        ) == (returned, manual, unusable)
    assert len(saas.calls) == 1  # asking again would return the same answer


@pytest.mark.parametrize(("reply", "code"), UNVERIFIED_CASES)
async def test_an_old_or_malformed_answer_never_completes_a_refund(
    db: None, saas: FakeSaas, caplog: pytest.LogCaptureFixture, reply, code
) -> None:
    task, usage = await _charged()
    saas.answer(reply)

    with caplog.at_level("WARNING", logger=refunds.__name__):
        assert await refunds.refund_task(task, reason="task_failed") == 0

    row = await _row(usage)
    assert row["refunded_at"] is None
    assert row["refund_state"] == "pending"
    assert row["last_refund_error"] == {
        "status_code": reply.status_code,
        "error_code": code,
    }
    assert row["next_retry_at"] > _naive(NOW)  # the normal backoff
    assert len(saas.calls) == 1 and saas.pauses == []
    if code == "refund_contract_missing":
        assert "deploy saas first" in caplog.text


async def test_the_route_does_not_say_refunded_for_an_old_saas(
    db: None, client: httpx.AsyncClient, events_key: None, saas: FakeSaas
) -> None:
    uid = await _route_charged(saas)
    saas.answer(httpx.Response(200, json={"uid": "x"}))
    reply = await client.post(
        f"/billing/tasks/{uid}/refund", json={"reason": "undelivered"}, headers=HEADERS
    )
    assert reply.status_code == 503
    assert reply.json()["outcome"] == "pending"


async def test_the_route_tells_how_much_came_back_when_part_needs_a_person(
    db: None, client: httpx.AsyncClient, events_key: None, saas: FakeSaas
) -> None:
    uid = await _route_charged(saas)
    saas.answer(ok("1", outcome="partial", manual_credit_coins="3.5"))
    reply = await client.post(
        f"/billing/tasks/{uid}/refund", json={"reason": "undelivered"}, headers=HEADERS
    )
    assert reply.status_code == 409
    body = reply.json()
    assert body["outcome"] == "needs_review"
    assert (body["returned_amount"], body["manual_amount"]) == ("1", "3.5")
    assert body["unusable_amount"] == "0"


async def test_the_route_tells_about_coins_written_to_an_expired_pack(
    db: None, client: httpx.AsyncClient, events_key: None, saas: FakeSaas
) -> None:
    uid = await _route_charged(saas)
    saas.answer(ok("3", outcome="partial", unusable_coins="2", usable=False))
    reply = await client.post(
        f"/billing/tasks/{uid}/refund", json={"reason": "undelivered"}, headers=HEADERS
    )
    body = reply.json()
    assert reply.status_code == 409 and body["outcome"] == "needs_review"
    assert (
        body["returned_amount"],
        body["manual_amount"],
        body["unusable_amount"],
    ) == (
        "3",
        "0",
        "2",
    )


async def test_unusable_coins_never_lower_the_attempt(db: None, saas: FakeSaas) -> None:
    task, _usage, user, attempt = await _attempt_charge(saas, amount=5.0)
    saas.answer(ok("3", outcome="partial", unusable_coins="2", usable=False))

    await refunds.refund_task(task, reason="task_failed")

    doc = await attempts._ledger().find_one({"_id": attempts._doc_id(user, attempt)})
    assert doc["charged"] == pytest.approx(2.0)  # only the 3 spendable coins left it


# --- review round 4: attempt accounting follows what really came back -----------


def _charged_of(doc: dict) -> float:
    return doc["charged"]


async def _attempt_doc(user: str, attempt: str) -> dict:
    return await attempts._ledger().find_one({"_id": attempts._doc_id(user, attempt)})


async def test_a_partial_refund_lowers_the_attempt_by_what_came_back_only(
    db: None, saas: FakeSaas
) -> None:
    task, usage, user, attempt = await _attempt_charge(saas, amount=4.5)
    saas.answer(ok("1", outcome="partial", manual_credit_coins="3.5"))

    await refunds.refund_task(task, reason="task_failed")

    doc = await _attempt_doc(user, attempt)
    assert doc["charged"] == pytest.approx(3.5)
    assert doc["parts"][0]["charged"] == pytest.approx(3.5)
    assert (await _row(usage))["refund_state"] == "needs_review"


async def test_the_partial_accounting_is_idempotent(db: None, saas: FakeSaas) -> None:
    _task, usage, user, attempt = await _attempt_charge(saas, amount=4.5)
    row = await _row(usage)

    for _ in range(3):  # a replay of the same answer must not lower it again
        assert await attempts.partly_refunded(row, "1")

    doc = await _attempt_doc(user, attempt)
    assert doc["charged"] == pytest.approx(3.5)
    assert doc["version"] == 1


async def test_a_failed_partial_accounting_write_keeps_the_row_pending_then_repairs(
    db: None, saas: FakeSaas, monkeypatch: pytest.MonkeyPatch
) -> None:
    task, usage, user, attempt = await _attempt_charge(saas, amount=4.5)
    saas.answer(ok("1", outcome="partial", manual_credit_coins="3.5"))
    real = attempts.partly_refunded
    monkeypatch.setattr(attempts, "partly_refunded", AsyncMock(return_value=False))

    await refunds.refund_task(task, reason="task_failed")
    assert (await _row(usage))["refund_state"] == "pending"
    assert (await _attempt_doc(user, attempt))["charged"] == pytest.approx(4.5)

    monkeypatch.setattr(attempts, "partly_refunded", real)
    saas.later(hours=1)
    await refunds.refund_task(task, reason="sweep")
    assert (await _row(usage))["refund_state"] == "needs_review"
    assert (await _attempt_doc(user, attempt))["charged"] == pytest.approx(3.5)


async def test_a_manual_completion_releases_the_rest_of_the_attempt_once(
    db: None, saas: FakeSaas
) -> None:
    task, usage, user, attempt = await _attempt_charge(saas, amount=4.5)
    saas.answer(ok("1", outcome="partial", manual_credit_coins="3.5"))
    await refunds.refund_task(task, reason="task_failed")

    assert await refunds.complete_manual_credit(usage, note="credited by hand")
    assert await refunds.complete_manual_credit(usage, note="again") is False

    row = await _row(usage)
    assert row["refund_state"] == "refunded" and row["refunded_at"] is not None
    assert row["refund_reason"] == "manual_credit"
    doc = await _attempt_doc(user, attempt)
    assert doc["charged"] == pytest.approx(0)
    assert doc["version"] == 2  # partial, then the rest: each exactly once


async def test_a_full_refund_still_releases_the_whole_part(
    db: None, saas: FakeSaas
) -> None:
    task, _usage, user, attempt = await _attempt_charge(saas, amount=4.5)
    saas.answer(ok("4.5"))
    await refunds.refund_task(task, reason="task_failed")
    await refunds.refund_task(task, reason="again")
    doc = await _attempt_doc(user, attempt)
    assert doc["charged"] == pytest.approx(0) and doc["version"] == 1


# --- review round 4: the sweep has one fair order -------------------------------


async def test_an_old_kept_refund_is_not_starved_by_newer_failed_rows(
    db: None, saas: FakeSaas, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = refunds._ledger()
    await ledger.insert_one({
        "_id": "old",
        "task_uid": "old-task",
        "amount": 1,
        "refunded_at": None,
        "kept": True,
        "refund_state": "pending",
        "next_retry_at": NOW - timedelta(hours=6),
        "created_at": NOW - timedelta(days=5),
    })
    monkeypatch.setattr(refunds, "task_status", AsyncMock(return_value="error"))
    for sweep in range(3):
        for i in range(refunds.SWEEP_MAX_ROWS):
            await ledger.insert_one({
                "_id": f"new-{sweep}-{i:03}",
                "task_uid": f"new-{sweep}-{i:03}",
                "amount": 1,
                "refunded_at": None,
                "kept": False,
                "created_at": NOW - timedelta(hours=1),
            })
        await refunds.sweep_once(now=NOW)
        if sweep == 0:  # the very first sweep already reaches the old row
            assert (await _row("old"))["refund_state"] == "refunded"

    assert len(saas.calls) == 3 * refunds.SWEEP_MAX_ROWS


async def test_the_new_rows_keep_most_of_the_budget_when_many_old_rows_wait(
    db: None, saas: FakeSaas, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = refunds._ledger()
    for i in range(refunds.SWEEP_MAX_ROWS * 2):
        await ledger.insert_one({
            "_id": f"old-{i:03}",
            "task_uid": f"old-{i:03}",
            "amount": 1,
            "refunded_at": None,
            "kept": True,
            "refund_state": "pending",
            "next_retry_at": NOW - timedelta(hours=6, minutes=i),
            "created_at": NOW - timedelta(days=5),
        })
    for i in range(refunds.SWEEP_MAX_ROWS):
        await ledger.insert_one({
            "_id": f"new-{i:03}",
            "task_uid": f"new-{i:03}",
            "amount": 1,
            "refunded_at": None,
            "kept": False,
            "created_at": NOW - timedelta(hours=1),
        })
    monkeypatch.setattr(refunds, "task_status", AsyncMock(return_value="error"))

    await refunds.sweep_once(now=NOW)

    new_done = await ledger.count_documents({
        "_id": {"$regex": "^new-"},
        "refund_state": "refunded",
    })
    old_done = await ledger.count_documents({
        "_id": {"$regex": "^old-"},
        "refund_state": "refunded",
    })
    assert new_done + old_done == refunds.SWEEP_MAX_ROWS
    assert old_done >= refunds.SWEEP_MAX_ROWS // 5  # a reserved share
    assert new_done >= refunds.SWEEP_MAX_ROWS // 5


# --- review round 5: the real shapes of the fallback cases ----------------------


async def test_a_pure_fallback_records_the_owed_coins_nowhere_else(
    db: None, client: httpx.AsyncClient, events_key: None, saas: FakeSaas
) -> None:
    # 4.5 coins written only to an expired pack: saas sends returned 0, manual 0,
    # unusable 4.5. All 4.5 are still owed to the user.
    uid = await _route_charged(saas)
    saas.answer(
        ok("0", outcome="unusable_fallback", unusable_coins="4.5", usable=False)
    )
    reply = await client.post(
        f"/billing/tasks/{uid}/refund", json={"reason": "undelivered"}, headers=HEADERS
    )
    body = reply.json()
    assert reply.status_code == 409
    assert (
        body["returned_amount"],
        body["manual_amount"],
        body["unusable_amount"],
    ) == (
        "0",
        "0",
        "4.5",
    )
    assert body["owed_amount"] == "4.5"  # manual + unusable


async def test_the_mixed_case_says_3_5_came_back_and_1_did_not(
    db: None, saas: FakeSaas
) -> None:
    # 1 coin drawn from a pack that then expired (no active pack) + 3.5 on credit.
    task, usage, user, attempt = await _attempt_charge(saas, amount=4.5)
    saas.answer(ok("3.5", outcome="partial", unusable_coins="1", usable=False))

    out = await refunds.refund_task_outcome(task, reason="task_failed")

    row = await _row(usage)
    assert (
        row["refund_returned_amount"],
        row["refund_manual_amount"],
        row["refund_unusable_amount"],
    ) == ("3.5", "0", "1")
    assert (out.returned_amount, out.owed_amount) == ("3.5", "1")
    doc = await _attempt_doc(user, attempt)
    assert doc["charged"] == pytest.approx(1.0)  # only the 3.5 left the attempt


# A reversal saved by an old saas: after the upgrade saas replays it with the
# contract fields present but null, for ever.
NULL_CONTRACT_REPLAY = {
    "uid": "old-reversal",
    "amount": "4.5",
    "refund_contract": None,
    "outcome": None,
    "usable": None,
    "returned_coins": None,
    "manual_credit_coins": None,
    "unusable_coins": None,
    "replay_of": None,
}


async def test_a_reversal_from_before_the_contract_is_escalated_once_saas_is_new(
    db: None, saas: FakeSaas, caplog: pytest.LogCaptureFixture
) -> None:
    old_task, old = await _charged()
    new_task, _new = await _charged()

    # saas is new: another refund gets a contract answer.
    saas.answer(ok())
    assert await refunds.refund_task(new_task, reason="task_failed") == 1

    saas.answer(httpx.Response(200, json=NULL_CONTRACT_REPLAY))
    states = []
    with caplog.at_level("WARNING", logger=refunds.__name__):
        for _ in range(refunds.CONTRACT_MISSING_TRIES + 1):
            await refunds.refund_task(old_task, reason="sweep")
            states.append((await _row(old))["refund_state"])
            saas.later(hours=1)

    assert states[: refunds.CONTRACT_MISSING_TRIES - 1] == ["pending"] * (
        refunds.CONTRACT_MISSING_TRIES - 1
    )
    row = await _row(old)
    assert row["refund_state"] == "needs_review"
    assert row["last_refund_error"]["error_code"] == "reversal_predates_contract"
    assert row["refunded_at"] is None
    assert "reversal predates the contract: reconcile manually" in caplog.text
    # And "deploy saas first" is no longer said once saas is clearly new.
    assert "deploy saas first" not in caplog.text
    calls = len(saas.calls)
    saas.later(days=2)
    await refunds.refund_task(old_task, reason="sweep")
    assert len(saas.calls) == calls  # never asked again


async def test_a_row_stays_pending_for_ever_while_saas_is_still_old(
    db: None, saas: FakeSaas
) -> None:
    task, usage = await _charged()
    saas.answer(httpx.Response(200, json={"uid": "x"}))  # no contract at all

    for _ in range(refunds.CONTRACT_MISSING_TRIES * 3):
        await refunds.refund_task(task, reason="sweep")
        saas.later(hours=2)

    assert (await _row(usage))["refund_state"] == "pending"  # saas is not new


async def test_a_row_is_escalated_after_a_day_even_with_few_tries(
    db: None, saas: FakeSaas
) -> None:
    old_task, old = await _charged()
    new_task, _new = await _charged()
    saas.answer(ok())
    await refunds.refund_task(new_task, reason="task_failed")
    saas.answer(httpx.Response(200, json=NULL_CONTRACT_REPLAY))

    await refunds.refund_task(old_task, reason="sweep")  # first sight
    assert (await _row(old))["refund_state"] == "pending"
    saas.later(hours=25)
    await refunds.refund_task(old_task, reason="sweep")  # a day later

    assert (await _row(old))["refund_state"] == "needs_review"


# --- review round 5: small budgets, open rows, route totals ---------------------


@pytest.mark.parametrize(
    ("budget", "reserve"), [(1, 0), (4, 0), (5, 1), (10, 2), (100, 20)]
)
def test_the_reserved_share_never_swallows_a_small_budget(
    budget: int, reserve: int
) -> None:
    assert refunds.reserved_rows(budget) == reserve


async def test_with_a_budget_of_one_new_failed_rows_are_not_starved(
    db: None, saas: FakeSaas, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(refunds, "SWEEP_MAX_ROWS", 1)
    ledger = refunds._ledger()
    await ledger.insert_one({
        "_id": "old",
        "task_uid": "old-task",
        "amount": 1,
        "refunded_at": None,
        "kept": True,
        "refund_state": "pending",
        "next_retry_at": NOW - timedelta(hours=6),
        "created_at": NOW - timedelta(days=5),
    })
    await ledger.insert_one({
        "_id": "new",
        "task_uid": "new-task",
        "amount": 1,
        "refunded_at": None,
        "kept": False,
        "created_at": NOW - timedelta(hours=1),
    })
    monkeypatch.setattr(
        refunds,
        "task_status",
        AsyncMock(side_effect=lambda uid: "error" if uid == "new-task" else "running"),
    )

    await refunds.sweep_once(now=NOW)

    # The whole (tiny) budget goes to the normal order: the new failed row first.
    assert (await _row("new"))["refund_state"] == "refunded"
    assert (await _row("old"))["refund_state"] == "pending"


async def test_open_rows_of_running_tasks_cannot_hide_a_failed_row(
    db: None, saas: FakeSaas, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = refunds._ledger()
    for i in range(refunds.BATCH_LIMIT + 5):
        await ledger.insert_one({
            "_id": f"run-{i:03}",
            "task_uid": f"running-{i:03}",
            "amount": 1,
            "refunded_at": None,
            "kept": False,
            "created_at": NOW - timedelta(hours=2, minutes=i),
        })
    # The failed row is the NEWEST: behind every running one in age order.
    await ledger.insert_one({
        "_id": "failed",
        "task_uid": "failed-task",
        "amount": 1,
        "refunded_at": None,
        "kept": False,
        "created_at": NOW - timedelta(minutes=30),
    })
    monkeypatch.setattr(
        refunds,
        "task_status",
        AsyncMock(
            side_effect=lambda uid: "error" if uid == "failed-task" else "running"
        ),
    )

    for _ in range(3):
        await refunds.sweep_once(now=NOW)
        if (await _row("failed")).get("refund_state") == "refunded":
            break

    assert (await _row("failed"))["refund_state"] == "refunded"


async def test_the_route_total_counts_every_row_of_the_task(
    db: None, client: httpx.AsyncClient, events_key: None, saas: FakeSaas
) -> None:
    uid = await _route_charged(saas)  # one charge of 2.0
    second = SimpleNamespace(uid=str(uuid4()), amount=4.5)
    await refunds.remember_charge(second, {"service": "ocr", "task_uid": uid})
    saas.answer(
        ok("2.0"),
        ok("1", outcome="partial", manual_credit_coins="3.5"),
    )

    reply = await client.post(
        f"/billing/tasks/{uid}/refund", json={"reason": "undelivered"}, headers=HEADERS
    )

    body = reply.json()
    assert reply.status_code == 409
    # 2.0 from the fully refunded row + 1 from the partial one
    assert (body["returned_amount"], body["manual_amount"]) == ("3", "3.5")
