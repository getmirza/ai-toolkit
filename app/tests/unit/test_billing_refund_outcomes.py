"""
A refund that saas did not accept is never recorded as done (card 66).

saas PR #11 makes a cancel answer 409 ``refund_conflict`` or 503
``usage_busy`` / ``cache_unavailable`` (with ``Retry-After``). Before this
change ``cancel_usage`` ignored the status, logged "ok", and the ledger row was
marked refunded, so the refund was lost for good.
"""

from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest

from utils import tracing
from utils.billing import finance, refunds

pytestmark = pytest.mark.unit

NOW = datetime(2026, 11, 13, 12, 0, tzinfo=UTC)
TRACE = "0198f7a2-5b1c-7d3e-8a4f-0123456789ab"
Reply = httpx.Response | Exception


def _coins(value: object) -> Decimal:
    try:
        return Decimal(str(value))
    except ArithmeticError:
        return Decimal(0)


def ok(coins: str = "2.4", **over: object) -> httpx.Response:
    """
    Return saas's cancel answer (contract 1); by default all coins are back.

    ``amount`` (the refund amount) defaults to the sum of the three parts,
    which is the contract's invariant; override it to break the invariant.
    """
    body: dict[str, object] = {
        "refund_contract": 1,
        "outcome": "restored",
        "usable": True,
        "returned_coins": coins,
        "manual_credit_coins": "0",
        "unusable_coins": "0",
        "replay_of": None,
        "uid": "reversal-1",
    }
    body.update(over)
    if "amount" not in over:
        parts = (
            body["returned_coins"],
            body["manual_credit_coins"],
            body["unusable_coins"],
        )
        body["amount"] = str(sum((_coins(part) for part in parts), Decimal(0)))
    return httpx.Response(200, json=body)


class FakeSaas:
    """Scripted answers of ``POST /usages/{id}/cancel``; the last one repeats."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.replies: list[Reply] = [ok()]
        self.calls: list[str] = []
        self.pauses: list[float] = []
        self.clock = [NOW]
        self.mono = [1000.0]
        monkeypatch.setattr(finance.Settings, "finance_api_key", "test-key")
        monkeypatch.setattr(refunds.Settings, "refund_failed_tasks_enabled", True)
        monkeypatch.setattr(finance, "get_ufaas_client", self._client)
        monkeypatch.setattr(finance, "_pause", self._pause)
        monkeypatch.setattr(finance, "jitter", lambda seconds: seconds)
        monkeypatch.setattr(finance, "_clock", lambda: self.mono[0])
        finance.reset_cancel_breaker()
        monkeypatch.setattr(refunds, "_now", lambda: self.clock[0])

    def answer(self, *replies: Reply) -> None:
        self.replies = list(replies)

    @asynccontextmanager
    async def _client(self):
        async def handler(request: httpx.Request) -> httpx.Response:
            self.calls.append(request.url.path)
            reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
            if isinstance(reply, Exception):
                raise reply
            return reply

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://saas.test/"
        ) as client:
            yield client

    async def _pause(self, seconds: float) -> None:
        self.pauses.append(seconds)

    def later(self, **delta: float) -> None:
        step = timedelta(**delta)
        self.clock[0] += step
        self.mono[0] += step.total_seconds()


@pytest.fixture(autouse=True)
async def clean_ledgers(db: None):
    """Empty the shared ledgers before and after each test."""
    from utils.billing import attempts

    for ledger in (refunds._ledger(), attempts._ledger()):
        await ledger.delete_many({})
    yield
    for ledger in (refunds._ledger(), attempts._ledger()):
        await ledger.delete_many({})


@pytest.fixture
def saas(monkeypatch: pytest.MonkeyPatch) -> FakeSaas:
    token = tracing._current.set(TRACE)
    yield FakeSaas(monkeypatch)
    tracing._current.reset(token)


async def _charged(amount: float = 2.4, **extra: object) -> tuple[str, str]:
    task_uid, usage_uid = str(uuid4()), str(uuid4())
    usage = SimpleNamespace(uid=usage_uid, amount=amount)
    await refunds.remember_charge(
        usage, {"service": "ocr", "task_uid": task_uid, **extra}
    )
    return task_uid, usage_uid


def _naive(moment: datetime) -> datetime:
    """Mongomock hands datetimes back without their time zone."""
    return moment.replace(tzinfo=None)


async def _row(usage_uid: str) -> dict:
    row = await refunds._ledger().find_one({"_id": usage_uid})
    assert row is not None
    return row


def _busy(retry_after: str | None = None, code: str = "usage_busy") -> httpx.Response:
    headers = {"Retry-After": retry_after} if retry_after else {}
    return httpx.Response(503, json={"error_code": code}, headers=headers)


def _conflict() -> httpx.Response:
    return httpx.Response(409, json={"error_code": "refund_conflict"})


# --- success --------------------------------------------------------------


async def test_a_cancel_that_saas_accepts_marks_the_row_refunded(
    db: None, saas: FakeSaas
) -> None:
    task, usage = await _charged()
    saas.answer(ok())

    assert await refunds.refund_task(task, reason="task_failed") == 1

    row = await _row(usage)
    assert row["refunded_at"] == _naive(NOW)
    assert row["refund_state"] == "refunded"
    assert saas.calls == [f"/usages/{usage}/cancel"]


async def test_a_repeated_cancel_returns_the_first_reversal_and_counts_once(
    db: None, saas: FakeSaas
) -> None:
    # saas answers a second cancel of the same usage with the existing reversal.
    task, usage = await _charged()
    saas.answer(ok(outcome="replay", replay_of="restored"))

    assert await refunds.refund_task(task, reason="task_failed") == 1
    assert await refunds.refund_task(task, reason="task_failed") == 0

    assert saas.calls == [f"/usages/{usage}/cancel"]  # no second call at all


async def test_an_old_saas_without_the_refund_contract_stays_pending(
    db: None, saas: FakeSaas, caplog: pytest.LogCaptureFixture
) -> None:
    # saas 0.1.19 answers 200 even when the debt did not change, so a 200 alone
    # proves nothing: without "refund_contract" the row waits (never done).
    for reply in (httpx.Response(200, json={"uid": "x"}), httpx.Response(204)):
        task, usage = await _charged()
        saas.answer(reply)
        with caplog.at_level("WARNING", logger=refunds.__name__):
            assert await refunds.refund_task(task, reason="task_failed") == 0
        row = await _row(usage)
        assert row["refunded_at"] is None
        assert row["refund_state"] == "pending"
        assert row["last_refund_error"]["error_code"] == "refund_contract_missing"
    assert "deploy saas first" in caplog.text
    assert saas.pauses == []  # the same answer again would change nothing


# --- retryable: 503, 5xx, timeout, lost connection ------------------------


async def test_503_with_retry_after_waits_that_long_then_stays_pending(
    db: None, saas: FakeSaas
) -> None:
    task, usage = await _charged()
    saas.answer(_busy("5", "cache_unavailable"))

    assert await refunds.refund_task(task, reason="task_failed") == 0

    row = await _row(usage)
    assert row["refunded_at"] is None
    assert row["refund_state"] == "pending"
    assert row["refund_attempts"] == 1
    assert row["next_retry_at"] > _naive(NOW)
    assert row["last_refund_error"] == {
        "status_code": 503,
        "error_code": "cache_unavailable",
    }
    assert len(saas.calls) == finance.CANCEL_ATTEMPTS
    assert saas.pauses == [5.0] * (finance.CANCEL_ATTEMPTS - 1)  # Retry-After


async def test_503_without_retry_after_backs_off(db: None, saas: FakeSaas) -> None:
    task, usage = await _charged()
    saas.answer(_busy())

    assert await refunds.refund_task(task, reason="task_failed") == 0

    assert saas.pauses == [0.5, 1.0]
    assert (await _row(usage))["refund_state"] == "pending"


async def test_a_huge_retry_after_is_capped(db: None, saas: FakeSaas) -> None:
    task, usage = await _charged()
    saas.answer(_busy("86400"))

    await refunds.refund_task(task, reason="task_failed")

    assert max(saas.pauses) == finance.CANCEL_MAX_PAUSE
    wait = (await _row(usage))["next_retry_at"] - _naive(NOW)
    assert wait <= refunds.RETRY_MAX_DELAY


async def test_503_that_clears_on_the_second_try_is_refunded_without_pending(
    db: None, saas: FakeSaas
) -> None:
    task, usage = await _charged()
    saas.answer(_busy("1"), ok())

    assert await refunds.refund_task(task, reason="task_failed") == 1

    row = await _row(usage)
    assert row["refund_state"] == "refunded"
    assert len(saas.calls) == 2


@pytest.mark.parametrize(
    "reply",
    [
        httpx.ReadTimeout("slow"),
        httpx.ConnectError("down"),
        httpx.Response(500, text="boom"),
        httpx.Response(502),
    ],
)
async def test_timeouts_lost_connections_and_5xx_stay_pending(
    db: None, saas: FakeSaas, reply: Reply
) -> None:
    task, usage = await _charged()
    saas.answer(reply)

    assert await refunds.refund_task(task, reason="task_failed") == 0

    row = await _row(usage)
    assert row["refunded_at"] is None
    assert row["refund_state"] == "pending"
    assert len(saas.calls) == finance.CANCEL_ATTEMPTS


async def test_a_pending_row_waits_for_its_time_then_refunds_exactly_once(
    db: None, saas: FakeSaas
) -> None:
    task, usage = await _charged()
    saas.answer(_busy("5"))
    await refunds.refund_task(task, reason="task_failed")
    failed_calls = len(saas.calls)

    # Not yet due: the second call (e.g. a repeated final webhook) does nothing.
    assert await refunds.refund_task(task, reason="task_failed") == 0
    assert len(saas.calls) == failed_calls

    # Due, and saas is healthy again: refunded, and counted once.
    saas.later(hours=1)
    saas.answer(ok())
    assert await refunds.refund_task(task, reason="sweep") == 1
    assert await refunds.refund_task(task, reason="sweep") == 0

    row = await _row(usage)
    assert row["refund_state"] == "refunded"
    assert row["refund_reason"] == "sweep"
    assert row["refunded_at"] == _naive(NOW + timedelta(hours=1))
    assert len(saas.calls) == failed_calls + 1


async def test_the_sweep_retries_a_pending_row_even_when_it_was_kept(
    db: None, saas: FakeSaas
) -> None:
    # The bot's "undelivered" refund works on kept rows, which the sweep skips.
    task, usage = await _charged()
    await refunds._ledger().update_one({"_id": usage}, {"$set": {"kept": True}})
    saas.answer(_busy())
    assert await refunds.refund_task(task, reason="undelivered", include_kept=True) == 0

    saas.later(hours=1)
    saas.answer(ok())
    counts = await refunds.sweep_once(now=saas.clock[0])

    assert counts["retried"] == 1
    assert (await _row(usage))["refund_state"] == "refunded"


async def test_the_backoff_grows_with_each_failed_round(
    db: None, saas: FakeSaas
) -> None:
    task, usage = await _charged()
    saas.answer(_busy())
    waits = []
    for _ in range(3):
        await refunds.refund_task(task, reason="task_failed")
        waits.append((await _row(usage))["next_retry_at"] - _naive(saas.clock[0]))
        saas.later(days=1)

    assert waits[0] < waits[1] < waits[2] <= refunds.RETRY_MAX_DELAY
    assert (await _row(usage))["refund_attempts"] == 3


# --- not retryable: 409 and other 4xx -------------------------------------


async def test_409_needs_review_and_is_never_retried(
    db: None, saas: FakeSaas, caplog: pytest.LogCaptureFixture
) -> None:
    task, usage = await _charged()
    saas.answer(_conflict())

    with caplog.at_level("WARNING", logger=refunds.__name__):
        assert await refunds.refund_task(task, reason="task_failed") == 0

    row = await _row(usage)
    assert row["refunded_at"] is None
    assert row["refund_state"] == "needs_review"
    assert row["last_refund_error"] == {
        "status_code": 409,
        "error_code": "refund_conflict",
    }
    assert len(saas.calls) == 1 and saas.pauses == []

    line = next(r.getMessage() for r in caplog.records if "needs_review" in r.message)
    for part in (TRACE, task, usage, "409", "refund_conflict"):
        assert part in line

    # Neither the next final webhook nor the sweep touches it again.
    saas.later(days=1)
    assert await refunds.refund_task(task, reason="task_failed") == 0
    counts = await refunds.sweep_once(now=saas.clock[0])
    assert counts["refunded"] == 0 and counts["retried"] == 0
    assert len(saas.calls) == 1


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
async def test_other_4xx_need_review_and_are_not_retried(
    db: None, saas: FakeSaas, status: int
) -> None:
    task, usage = await _charged()
    saas.answer(httpx.Response(status, text="no"))

    assert await refunds.refund_task(task, reason="task_failed") == 0

    row = await _row(usage)
    assert row["refund_state"] == "needs_review"
    assert row["last_refund_error"] == {"status_code": status, "error_code": None}
    assert len(saas.calls) == 1


async def test_a_failed_refund_does_not_stop_the_other_charges_of_the_task(
    db: None, saas: FakeSaas
) -> None:
    task, _first = await _charged()
    usage = SimpleNamespace(uid=str(uuid4()), amount=1.0)
    await refunds.remember_charge(usage, {"service": "ocr", "task_uid": task})
    saas.answer(_conflict(), ok())

    assert await refunds.refund_task(task, reason="task_failed") == 1

    states = {
        r["_id"]: r.get("refund_state")
        for r in await refunds._ledger().find({"task_uid": task}).to_list(None)
    }
    assert sorted(states.values()) == ["needs_review", "refunded"]


async def test_the_attempt_part_is_given_back_only_after_saas_accepts(
    db: None, saas: FakeSaas, monkeypatch: pytest.MonkeyPatch
) -> None:
    given_back = AsyncMock()
    monkeypatch.setattr("utils.billing.attempts.refunded", given_back)
    task, _usage = await _charged(attempt_id="a" * 32)
    saas.answer(_busy())
    await refunds.refund_task(task, reason="task_failed")
    given_back.assert_not_awaited()

    saas.later(hours=1)
    saas.answer(ok())
    await refunds.refund_task(task, reason="task_failed")
    given_back.assert_awaited_once()


# --- cancel_usage itself --------------------------------------------------


async def test_cancel_usage_reports_why_it_failed(db: None, saas: FakeSaas) -> None:
    saas.answer(_busy("3", "cache_unavailable"))
    with pytest.raises(finance.RefundNotDoneError) as info:
        await finance.cancel_usage("u-1")
    err = info.value
    assert (err.retryable, err.status_code, err.error_code, err.retry_after) == (
        True,
        503,
        "cache_unavailable",
        3.0,
    )

    saas.answer(_conflict())
    with pytest.raises(finance.RefundNotDoneError) as info:
        await finance.cancel_usage("u-1")
    assert (info.value.retryable, info.value.status_code) == (False, 409)

    saas.answer(httpx.ReadTimeout("slow"))
    with pytest.raises(finance.RefundNotDoneError) as info:
        await finance.cancel_usage("u-1")
    assert (info.value.retryable, info.value.status_code) == (True, None)
    assert info.value.error_code == "transport"


async def test_an_unreadable_retry_after_is_ignored(db: None, saas: FakeSaas) -> None:
    saas.answer(_busy("Wed, 21 Oct 2026 07:28:00 GMT"))
    with pytest.raises(finance.RefundNotDoneError) as info:
        await finance.cancel_usage("u-1")
    assert info.value.retry_after is None
    assert saas.pauses == [0.5, 1.0]


async def test_an_unexpected_error_is_kept_pending_not_lost(
    db: None, saas: FakeSaas, monkeypatch: pytest.MonkeyPatch
) -> None:
    task, usage = await _charged()
    monkeypatch.setattr(
        finance, "cancel_usage", AsyncMock(side_effect=RuntimeError("bug"))
    )

    assert await refunds.refund_task(task, reason="task_failed") == 0

    row = await _row(usage)
    assert row["refunded_at"] is None
    assert row["refund_state"] == "pending"
    assert row["last_refund_error"] == {
        "status_code": None,
        "error_code": "RuntimeError",
    }
