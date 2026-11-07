"""
Step A-2 of docs/finance/PLAN_2026-10.md (ai-toolkit row).

A usage that saas does not record is never silent: every failure leaves a
structured warning and a counter, whatever the call site does afterwards.
A job whose cost cannot be recorded does not start: while debt is overdue
(saas then refuses every usage) the pre-check refuses the job.
"""

import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from ufaas import exceptions

from utils.billing import finance
from utils.billing.saas import QuotaSchema

APP_ROOT = Path(__file__).resolve().parents[2]


def _refusal(status: int, error_code: str | None = None) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://saas.example/usages")
    body = {"error_code": error_code} if error_code else {}
    response = httpx.Response(status, json=body, request=request)
    return httpx.HTTPStatusError("refused", request=request, response=response)


@contextmanager
def saas(post: AsyncMock | None = None, get: AsyncMock | None = None) -> Iterator:
    client = AsyncMock()
    client.post = post or AsyncMock()
    client.get = get or AsyncMock()
    with (
        patch("utils.billing.finance.Settings") as settings,
        patch("utils.billing.finance.get_ufaas_client") as get_client,
        patch("utils.billing.finance.asyncio.sleep", AsyncMock()),
    ):
        settings.finance_api_key = "test_key"
        get_client.return_value.__aenter__ = AsyncMock(return_value=client)
        get_client.return_value.__aexit__ = AsyncMock(return_value=False)
        yield client


def _failures(reason: str) -> float:
    return finance.METER_FAILURES.value(reason=reason)


def _meter_warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        r
        for r in caplog.records
        if getattr(r, "event", None) == "billing.meter_failed"
        and r.levelno == logging.WARNING
    ]


async def _meter() -> None:
    await finance.meter_cost(
        "user-1",
        5.0,
        meta_data={"service": "ocr", "task_uid": "task-1"},
        workspace_id="ws-1",
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("error", "reason", "status"),
    [
        (_refusal(402, "overdue_debt"), "overdue_debt", 402),
        (_refusal(402, "insufficient_credit"), "insufficient_credit", 402),
        (_refusal(402, "insufficient_enrollment"), "insufficient_enrollment", 402),
        (_refusal(409, "idempotency_key_conflict"), "http_4xx", 409),
        (_refusal(503, "usage_busy"), "http_5xx", 503),
        (httpx.ConnectError("down"), "transport", None),
    ],
)
async def test_every_meter_failure_is_counted_and_warned(
    caplog: pytest.LogCaptureFixture,
    error: Exception,
    reason: str,
    status: int | None,
) -> None:
    before = _failures(reason)
    caplog.set_level(logging.WARNING, logger=finance.__name__)

    with saas(post=AsyncMock(side_effect=error)), pytest.raises(type(error)):
        await _meter()

    # Then: one count and one structured warning, with what support needs.
    assert _failures(reason) == before + 1
    [warning] = _meter_warnings(caplog)
    assert warning.reason == reason
    assert warning.status_code == status
    assert warning.service == "ocr"
    assert warning.task_uid == "task-1"
    assert warning.user_id == "user-1"
    assert warning.workspace_id == "ws-1"
    assert warning.amount == "5.0"
    assert warning.idempotency_key == "ai-toolkit:ocr:task-1"


@pytest.mark.unit
async def test_a_retry_that_succeeds_is_not_a_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ok = httpx.Response(
        201,
        json={
            "uid": "u1",
            "tenant_id": "t1",
            "user_id": "user-1",
            "asset": "coin",
            "amount": "5",
            "consumptions": [],
        },
        request=httpx.Request("POST", "https://saas.example/usages"),
    )
    before = _failures("http_5xx")
    post = AsyncMock(side_effect=[_refusal(503, "usage_busy"), ok])

    with saas(post=post), patch("utils.billing.refunds.remember_charge", AsyncMock()):
        await _meter()

    assert _failures("http_5xx") == before
    assert _meter_warnings(caplog) == []


# Pre-check ----------------------------------------------------------------


@pytest.mark.unit
def test_overdue_snapshot_is_not_spendable() -> None:
    # Older saas reported the leftover as available while overdue.
    quota = QuotaSchema(
        asset="coin",
        quota=Decimal("10"),
        available=Decimal("10"),
        leftover=Decimal("10"),
        overdue=True,
        billing_mode="postpaid",
    )
    assert quota.spendable() == Decimal(0)


def _quota_response(**fields: object) -> httpx.Response:
    return httpx.Response(
        200,
        json={"asset": "coin", "quota": "10", "available": "10", **fields},
        request=httpx.Request("GET", "https://saas.example/enrollments/quotas"),
    )


@pytest.mark.unit
async def test_overdue_user_is_refused_before_the_job_starts() -> None:
    get = AsyncMock(return_value=_quota_response(overdue=True))
    with saas(get=get), pytest.raises(exceptions.InsufficientFundsError):
        await finance.check_quota("user-1", 1.0)


@pytest.mark.unit
async def test_precheck_passes_but_saas_refuses_the_usage(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Given: the pre-check sees enough coins (e.g. a parallel job then used
    # the credit), and saas refuses the usage once the work is done.
    get = AsyncMock(return_value=_quota_response())
    post = AsyncMock(side_effect=_refusal(402, "insufficient_credit"))
    before = _failures("insufficient_credit")

    with saas(post=post, get=get):
        assert await finance.check_quota("user-1", 5.0) == Decimal("10")
        with pytest.raises(httpx.HTTPStatusError):
            await _meter()

    # Then: the free job is visible to monitoring, not only in a debug log.
    assert _failures("insufficient_credit") == before + 1
    assert len(_meter_warnings(caplog)) == 1


# Guard --------------------------------------------------------------------


@pytest.mark.unit
def test_usages_are_only_recorded_through_meter_cost() -> None:
    """A new call site that posts usages itself would bypass the counter."""
    offenders = [
        str(path.relative_to(APP_ROOT))
        for folder in ("apps", "utils", "server")
        for path in (APP_ROOT / folder).rglob("*.py")
        if path.name != "finance.py"
        and re.search(r"""["'/]usages["'/?]""", path.read_text(encoding="utf-8"))
    ]
    assert offenders == []
