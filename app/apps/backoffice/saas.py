"""
saas figures for the back-office (read-only): coins, purchases, balance.

Every read passes through ``_owned``. saas merges list filters with the
caller's own scope (``kwargs | filters``), so a finance key without an
unfiltered read scope could return another user's rows: such rows make the
figure an error, never a number.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any

import httpx

from utils.billing import finance
from utils.billing.saas import QuotaSchema


class ScopeMismatchError(RuntimeError):
    """saas returned a row of another user than the one asked for."""


def _owned(rows: list[dict[str, Any]], user_id: str) -> list[dict[str, Any]]:
    if any(row.get("user_id") != user_id for row in rows):
        raise ScopeMismatchError
    return rows


async def coins_used(
    user_id: str,
    *,
    since: datetime,
    until: datetime,
    client: httpx.AsyncClient | None = None,
) -> Decimal:
    """
    Net coins a user spent in the window, from saas usages (GET /usages).

    Each usage holds consumptions per enrollment. A cancellation is a usage
    with negative consumptions, so summing consumptions nets reversals out:
    a reversed charge counts zero.
    """
    usages = _owned(
        await finance.list_all_rows(
            "/usages",
            {
                "user_id": user_id,
                "asset": "coin",
                "created_at_from": since.isoformat(),
                "created_at_to": until.isoformat(),
            },
            client=client,
        ),
        user_id,
    )
    return sum(
        (
            Decimal(str(consumption["amount"]))
            for usage in usages
            for consumption in usage.get("consumptions") or []
        ),
        Decimal(0),
    )


async def purchases(
    user_id: str, *, client: httpx.AsyncClient | None = None
) -> dict[str, Any]:
    """
    Enrollments bought by a user (acquisition_type == purchased).

    Every non-deleted enrollment is listed (is_valid=false), so expired ones
    count too. The list endpoint cannot filter by acquisition type, so the
    filter is applied here.
    """
    enrollments = _owned(
        await finance.list_all_rows(
            "/enrollments",
            {"user_id": user_id, "is_valid": "false"},
            client=client,
        ),
        user_id,
    )
    bought = [e for e in enrollments if e.get("acquisition_type") == "purchased"]
    total = sum((Decimal(str(e.get("price") or 0)) for e in bought), Decimal(0))
    return {"count": len(bought), "total_price": float(total)}


async def balance(
    user_id: str,
    *,
    workspace_id: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> QuotaSchema:
    """
    Return the balance snapshot (GET /enrollments/quotas), as production reads it.

    Production sends the task's workspace_id (apps/*/services.py). saas maps a
    workspace equal to the requested user id to that user's personal scope, so
    a user without a known workspace is asked with workspace_id = user_id.

    The response's ``user_id`` is not checked: saas always overwrites it with
    the caller's own uid (apps/enrollment/routes.py quotas), so it says nothing
    about whose balance this is.
    """
    return await finance.get_quota_snapshot(
        user_id, workspace_id=workspace_id or user_id, client=client
    )
