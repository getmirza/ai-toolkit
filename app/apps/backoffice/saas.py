"""saas figures for the back-office: coins used, purchases (read-only)."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any

from utils.billing import finance


async def coins_used(user_id: str, *, since: datetime, until: datetime) -> Decimal:
    """
    Net coins a user spent in the window, from saas usages (GET /usages).

    Each usage holds consumptions per enrollment. A cancellation is a usage
    with negative consumptions, so summing consumptions nets reversals out:
    a reversed charge counts zero.
    """
    usages = await finance.list_all_rows(
        "/usages",
        {
            "user_id": user_id,
            "asset": "coin",
            "created_at_from": since.isoformat(),
            "created_at_to": until.isoformat(),
        },
    )
    return sum(
        (
            Decimal(str(consumption["amount"]))
            for usage in usages
            for consumption in usage.get("consumptions") or []
        ),
        Decimal(0),
    )


async def purchases(user_id: str) -> dict[str, Any]:
    """
    Enrollments bought by a user (acquisition_type == purchased).

    Every non-deleted enrollment is listed (is_valid=false), so expired ones
    count too. The list endpoint cannot filter by acquisition type, so the
    filter is applied here.
    """
    enrollments = await finance.list_all_rows(
        "/enrollments", {"user_id": user_id, "is_valid": "false"}
    )
    bought = [e for e in enrollments if e.get("acquisition_type") == "purchased"]
    total = sum((Decimal(str(e.get("price") or 0)) for e in bought), Decimal(0))
    return {"count": len(bought), "total_price": float(total)}
