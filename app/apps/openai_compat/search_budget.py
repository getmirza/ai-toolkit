"""
Daily spend cap for chat web search, shared by all users and processes.

Owner 2026-11-22: web search may cost at most ``WEB_SEARCH_DAILY_CAP_USD``
($2 by default) per Tehran day, with an alert at 80% and at the cap.

How one search is paid, step by step:

1. ``reserve`` adds the highest possible search price to today's total, but
   only while the total stays at or under the cap. It is one atomic Mongo
   update, so many searches at once can never pass the cap together.
   No room (or no database) means no search.
2. ``settle`` swaps that reservation for the real price (0 when it failed).

The total lives in Mongo (collection ``web_search_spend``, one row per day),
so a restart or a second process does not reset it. ``refresh_gauges`` copies
today's total to the metrics page, where the alert rules read it
(``monitoring/host-alerts/rules/toolkit-web-search.yml`` in the hub).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable
from datetime import datetime
from typing import Any, cast
from zoneinfo import ZoneInfo

from pymongo import ReturnDocument
from pymongo.asynchronous.collection import AsyncCollection

from server.config import Settings
from utils.prom import REGISTRY, Gauge

logger = logging.getLogger(__name__)

COLLECTION = "web_search_spend"
# Reserved per search before it runs. Router prices seen 2026-11-22:
# Brave $0.005, Exa $0.007. A search that costs more is still counted in full.
MAX_SEARCH_COST_USD = 0.01
DB_TIMEOUT_S = 3.0
WARN_SHARE = 0.8
CAPPED = "daily_cap"  # SearchRecord.error when the cap stopped a search

TEHRAN = ZoneInfo("Asia/Tehran")
Spend = AsyncCollection[dict[str, Any]]

SPEND_USD = REGISTRY.register(
    Gauge(
        "mirza_toolkit_web_search_spend_usd",
        "Web search spend so far today (Tehran day), from the shared counter.",
        {},
    )
)
CAP_USD = REGISTRY.register(
    Gauge(
        "mirza_toolkit_web_search_cap_usd",
        "Daily web search spend cap (WEB_SEARCH_DAILY_CAP_USD).",
        {},
    )
)


def tehran_now() -> datetime:
    """Return the current time in Tehran (the budget day changes at midnight)."""
    return datetime.now(TEHRAN)


def _day() -> str:
    return tehran_now().date().isoformat()


def _cap() -> float:
    return float(Settings.web_search_daily_cap_usd)


def _collection() -> Spend:
    """Return the spend collection (same database as the task collections)."""
    from apps.transcribe.models import TranscribeTask

    return cast("Any", TranscribeTask).get_pymongo_collection().database[COLLECTION]


async def _db[T](call: Awaitable[T]) -> T:
    return await asyncio.wait_for(call, DB_TIMEOUT_S)


async def has_room() -> bool:
    """Return True when one more search fits under today's cap."""
    try:
        doc = await _db(_collection().find_one({"_id": _day()}))
    except Exception as exc:
        logger.warning("web_search_budget read failed error=%s", type(exc).__name__)
        return False
    spent = float((doc or {}).get("spent_usd") or 0.0)
    return spent + MAX_SEARCH_COST_USD <= _cap() + 1e-9


async def reserve() -> str | None:
    """
    Hold the highest search price in today's total.

    Returns the day the money was held on (pass it to ``settle``), ``None``
    when the cap is reached, and raises when the database cannot be reached.
    """
    day, cap = _day(), _cap()
    collection = _collection()
    await _db(
        collection.update_one(
            {"_id": day},
            {"$setOnInsert": {"spent_usd": 0.0, "searches": 0}},
            upsert=True,
        )
    )
    doc = await _db(
        collection.find_one_and_update(
            {"_id": day, "spent_usd": {"$lte": cap - MAX_SEARCH_COST_USD + 1e-9}},
            {"$inc": {"spent_usd": MAX_SEARCH_COST_USD, "searches": 1}},
            return_document=ReturnDocument.AFTER,
        )
    )
    if doc is not None:
        SPEND_USD.set(float(doc["spent_usd"]))
        return day
    first = await _db(
        collection.update_one(
            {"_id": day, "capped_at": None},
            {"$set": {"capped_at": tehran_now().isoformat()}},
        )
    )
    if getattr(first, "modified_count", 0):
        logger.warning("web_search_budget threshold=100 day=%s cap_usd=%.2f", day, cap)
    return None


async def settle(day: str | None, cost_usd: float) -> None:
    """Replace the reservation made on ``day`` with the real cost."""
    if day is None:
        return
    if cost_usd > MAX_SEARCH_COST_USD:
        logger.warning(
            "web_search_budget price above reservation cost_usd=%.4f", cost_usd
        )
    try:
        doc = await _db(
            _collection().find_one_and_update(
                {"_id": day},
                {"$inc": {"spent_usd": cost_usd - MAX_SEARCH_COST_USD}},
                return_document=ReturnDocument.AFTER,
            )
        )
    except Exception as exc:
        logger.warning("web_search_budget settle failed error=%s", type(exc).__name__)
        return
    if doc is None:
        return
    spent = float(doc["spent_usd"])
    if day == _day():
        SPEND_USD.set(spent)
    line = WARN_SHARE * _cap()
    if cost_usd > 0 and spent - cost_usd < line <= spent:
        logger.warning(
            "web_search_budget threshold=80 day=%s spent_usd=%.4f cap_usd=%.2f",
            day,
            spent,
            _cap(),
        )


async def refresh_gauges() -> None:
    """Copy today's total and the cap to the metrics page."""
    CAP_USD.set(_cap())
    try:
        doc = await _db(_collection().find_one({"_id": _day()}))
    except Exception as exc:
        logger.warning("web_search_budget read failed error=%s", type(exc).__name__)
        return
    SPEND_USD.set(float((doc or {}).get("spent_usd") or 0.0))
