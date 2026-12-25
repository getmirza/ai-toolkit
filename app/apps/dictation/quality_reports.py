"""Private dashboard and idempotent UTC reports for opted-in keyboards."""

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Response
from pymongo.asynchronous.collection import AsyncCollection

from apps.backoffice.access import require_backoffice
from server.config import Settings

from . import quality_store
from .intelligence import Comparison, analyze

READ = require_backoffice("read", human_only=True)
router = APIRouter(prefix="/dictation/quality", dependencies=[Depends(READ)])
logger = logging.getLogger(__name__)


async def _snapshot(
    coll: AsyncCollection, end: datetime, days: int, **filters: str | None
) -> dict:
    query = {"created_at": {"$gte": end - timedelta(days=days * 2), "$lt": end}}
    comparison = Comparison(end, days, **filters)
    cursor = coll.find(query, {"_id": 0}).sort("created_at", -1).batch_size(500)
    async with cursor:
        while batch := await cursor.to_list(length=500):
            await asyncio.to_thread(comparison.extend, batch)
    return await asyncio.to_thread(comparison.result)


async def _release(coll: AsyncCollection, end: datetime, days: int) -> dict | None:
    """Compare the two newest observed stable releases over the same period."""
    versions = await coll.distinct(
        "app_version", {"created_at": {"$gte": end - timedelta(days=days), "$lt": end}}
    )
    stable = sorted(
        (v for v in versions if "-" not in v),
        key=lambda v: tuple(map(int, v.split("."))),
        reverse=True,
    )
    if len(stable) < 2:
        return None
    latest, prior = stable[:2]
    data = await _snapshot(coll, end, days, app_version=latest, baseline_version=prior)
    return {
        "version": latest,
        "baseline": prior,
        "sessions": data["current"]["sessions"],
        "baseline_sessions": data["previous"]["sessions"],
        "issues": [i for i in data["issues"] if i["status"] in ("new", "regression")],
    }


async def generate_reports(now: datetime) -> None:
    """Catch up the latest complete day and week after a restart."""
    coll = await quality_store.collection()
    reports = coll.database["reports"]
    await reports.create_index("created_at", expireAfterSeconds=35 * 86400)
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    for days, end in (
        (1, midnight),
        (7, midnight - timedelta(days=midnight.weekday())),
    ):
        date = (end - timedelta(days=1)).date().isoformat()
        key = {"_id": f"{days}-{date}"}
        if await reports.find_one(key):
            continue
        data = await _snapshot(coll, end, days)
        doc = {
            "release": await _release(coll, end, days),
            "created_at": now,
            "date": date,
            "days": days,
            "current": data["current"],
            "issues": data["issues"],
            "gaps": data["gaps"],
        }
        await reports.update_one(key, {"$setOnInsert": doc}, upsert=True)


async def run_worker() -> None:
    """Keep transient reporting failures isolated from other service workers."""
    while Settings.quality_telemetry_enabled:
        try:
            await generate_reports(datetime.now(UTC))
        except Exception:
            logger.exception("Keyboard report failed, retrying in 15 minutes")
        await asyncio.sleep(900)


@router.get("/intelligence")
async def intelligence(
    response: Response,
    days: int = 7,
    app_version: str | None = None,
    baseline_version: str | None = None,
    language: str | None = None,
    device: str | None = None,
    model: str | None = None,
    network_type: str | None = None,
    os_major: str | None = None,
    context: str | None = None,
    feature: Literal["swipe", "suggest", "auto", "voice", "typing"] | None = None,
) -> dict:
    """Return aggregates and a limited action sample without persistent IDs."""
    response.headers["Cache-Control"] = "private, no-store"
    if days not in (1, 7, 14) or (
        baseline_version and (not app_version or app_version == baseline_version)
    ):
        raise HTTPException(422, "Choose distinct versions and a supported range")
    if not Settings.quality_telemetry_enabled:
        data = analyze([], datetime.now(UTC), days)
        data["gaps"].insert(0, "دریافت گزارش کیفیت غیرفعال است")
        return {**data, "reports": []}
    coll = await quality_store.collection()
    data = await _snapshot(
        coll,
        datetime.now(UTC),
        days,
        app_version=app_version,
        baseline_version=baseline_version,
        language=language,
        device=device,
        model=model,
        network_type=network_type,
        os_major=os_major,
        context=context,
        feature=feature,
    )
    data["reports"] = (
        await coll
        .database["reports"]
        .find({}, {"_id": 0, "created_at": 0})
        .sort("date", -1)
        .limit(10)
        .to_list(length=10)
    )
    today = datetime.now(UTC).date()
    for period, lag in ((1, 1), (7, today.weekday() + 1)):
        expected = (today - timedelta(days=lag)).isoformat()
        if not any(
            r["date"] == expected and r["days"] == period for r in data["reports"]
        ):
            data["gaps"].append(f"گزارش {period} روزه به‌روز نیست")
    return data
