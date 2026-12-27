"""
Re-send customer webhooks that failed, so a finished result is not lost.

Before (2026-11): fastapi_mongo_base POSTs a task's webhook once. If the
customer's server did not answer at that moment, the error was only written to
the task log and the customer never heard that the job was done.

Now: when the POST for a *finished* task fails, the same body is stored in the
``webhook_outbox`` collection and sent again with growing waits for up to 24 h.

Rules:
- Only customer webhooks. Mirza's own bot (``/api/bot/`` URLs) is skipped: it
  has its own recovery, and a late repeat could send a user the result twice.
- Never a URL whose host is localhost or a literal private/loopback IP
  (e.g. ``http://127.0.0.1:8000/...``). Seen from our container that is our
  own network, never the customer's server: it cannot succeed, and retrying
  it for 24 h only pokes internal services (AI-TOOLKIT-2A).
- Only tasks with exactly one webhook URL, because the library does not say
  which of several URLs failed.
- Every retry carries ``X-Mirza-Event-Id`` (``<task uid>:<status>``), the same
  on each attempt, so the receiver can drop repeats.
- If a later POST for the same task succeeds, the pending retry is cancelled;
  a newer failure replaces the stored body.
- The success path is unchanged: nothing is stored when the first POST works.
"""

from __future__ import annotations

import ipaddress
import logging
from datetime import UTC, datetime, timedelta
from typing import Any, cast
from urllib.parse import urlsplit

import httpx
import json_advanced as json  # the encoder fastapi_mongo_base uses (dates too)
from pymongo.asynchronous.collection import AsyncCollection

from server.config import Settings
from utils.lifecycle import wait_for_shutdown

logger = logging.getLogger(__name__)

Outbox = AsyncCollection[dict[str, Any]]

COLLECTION = "webhook_outbox"
BOT_PATH_PREFIX = "/api/bot/"
# Wait before attempt 2, 3, ... (seconds). After the last one the gap stays
# at the last value until DEADLINE.
BACKOFF_SECONDS = (60, 300, 900, 3600, 3 * 3600, 6 * 3600)
DEADLINE = timedelta(hours=24)
# While one attempt is in flight, nobody else may pick the row.
CLAIM_SECONDS = 120
SEND_TIMEOUT_SECONDS = 15.0
BATCH_LIMIT = 50


# ---------------------------------------------------------------- helpers


def _now() -> datetime:
    return datetime.now(UTC)


def _utc(value: datetime) -> datetime:
    """Mongo may hand back naive datetimes; they are UTC."""
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def _collection(model: type[object]) -> Outbox:
    """Return the outbox collection (same database as the task collections)."""
    return cast("Any", model).get_pymongo_collection().database[COLLECTION]


def webhook_urls(task: object) -> list[str]:
    """Return the webhook URLs, read from the same places as fastapi_mongo_base."""
    meta = getattr(task, "meta_data", None) or {}
    found = [
        getattr(task, "webhook_url", None),
        meta.get("webhook"),
        meta.get("webhook_url"),
    ]
    return [url for url in found if url]


def is_bot_url(url: str) -> bool:
    """Tell whether the URL belongs to Mirza's own bot."""
    return urlsplit(url).path.startswith(BOT_PATH_PREFIX)


def is_internal_url(url: str) -> bool:
    """
    Tell whether the URL points at localhost or a literal private IP.

    Only the written host is checked (no DNS lookup), so this stays fast and
    never blocks; internal Docker names are not covered on purpose.
    """
    host = (urlsplit(url).hostname or "").lower().rstrip(".")
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.is_private or address.is_loopback or address.is_link_local


def build_body(task: object, extra: dict[str, object]) -> str:
    """Rebuild the JSON body exactly as fastapi_mongo_base.emit_signals does."""
    model = cast("Any", task)
    data = model.model_dump(
        exclude=model.webhook_exclude_fields,
        include=model.webhook_include_fields,
    )
    data.update({"task_type": task.__class__.__name__})
    data.update(extra)
    return json.dumps(data)


def event_id(task: object) -> str:
    """Return the id that stays the same on every retry: task uid and status."""
    status = getattr(task, "task_status", "")
    return f"{getattr(task, 'uid', '')}:{getattr(status, 'value', status)}"


def next_wait(attempts: int) -> timedelta:
    """Wait after ``attempts`` failed tries (the first try counts as 1)."""
    index = min(max(attempts, 1), len(BACKOFF_SECONDS)) - 1
    return timedelta(seconds=BACKOFF_SECONDS[index])


# ------------------------------------------------- called after each send


async def after_final_emit(
    task: object, *, failed: bool, extra: dict[str, object]
) -> None:
    """
    Remember a failed final webhook, or cancel a retry after a later success.

    Called by ``StoredTaskMixin.emit_signals`` for finished tasks only. Never
    raises: a problem here must not break the task itself.
    """
    if not Settings.webhook_retry_enabled:
        return
    uid = getattr(task, "uid", "?")
    try:
        urls = webhook_urls(task)
        customer = [url for url in urls if not is_bot_url(url)]
        if not customer:
            return
        outbox = _collection(type(task))
        if not failed:
            await outbox.update_many(
                {"task_uid": uid, "status": "pending"},
                {"$set": {"status": "superseded", "updated_at": _now()}},
            )
            return
        if len(urls) != 1:
            logger.warning(
                "webhook_outbox.skip task=%s reason=several_urls count=%s",
                uid, len(urls),
            )  # fmt: skip
            return
        if is_internal_url(customer[0]):
            logger.warning("webhook_outbox.skip task=%s reason=internal_address", uid)
            return
        await _remember(outbox, task, customer[0], build_body(task, extra))
    except Exception:
        logger.exception("webhook_outbox.remember_failed task=%s", uid)


async def _remember(outbox: Outbox, task: object, url: str, body: str) -> None:
    """Store (or refresh) the failed delivery so the worker re-sends it."""
    uid = getattr(task, "uid", "")
    now = _now()
    await outbox.update_one(
        {"task_uid": uid, "url": url},
        {
            "$set": {
                "status": "pending",
                "body": body,
                "headers": dict(getattr(task, "webhook_custom_headers", None) or {}),
                "event_id": event_id(task),
                "task_type": task.__class__.__name__,
                "next_attempt_at": now + next_wait(1),
                "updated_at": now,
            },
            "$setOnInsert": {"created_at": now, "attempts": 1, "last_error": None},
        },
        upsert=True,
    )
    logger.warning("webhook_outbox.queued task=%s event=%s", uid, event_id(task))


# ------------------------------------------------------- background worker


async def post(url: str, headers: dict[str, str], body: str) -> int:
    """Send one webhook; return the HTTP status (tests replace this)."""
    async with httpx.AsyncClient(timeout=SEND_TIMEOUT_SECONDS) as client:
        response = await client.post(url, headers=headers, content=body)
        return response.status_code


async def _claim(outbox: Outbox, now: datetime) -> dict[str, Any] | None:
    """Take one due row, pushing its time forward so no one else sends it."""
    return await outbox.find_one_and_update(
        {"status": "pending", "next_attempt_at": {"$lte": now}},
        {"$set": {"next_attempt_at": now + timedelta(seconds=CLAIM_SECONDS)}},
        sort=[("next_attempt_at", 1)],
    )


def _customer_side(error: str | None) -> bool:
    """Tell whether the last answer was a 4xx refusal (408 and 429 are only slow)."""
    if not error or not error.startswith("HTTP "):
        return False
    try:
        status = int(error.removeprefix("HTTP "))
    except ValueError:
        return False
    return 400 <= status < 500 and status not in (408, 429)


async def deliver(outbox: Outbox, row: dict[str, Any], now: datetime) -> str:
    """Try one row once; return delivered / pending / failed / unreachable."""
    if is_internal_url(row["url"]):
        # Rows queued before internal addresses were skipped: drop, don't send.
        await outbox.update_one(
            {"_id": row["_id"]},
            {"$set": {"status": "unreachable", "updated_at": now}},
        )
        logger.warning(
            "webhook_outbox.skip task=%s reason=internal_address", row["task_uid"]
        )
        return "unreachable"
    attempt = int(row.get("attempts", 1)) + 1
    headers = {
        "Content-Type": "application/json",
        **row.get("headers", {}),
        "X-Mirza-Event-Id": row["event_id"],
        "X-Mirza-Delivery-Attempt": str(attempt),
    }
    error: str | None = None
    try:
        status = await post(row["url"], headers, row["body"])
        if 200 <= status < 300:
            await outbox.update_one(
                {"_id": row["_id"]},
                {
                    "$set": {
                        "status": "delivered",
                        "attempts": attempt,
                        "updated_at": now,
                    }
                },
            )
            logger.warning(
                "webhook_outbox.delivered task=%s attempt=%s", row["task_uid"], attempt
            )
            return "delivered"
        error = f"HTTP {status}"
    except Exception as exc:  # network errors are expected here
        error = f"{type(exc).__name__}: {exc}"[:300]

    if now - _utc(row["created_at"]) >= DEADLINE:
        await outbox.update_one(
            {"_id": row["_id"]},
            {
                "$set": {
                    "status": "failed",
                    "attempts": attempt,
                    "last_error": error,
                    "updated_at": now,
                }
            },
        )
        # The customer's own server refused (wrong address, removed route): a
        # fact about their setup, not a fault of ours. Still loud in the log,
        # but not an error event. Our own faults and outages stay errors.
        log = logger.warning if _customer_side(error) else logger.error
        log(
            "webhook_outbox.gave_up task=%s attempts=%s host=%s error=%s",
            row["task_uid"], attempt, urlsplit(row["url"]).netloc, error,
        )  # fmt: skip
        return "failed"
    await outbox.update_one(
        {"_id": row["_id"]},
        {
            "$set": {
                "attempts": attempt,
                "last_error": error,
                "next_attempt_at": now + next_wait(attempt),
                "updated_at": now,
            }
        },
    )
    return "pending"


async def deliver_due(
    model: type[object], *, now: datetime | None = None
) -> dict[str, int]:
    """Send every due row once; return counts per outcome."""
    outbox = _collection(model)
    counts: dict[str, int] = {}
    for _ in range(BATCH_LIMIT):
        moment = now or _now()
        row = await _claim(outbox, moment)
        if row is None:
            break
        outcome = await deliver(outbox, row, moment)
        counts[outcome] = counts.get(outcome, 0) + 1
    return counts


async def init_indexes() -> None:
    """One row per task and URL; fast lookup of due rows."""
    from apps.transcribe.models import TranscribeTask

    outbox = _collection(TranscribeTask)
    await outbox.create_index([("task_uid", 1), ("url", 1)], unique=True)
    await outbox.create_index([("status", 1), ("next_attempt_at", 1)])


async def run_worker() -> None:
    """App lifespan worker: re-send failed customer webhooks."""
    if not Settings.webhook_retry_enabled:
        return
    from apps.transcribe.models import TranscribeTask

    interval = max(5.0, Settings.webhook_retry_interval_seconds)
    while not await wait_for_shutdown(interval):
        try:
            await deliver_due(TranscribeTask)
        except Exception:
            logger.exception("webhook_outbox pass failed")
