"""
Keyboard subscription: realtime dictation paid from ``dictation_seconds``.

A subscription is one or more saas enrollments of the asset
``dictation_seconds`` (plan: docs/KEYBOARD_SUBSCRIPTION_PLAN_2026-11.md in the
platform repository, step S2).

A realtime session whose config says ``purpose: "dictation"`` is a
*subscription session* when the user has seconds left and holds fewer than
``Settings.dictation_sub_max_sessions`` live leases. Every other session is a
coin session, exactly as before: no purpose, ``attempt_mode: "segments"``
(the Qalam app's meeting live links), no seconds, the session limit, or any
error here.

The keyboard sends an ``attempt_id`` without a mode (one dictation: its live
links and its batch fallback). Such a session may be a subscription session.
One attempt is charged once: a later part of the same attempt draws only
the audio no earlier part has claimed, and its coin parts (the overflow here,
a live coin session, a batch fallback) are priced only on the audio the
seconds do not cover (``utils.billing.attempt_seconds``). The coin ledger
itself stays coin-only.

Session end: the session's seconds are drawn from ``dictation_seconds`` up to
what is left; only the seconds above that are priced in coins.

Lease (collection ``dictation_leases``, one document per user and slot)::

    {_id: "<user_id>:<slot>", user_id, slot, session_id, lease_until,
     created_at}

A user has ``dictation_sub_max_sessions`` slots. A session takes a free slot
by inserting its document (the unique ``_id`` lets only one of several
simultaneous starts win) or by taking over an expired one. It renews
``lease_until`` every ``RENEW_SECONDS`` while it runs and deletes the document
when it ends. A session that died stops renewing, so its slot is free again
after ``LEASE_SECONDS``; a TTL index removes the leftover document.

Nothing here may break a session: a failure while deciding gives a coin
session, and a failed renewal or release is only logged.
"""

from __future__ import annotations

import asyncio
import logging
import math
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import httpx
from pymongo.asynchronous.collection import AsyncCollection
from pymongo.errors import DuplicateKeyError

from server.config import Settings
from utils.billing import attempt_seconds, attempts, finance
from utils.billing.attempts import SEGMENTS
from utils.billing.saas import QuotaSchema

logger = logging.getLogger(__name__)

ASSET = "dictation_seconds"
PURPOSE = "dictation"
COLLECTION = "dictation_leases"
# A running session renews its lease this often.
RENEW_SECONDS = 30.0
# A lease not renewed for this long is free again (two missed renewals).
LEASE_SECONDS = 90.0
# Reading the seconds left and taking the lease may delay the start of a
# dictation by at most this long; after it the session runs on coins.
DECIDE_TIMEOUT_SECONDS = 3.0
# Freeing the lease must not hold up the end of a session.
RELEASE_TIMEOUT_SECONDS = 2.0
# A session's end reads the seconds left this many times before it gives up
# (the usage itself is retried by ``finance.meter_cost``, under its key).
READ_TRIES = 3
READ_BACKOFF_SECONDS = 0.2
# A user without coins needs at least this many seconds to start a
# subscription session, and the session ends when the seconds are used.
MIN_SECONDS_WITHOUT_COINS = 5.0
# A claim of an attempt without an outcome is metered again after this long,
# then with growing waits, at most RECONCILE_MAX_TRIES times.
RECONCILE_AFTER = timedelta(minutes=5)
RECONCILE_MAX_TRIES = 8
RECONCILE_MAX_WAIT = timedelta(hours=6)
# Seconds are metered to the millisecond; less than that is not a charge.
_PRECISION = 3

Leases = AsyncCollection[dict[str, Any]]


@dataclass
class Subscription:
    """One running subscription session and its lease."""

    user_id: str
    workspace_id: str | None
    session_id: str
    slot: str
    seconds_left: float
    _renewer: asyncio.Task[None] | None = field(default=None, repr=False)
    _ended: bool = field(default=False, repr=False)


@dataclass(frozen=True)
class Decision:
    """
    How a session is paid.

    ``declared`` is True when the client said ``purpose: "dictation"``; only
    such a client is told the outcome (older apps never see a new message).
    ``reason`` says why a declared session runs on coins.
    """

    declared: bool = False
    subscription: Subscription | None = None
    reason: str | None = None

    def message(self) -> dict[str, Any] | None:
        """Return the ``session`` message for the client, or None to send nothing."""
        if not self.declared:
            return None
        if self.subscription is not None:
            return {
                "type": "session",
                "billing": "subscription",
                "seconds_left": math.floor(self.subscription.seconds_left),
            }
        return {"type": "session", "billing": "coin", "reason": self.reason}


def _now() -> datetime:
    return datetime.now(UTC)


def _leases() -> Leases:
    from .models import TranscribeTask

    model = cast("Any", TranscribeTask)
    return model.get_pymongo_collection().database[COLLECTION]


# ------------------------------------------------------------------ leases


async def take_lease(
    user_id: str, session_id: str, *, now: datetime | None = None
) -> str | None:
    """
    Take a free slot of the user; return its id, or None when all are in use.

    Each step is one atomic write on one document, so simultaneous starts can
    never share a slot and never hold more slots than the limit.
    """
    now = now or _now()
    leases = _leases()
    for slot in range(max(0, Settings.dictation_sub_max_sessions)):
        slot_id = f"{user_id}:{slot}"
        lease = {
            "user_id": user_id,
            "slot": slot,
            "session_id": session_id,
            "lease_until": now + timedelta(seconds=LEASE_SECONDS),
            "created_at": now,
        }
        # A dead session's slot: only one start matches the expired document.
        taken = await leases.update_one(
            {"_id": slot_id, "lease_until": {"$lte": now}}, {"$set": lease}
        )
        if taken.matched_count:
            return slot_id
        try:
            await leases.insert_one({"_id": slot_id, **lease})
        except DuplicateKeyError:
            continue  # in use by a running session
        return slot_id
    return None


async def renew_lease(slot: str, session_id: str) -> bool:
    """Extend the lease; False when this session no longer holds the slot."""
    result = await _leases().update_one(
        {"_id": slot, "session_id": session_id},
        {"$set": {"lease_until": _now() + timedelta(seconds=LEASE_SECONDS)}},
    )
    return bool(result.matched_count)


async def release_lease(slot: str, session_id: str) -> None:
    """Free the slot when this session still holds it."""
    await _leases().delete_one({"_id": slot, "session_id": session_id})


async def live_leases(user_id: str) -> int:
    """Count the user's running subscription sessions (unexpired leases)."""
    return await _leases().count_documents({
        "user_id": user_id,
        "lease_until": {"$gt": _now()},
    })


async def init_indexes() -> None:
    """Expire dead leases; count a user's live ones from an index."""
    leases = _leases()
    await leases.create_index("lease_until", expireAfterSeconds=0)
    await leases.create_index([("user_id", 1), ("lease_until", 1)])


async def _renew_until_cancelled(subscription: Subscription) -> None:
    while True:
        await asyncio.sleep(RENEW_SECONDS)
        try:
            held = await renew_lease(subscription.slot, subscription.session_id)
        except Exception:
            # The next round tries again; the session goes on either way.
            logger.warning(
                "dictation_sub.lease_renew_failed user=%s session=%s",
                subscription.user_id,
                subscription.session_id,
                exc_info=True,
            )
            continue
        if not held:
            # Not renewed for LEASE_SECONDS (Mongo was away): the slot may
            # serve another session now. This session stays as it started.
            logger.warning(
                "dictation_sub.lease_lost user=%s session=%s",
                subscription.user_id,
                subscription.session_id,
            )
            return


def keep_lease(subscription: Subscription) -> None:
    """Renew the lease in the background until ``end`` is called."""
    subscription._renewer = asyncio.create_task(_renew_until_cancelled(subscription))


async def end(subscription: Subscription | None) -> None:
    """Stop renewing and free the slot, once. Never raises and never waits long."""
    if subscription is None or subscription._ended:
        return
    subscription._ended = True
    renewer, subscription._renewer = subscription._renewer, None
    if renewer is not None:
        renewer.cancel()
    try:
        async with asyncio.timeout(RELEASE_TIMEOUT_SECONDS):
            await release_lease(subscription.slot, subscription.session_id)
    except Exception:
        # It expires by itself after LEASE_SECONDS.
        logger.warning(
            "dictation_sub.lease_release_failed user=%s session=%s",
            subscription.user_id,
            subscription.session_id,
            exc_info=True,
        )


# ----------------------------------------------------------- seconds left


def prepaid_seconds(snapshot: QuotaSchema) -> float:
    """
    Return the seconds the user has bought and not used.

    Only ``leftover`` counts. For a postpaid tenant saas reports credit in
    ``available`` and ``quota``; a subscription is never borrowed.
    """
    if snapshot.overdue or snapshot.leftover is None:
        return 0.0
    left = float(snapshot.leftover)
    return left if math.isfinite(left) and left > 0 else 0.0


@dataclass(frozen=True)
class SecondsLeft:
    """
    The seconds a session can draw, read the way saas spends them.

    A usage in a workspace takes from the workspace's enrollments first and
    then from the user's personal ones (saas ``create_usage``), so both are
    read. ``total`` is their sum. Some enrollments can show in both reads (a
    team pack this user bought); ``sure`` is what one read alone shows, which
    is never more than there is.
    """

    total: float
    sure: float


async def read_seconds(user_id: str, workspace_id: str | None) -> SecondsLeft:
    """Read the ``dictation_seconds`` left in the workspace and personally."""
    if not workspace_id or str(workspace_id) == str(user_id):
        # A personal workspace is the user's own pool (saas maps it so).
        own = prepaid_seconds(await finance.get_quota_snapshot(user_id, asset=ASSET))
        return SecondsLeft(total=own, sure=own)
    async with finance.get_ufaas_client() as client:
        shared, own = await asyncio.gather(
            finance.get_quota_snapshot(
                user_id, workspace_id=workspace_id, asset=ASSET, client=client
            ),
            finance.get_quota_snapshot(user_id, asset=ASSET, client=client),
        )
    pools = (prepaid_seconds(shared), prepaid_seconds(own))
    return SecondsLeft(total=sum(pools), sure=max(pools))


async def seconds_left(user_id: str, workspace_id: str | None) -> float:
    """Return the ``dictation_seconds`` the user can draw in this workspace."""
    return (await read_seconds(user_id, workspace_id)).total


async def _read_seconds_again(user_id: str, workspace_id: str | None) -> SecondsLeft:
    """Read at a session's end: a failed read is tried again, then raises."""
    for attempt in range(READ_TRIES):
        try:
            return await read_seconds(user_id, workspace_id)
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            refused = (
                isinstance(exc, httpx.HTTPStatusError)
                and exc.response.status_code < 500
            )
            if refused or attempt + 1 >= READ_TRIES:
                raise
            await asyncio.sleep(READ_BACKOFF_SECONDS * (attempt + 1))
    raise RuntimeError  # pragma: no cover - the loop returns or raises


# ---------------------------------------------------------- session start


async def _try_subscription(
    user_id: str, workspace_id: str | None
) -> tuple[Subscription | None, str | None]:
    left = await seconds_left(user_id, workspace_id)
    if left <= 0:
        return None, "no_seconds"
    session_id = uuid.uuid4().hex[:16]
    try:
        slot = await take_lease(user_id, session_id)
        if slot is None:
            logger.info(
                "dictation_sub.limit_reached user=%s seconds_left=%d limit=%d",
                user_id,
                left,
                Settings.dictation_sub_max_sessions,
            )
            return None, "session_limit"
        leases = await live_leases(user_id)
    except BaseException:
        # Cut off or failed after the lease may exist: do not leave it held.
        # In the background, because Mongo may be the thing that is slow.
        _forget_lease(user_id, session_id)
        raise
    logger.info(
        "dictation_sub.session_started user=%s session=%s seconds_left=%d leases=%d",
        user_id,
        session_id,
        left,
        leases,
    )
    return (
        Subscription(
            user_id=user_id,
            workspace_id=workspace_id,
            session_id=session_id,
            slot=slot,
            seconds_left=left,
        ),
        None,
    )


_CLEANUPS: set[asyncio.Task[None]] = set()


async def _release_session(user_id: str, session_id: str) -> None:
    try:
        await _leases().delete_many({"user_id": user_id, "session_id": session_id})
    except Exception:
        # It expires by itself after LEASE_SECONDS.
        logger.warning(
            "dictation_sub.lease_release_failed user=%s session=%s",
            user_id,
            session_id,
            exc_info=True,
        )


def _forget_lease(user_id: str, session_id: str) -> None:
    task = asyncio.create_task(_release_session(user_id, session_id))
    _CLEANUPS.add(task)
    task.add_done_callback(_CLEANUPS.discard)


async def decide(
    user_id: str, workspace_id: str | None, client_config: dict[str, Any]
) -> Decision:
    """
    Decide how a new realtime session is paid. Never raises.

    A session that becomes a subscription session holds a lease: the caller
    must call ``end`` when the session is over.
    """
    if client_config.get("purpose") != PURPOSE:
        # No purpose, or one this server does not know: as before.
        return Decision()
    if client_config.get("attempt_mode") == SEGMENTS:
        # A meeting's live links add up into one attempt with its file
        # transcription; that sum is kept in coins, so they stay on coins.
        return Decision(declared=True, reason="attempt")
    if not Settings.finance_api_key:
        return Decision(declared=True, reason="unavailable")
    # Overdue coin debt does not stop a subscription session (intended: the
    # user paid for these seconds); it only stops what is paid in coins.
    try:
        async with asyncio.timeout(DECIDE_TIMEOUT_SECONDS):
            subscription, reason = await _try_subscription(user_id, workspace_id)
    except Exception as exc:
        logger.warning(
            "dictation_sub.decide_failed user=%s error=%s; the session runs on coins",
            user_id,
            type(exc).__name__,
            exc_info=True,
        )
        return Decision(declared=True, reason="unavailable")
    if subscription is not None:
        keep_lease(subscription)
    return Decision(declared=True, subscription=subscription, reason=reason)


# ------------------------------------------------------------ session end


@dataclass(frozen=True)
class Drawn:
    """
    What a session's end drew from the subscription.

    ``seconds`` were recorded for this session now. ``covered`` is how much of
    the session's audio the subscription pays for: the same, or more when
    earlier parts of the same attempt already drew seconds for this audio.
    Only the audio above ``covered`` is priced in coins.
    """

    seconds: float
    covered: float


async def _draw(
    subscription: Subscription,
    want_s: float,
    *,
    meta_data: dict[str, Any],
    idempotency_key: str,
) -> float:
    """
    Record up to ``want_s`` seconds; a 402 is tried once more, then 0.

    The second try asks only for what one read alone shows (``sure``): the
    first amount may have counted the same enrollments twice.
    """
    for tries_left in (1, 0):
        left = await _read_seconds_again(
            subscription.user_id, subscription.workspace_id
        )
        take = round(min(want_s, left.total if tries_left else left.sure), _PRECISION)
        if take <= 0:
            return 0.0
        try:
            usage = await finance.meter_cost(
                subscription.user_id,
                take,
                meta_data=meta_data,
                workspace_id=subscription.workspace_id,
                idempotency_key=idempotency_key,
                asset=ASSET,
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 402:
                raise
            if tries_left:
                continue
            return 0.0
        # A repeated charge returns the first usage: its amount is what counts.
        recorded = getattr(usage, "amount", None)
        return float(recorded) if recorded is not None else take
    return 0.0


async def _coin_paid_seconds(
    user_id: str, attempt_id: str, coin_per_second: float
) -> float:
    """Return the audio the attempt's coins paid, at this session's price."""
    if coin_per_second <= 0:
        return 0.0
    ledger = await attempts.find(user_id, attempt_id)
    charged = float((ledger or {}).get("charged") or 0.0)
    return max(0.0, charged) / coin_per_second


async def draw_seconds(
    subscription: Subscription,
    duration_s: float,
    *,
    meta_data: dict[str, Any],
    idempotency_key: str,
    attempt_id: str | None = None,
    coin_per_second: float = 0.0,
    replay: dict[str, Any] | None = None,
) -> Drawn:
    """
    Record up to ``duration_s`` seconds on the subscription.

    The seconds left are read again, because other sessions may have spent
    some. A 402 means another session spent them between the read and the
    usage: read and try once more; after a second 402 nothing is drawn.
    Any other failure raises: saas may or may not have recorded the usage.

    With an ``attempt_id`` (a keyboard dictation: its live links replay the
    same audio) only the audio no earlier part of the attempt has claimed is
    drawn, so one attempt is charged once (``utils.billing.attempt_seconds``).
    Audio that coins of the attempt already paid (an earlier live link that
    ran on coins) is not drawn either; ``coin_per_second`` is this session's
    coin price, to read the coin ledger's sum as seconds of audio.
    """
    user_id = subscription.user_id
    part = (
        await attempt_seconds.claim(
            user_id, attempt_id, idempotency_key, duration_s, replay=replay
        )
        if attempt_id
        else None
    )
    if not attempt_id or part is None:
        # No attempt, or one that takes no more parts: drawn on its own.
        seconds = await _draw(
            subscription,
            duration_s,
            meta_data=meta_data,
            idempotency_key=idempotency_key,
        )
        return Drawn(seconds=seconds, covered=seconds)
    seconds = 0.0
    if part.drawn is None:
        # If this raises, the claim stays open: other live parts count it as
        # covered (never drawn twice), coin parts do not (never free), and
        # ``reconcile_claims`` meters this part again.
        others = await attempt_seconds.covered(
            user_id, attempt_id, except_key=idempotency_key
        )
        paid = (others or 0.0) + await _coin_paid_seconds(
            user_id, attempt_id, coin_per_second
        )
        want = min(part.seconds, max(0.0, duration_s - paid))
        if want > 0:
            seconds = await _draw(
                subscription,
                want,
                meta_data=meta_data,
                idempotency_key=idempotency_key,
            )
        await attempt_seconds.set_drawn(user_id, attempt_id, idempotency_key, seconds)
    covered = await attempt_seconds.covered(user_id, attempt_id)
    return Drawn(seconds=seconds, covered=min(duration_s, covered or 0.0))


def replay_of(
    subscription: Subscription,
    *,
    duration_s: float,
    priced_as: str,
    meta_data: dict[str, Any],
    task_uid: str | None,
) -> dict[str, Any]:
    """Return what ``reconcile_claims`` needs to meter a session again."""
    return {
        "workspace_id": subscription.workspace_id,
        "session_id": subscription.session_id,
        "duration_s": float(duration_s),
        "priced_as": priced_as,
        "meta_data": dict(meta_data),
        "task_uid": task_uid,
    }


async def meter_session(
    subscription: Subscription,
    *,
    duration_s: float,
    priced_as: str,
    meta_data: dict[str, Any],
    task_uid: str | None,
) -> Drawn | None:
    """
    Draw the session from ``dictation_seconds``; price only the rest in coins.

    The two usages have their own idempotency keys, so a repeated metering of
    one session charges nothing more. A session of an attempt (a keyboard
    dictation) draws only the audio no earlier part of the attempt has paid.

    None: saas could not record the seconds (not a 402). It may still have
    them, so nothing is charged in coins for them now; for an attempt the
    claim stays open and ``reconcile_claims`` meters the session again.
    Never raises.
    """
    user_id = subscription.user_id
    session_id = subscription.session_id
    key = f"ai-toolkit:transcribe:{task_uid or f'session-{session_id}'}"
    try:
        drawn = await draw_seconds(
            subscription,
            duration_s,
            meta_data={**meta_data, "billing": "subscription"},
            idempotency_key=f"{key}:{ASSET}",
            attempt_id=attempts.clean_attempt_id(meta_data.get("attempt_id")),
            coin_per_second=finance.estimate_transcribe_cost(
                minutes=1 / 60.0, provider=priced_as
            ),
            replay=replay_of(
                subscription,
                duration_s=duration_s,
                priced_as=priced_as,
                meta_data=meta_data,
                task_uid=task_uid,
            ),
        )
    except Exception as exc:
        logger.warning(
            "dictation_sub.meter_failed part=seconds user=%s session=%s task_uid=%s "
            "seconds=%g error=%s",
            user_id,
            session_id,
            task_uid,
            duration_s,
            type(exc).__name__,
        )
        finance.log_metering_failure(task_uid or user_id, exc, kind="realtime")
        return None
    seconds = drawn.seconds
    # Seconds that earlier parts of the same attempt drew count as well.
    overflow_s = round(max(0.0, duration_s - drawn.covered), 3)
    coin_amount = (
        finance.estimate_transcribe_cost(minutes=overflow_s / 60.0, provider=priced_as)
        if overflow_s > 0
        else 0.0
    )
    logger.info(
        "dictation_sub.metered user=%s session=%s task_uid=%s seconds=%g "
        "overflow_seconds=%g coin_amount=%g covered_seconds=%g attempt=%s",
        user_id,
        session_id,
        task_uid,
        seconds,
        overflow_s,
        coin_amount,
        drawn.covered,
        meta_data.get("attempt_id") or "-",
    )
    if coin_amount <= 0:
        return drawn
    try:
        await finance.meter_cost(
            user_id,
            coin_amount,
            meta_data={
                **meta_data,
                "billing": finance.SUBSCRIPTION_OVERFLOW,
                "overflow_seconds": overflow_s,
            },
            workspace_id=subscription.workspace_id,
            idempotency_key=f"{key}:dictation_overflow",
        )
    except Exception as exc:
        logger.warning(
            "dictation_sub.meter_failed part=overflow user=%s session=%s task_uid=%s "
            "overflow_seconds=%g coin_amount=%g error=%s",
            user_id,
            session_id,
            task_uid,
            overflow_s,
            coin_amount,
            type(exc).__name__,
        )
        finance.log_metering_failure(task_uid or user_id, exc, kind="realtime")
    return drawn


# -------------------------------------------------------------- reconcile


async def _reconcile_claim(item: dict[str, Any], now: datetime) -> bool | None:
    """Meter one open claim again; True settled, False failed, None not due."""
    user_id, attempt_id, key = item["user_id"], item["attempt_id"], item["key"]
    retry_at = item.get("retry_at")
    if isinstance(retry_at, datetime):
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=UTC)
        if retry_at > now:
            return None
    replay = item.get("replay")
    tries = int(item.get("tries") or 0) + 1
    drawn: Drawn | None = None
    if isinstance(replay, dict):
        drawn = await meter_session(
            Subscription(
                user_id=user_id,
                workspace_id=replay.get("workspace_id"),
                session_id=str(replay.get("session_id") or "reconcile"),
                slot="",
                seconds_left=0.0,
            ),
            duration_s=float(replay.get("duration_s") or item.get("upto") or 0.0),
            priced_as=str(replay.get("priced_as") or "soniox"),
            meta_data=dict(replay.get("meta_data") or {}),
            task_uid=replay.get("task_uid"),
        )
    if drawn is not None:
        logger.info(
            "dictation_sub.reconciled user=%s attempt=%s key=%s seconds=%g tries=%d",
            user_id,
            attempt_id,
            key,
            drawn.seconds,
            tries,
        )
        return True
    last = tries >= RECONCILE_MAX_TRIES or not isinstance(replay, dict)
    wait = min(RECONCILE_AFTER * 2**tries, RECONCILE_MAX_WAIT)
    await attempt_seconds.note_try(
        user_id, attempt_id, key, retry_at=None if last else now + wait
    )
    logger.warning(
        "dictation_sub.reconcile_failed user=%s attempt=%s key=%s tries=%d",
        user_id,
        attempt_id,
        key,
        tries,
    )
    if last:
        # A person must look: the seconds of this part were never recorded.
        logger.error(
            "dictation_sub.reconcile_gave_up user=%s attempt=%s key=%s tries=%d",
            user_id,
            attempt_id,
            key,
            tries,
        )
    return False


async def reconcile_claims(*, now: datetime | None = None) -> dict[str, int]:
    """
    Settle draws of attempts that got no outcome (a saas failure, a restart).

    Each such part is metered again from what its claim kept, under the same
    saas idempotency keys, so nothing is charged twice. Safe to run in every
    worker. Returns how many were settled and how many failed again.
    """
    now = now or _now()
    counts = {"settled": 0, "failed": 0}
    for item in await attempt_seconds.stale(now - RECONCILE_AFTER):
        try:
            outcome = await _reconcile_claim(item, now)
        except Exception:
            logger.warning(
                "dictation_sub.reconcile_failed user=%s attempt=%s key=%s",
                item.get("user_id"),
                item.get("attempt_id"),
                item.get("key"),
                exc_info=True,
            )
            outcome = False
        if outcome is True:
            counts["settled"] += 1
        elif outcome is False:
            counts["failed"] += 1
    return counts
