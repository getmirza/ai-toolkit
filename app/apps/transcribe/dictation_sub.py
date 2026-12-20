"""
Keyboard subscription: a thin client of the saas metered sessions.

saas (the finance service) holds all of the logic: who has seconds, how many
sessions run at once, what a dictation costs when its links are retried, and
the settling of sessions that never finished (saas ``apps/session``). This
module only talks to it:

- **Start.** A realtime session whose config says ``purpose: "dictation"``
  opens a saas session for the asset ``dictation_seconds``, with coins at the
  live price as the fallback. The keyboard's ``attempt_id`` is the saas
  ``operation_key``, so one dictation is charged once. saas answers how the
  session is paid (``subscription`` or ``fallback``) and, when nothing else
  can pay, the cap in seconds.
- **While it runs.** A heartbeat every ``HEARTBEAT_SECONDS`` reports the
  seconds used. Its answer can move the session to the fallback (its slot
  was taken) or tell that the session is over on the server.
- **End.** One ``finish`` with the seconds used. saas draws the seconds and
  charges the rest in coins. A finish that fails is tried again; if it never
  arrives, saas settles the session from its last heartbeat.

Every other session is a coin session of this service, exactly as before: no
purpose, ``attempt_mode: "segments"`` (meeting live links), saas not
reachable, or billing off. Nothing here may break a session.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from server.config import Settings
from utils.billing import attempts, finance
from utils.billing.attempts import SEGMENTS, clean_attempt_id

logger = logging.getLogger(__name__)

ASSET = "dictation_seconds"
PURPOSE = "dictation"
# saas keeps a session's lease for 90 s; a heartbeat renews it. The first one
# comes early, so that a short dictation has its seconds on record at saas if
# its finish is lost (saas then settles it from the last heartbeat).
HEARTBEAT_SECONDS = 30.0
FIRST_HEARTBEAT_SECONDS = 5.0
# Opening the saas session may delay the start of a dictation by at most this
# long; after it the session runs on coins, as before.
OPEN_TIMEOUT_SECONDS = float(os.getenv("DICTATION_SUB_OPEN_TIMEOUT_SECONDS", "3"))
REQUEST_TIMEOUT_SECONDS = 10.0
# The plan question before an AI edit must not hold the keyboard.
PLAN_TIMEOUT_SECONDS = 1.5
# The package list asked when nothing is left; past this the card is the old one.
PACKAGES_TIMEOUT_SECONDS = 3.0
# A finish that fails is sent again after these waits (seconds): about 50 s in
# all, most of the 90 s lease, so a short saas restart is ridden out. After
# that saas settles the session from its last heartbeat.
FINISH_WAITS: tuple[float, ...] = (1.0, 3.0, 6.0, 12.0, 25.0)
# The coin pre-check of a live session, as before: one minute.
PRECHECK_SECONDS = 60
# saas says why a session is not paid from the subscription; the app knows
# these names.
_REASONS = {"no_units": "no_seconds", "session_limit": "session_limit"}


@dataclass
class Subscription:
    """One running saas session of a dictation."""

    user_id: str
    workspace_id: str | None
    session_id: str
    # "subscription": the user's seconds pay, the rest goes to coins.
    # "fallback": saas charges the whole session in coins.
    billing: str
    seconds_left: float
    # Set when nothing pays above the seconds left: the session ends there.
    cap_seconds: float | None = None
    reason: str | None = None
    # The seconds of audio so far (set by the realtime bridge).
    units: Callable[[], float] | None = field(default=None, repr=False)
    # Called when a heartbeat changed ``billing`` or ``cap_seconds``.
    on_change: Callable[[Subscription], Awaitable[None]] | None = field(
        default=None, repr=False
    )
    # True when the end of the session will send its finish (a billed
    # session); otherwise the session is closed with 0 seconds.
    handed_over: bool = False
    finished: bool = False
    # True when saas says the session is over there (its lease ran out and it
    # was settled): nothing pays audio from then on.
    over: bool = False
    _beater: asyncio.Task[None] | None = field(default=None, repr=False)


@dataclass(frozen=True)
class Decision:
    """
    How a session is paid.

    ``declared`` is True when the client said ``purpose: "dictation"``; only
    such a client is told the outcome (older apps never see a new message).
    ``subscription`` is the saas session when saas runs this one. ``reason``
    says why a declared session is not paid from the subscription.
    ``refused``: nothing can pay it.
    """

    declared: bool = False
    subscription: Subscription | None = None
    reason: str | None = None
    refused: bool = False

    def message(self) -> dict[str, Any] | None:
        """Return the ``session`` message for the client, or None to send nothing."""
        if not self.declared:
            return None
        saas = self.subscription
        if saas is not None and saas.billing == "subscription":
            return {
                "type": "session",
                "billing": "subscription",
                "seconds_left": math.floor(saas.seconds_left),
            }
        return {"type": "session", "billing": "coin", "reason": self.reason}


_BACKGROUND: set[asyncio.Future[Any]] = set()


def _in_background(work: Awaitable[None]) -> None:
    task = asyncio.ensure_future(work)
    _BACKGROUND.add(task)
    task.add_done_callback(_BACKGROUND.discard)


async def drain() -> None:
    """Wait for sessions that are being closed (tests and shutdown)."""
    while _BACKGROUND:
        await asyncio.gather(*list(_BACKGROUND), return_exceptions=True)
        # Awaiting finished work does not give the loop a turn; the callbacks
        # that take it out of the set need one.
        await asyncio.sleep(0)


async def _post(path: str, body: dict[str, Any]) -> dict[str, Any]:
    async with finance.get_ufaas_client() as client:
        response = await client.post(path, json=body, timeout=REQUEST_TIMEOUT_SECONDS)
        response.raise_for_status()
        return response.json()


async def plan_active(user_id: str, workspace_id: str | None) -> bool:
    """
    Tell whether the keyboard plan (free week or paid package) has time left.

    The keyboard's AI edits are included in the plan (owner, 20 Dec 2026): a person
    with seconds left uses them without coins. False when saas cannot answer, so a
    failure never makes anything free; the coin check then decides as before.
    """
    params: dict[str, str] = {"user_id": user_id, "asset": ASSET}
    if workspace_id:
        params["workspace_id"] = workspace_id
    if finance.resource_variant:
        params["variant"] = finance.resource_variant
    try:
        async with finance.get_ufaas_client() as client:
            response = await client.get(
                "/sessions/summary", params=params, timeout=PLAN_TIMEOUT_SECONDS
            )
            response.raise_for_status()
            return math.floor(_units(response.json().get("units_left"))) > 0
    except Exception:
        logger.warning("dictation_sub.plan_active: saas did not answer", exc_info=True)
        return False


async def summary(user_id: str, workspace_id: str | None) -> dict[str, Any]:
    """
    Return what the user has of the subscription, for the app.

    saas answers (``GET /sessions/summary``): the seconds left, when the last
    of them expire, and how many subscription dictations run now beside the
    limit. Raises when saas cannot answer: the app must not show 0 hours to
    someone who has paid.
    """
    params: dict[str, str] = {"user_id": user_id, "asset": ASSET}
    if workspace_id:
        params["workspace_id"] = workspace_id
    if finance.resource_variant:
        params["variant"] = finance.resource_variant
    async with finance.get_ufaas_client() as client:
        response = await client.get(
            "/sessions/summary", params=params, timeout=REQUEST_TIMEOUT_SECONDS
        )
        response.raise_for_status()
        data = response.json()
    seconds = math.floor(_units(data.get("units_left")))
    body: dict[str, Any] = {
        "active": seconds > 0,
        "seconds_left": seconds,
        "expires_at": data.get("expire_at") if seconds > 0 else None,
        "active_sessions": int(data.get("live_sessions") or 0),
        "max_sessions": data.get("max_sessions"),
        # The one-per-user free week (saas flags it while it holds hours).
        "trial": bool(data.get("trial")) and seconds > 0,
    }
    # Owner, 16 Dec 2026: a used-up plan looked like «never bought» and did not
    # ask to buy. The packages still in their period tell the size of the
    # package and that it is used up. Extra fields: an older app ignores them.
    # Owner, 16 Dec 2026: a plan with time left shows a bar of the package too,
    # so the size is sent always. A slow answer does not hold the card.
    try:
        packages = await asyncio.wait_for(
            _packages(user_id, workspace_id), PACKAGES_TIMEOUT_SECONDS
        )
        body.update(_period(packages, seconds, body["active_sessions"]))
    except Exception:
        logger.warning(
            "dictation_sub.packages_unreadable user=%s", user_id, exc_info=True
        )
    return body


async def _packages(user_id: str, workspace_id: str | None) -> list[dict[str, Any]]:
    """Return the user's packages of the asset still in their period, used up or not."""
    # The personal workspace has the user's id; its packages carry no workspace.
    if workspace_id == user_id:
        workspace_id = None
    rows = await finance.list_all_rows(
        "/enrollments", {"user_id": user_id, "asset": ASSET}
    )
    return [
        row
        for row in rows
        # A pool is the user's own or one workspace's, never both (saas).
        if row.get("user_id") == user_id and row.get("workspace_id") == workspace_id
    ]


def _period(
    packages: list[dict[str, Any]], seconds_left: int, live_sessions: int
) -> dict[str, Any]:
    """
    Return the package size and period end, and a card when all is used up.

    ``total_seconds`` and ``period_ends_at`` cover the packages in their
    period. When none has seconds left, ``card`` is what the app shows instead
    of its own: the package is used up, buy one to go on. The server words the
    card, so it can be changed without an app update.

    With seconds left, only the packages that still hold them count: the
    soonest to expire is drawn first, so they are the latest to expire whose
    sizes cover what is left. A used-up older package does not halve the bar.
    """
    if seconds_left > 0:
        packages = _holding(packages, seconds_left)
    total = sum((_size(row) for row in packages), 0.0)
    if not packages or total <= 0 or not math.isfinite(total):
        return {}
    ends = [row.get("expire_at") for row in packages]
    out: dict[str, Any] = {
        "total_seconds": math.floor(total),
        "period_ends_at": None if None in ends else max(ends),
    }
    # A live dictation may hold the last seconds; it is not «used up» yet.
    if seconds_left <= 0 and live_sessions == 0:
        gift = all(
            str(row.get("idempotency_key") or "").startswith("trial:")
            for row in packages
        )
        out["card"] = _used_up_card(gift)
    return out


def _size(row: dict[str, Any]) -> float:
    """Return the dictation seconds one package gave."""
    return sum(
        (
            _units(bundle.get("quota"))
            for bundle in row.get("bundles") or []
            if bundle.get("asset") == ASSET
        ),
        0.0,
    )


def _holding(packages: list[dict[str, Any]], seconds_left: int) -> list[dict[str, Any]]:
    """Return the latest-expiring packages whose sizes cover ``seconds_left``."""
    held: list[dict[str, Any]] = []
    covered = 0.0
    for row in sorted(
        packages, key=lambda r: str(r.get("expire_at") or "9999"), reverse=True
    ):
        if covered >= seconds_left:
            break
        held.append(row)
        covered += _size(row)
    return held


def _used_up_card(gift: bool) -> dict[str, Any]:
    title = (
        {"fa": "هدیه تمام شد", "en": "Your gift is used up"}
        if gift
        else {"fa": "بسته تمام شد", "en": "Your package is used up"}
    )
    return {
        "kind": "ended",
        "warn": True,
        "title": title,
        "body": {
            "fa": (
                "برای ادامه‌ی دیکته‌ی آنلاین بسته بخرید. دیکته‌ی آفلاین و تایپ رایگان است."
            ),
            "en": (
                "Buy a package to go on with online dictation."
                " Offline dictation and typing are free."
            ),
        },
        "action": "buy",
        "button": {"fa": "خرید بسته", "en": "Buy a package"},
    }


# ---------------------------------------------------------- session start


async def _open(
    user_id: str,
    workspace_id: str | None,
    client_config: dict[str, Any],
    coin_per_second: float,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "user_id": user_id,
        "workspace_id": workspace_id,
        "asset": ASSET,
        "fallback": {
            "asset": "coin",
            "unit_price": str(round(coin_per_second, 9)),
            "precheck_units": PRECHECK_SECONDS,
        },
        "meta_data": {"service": "transcribe", "realtime": True},
    }
    if finance.resource_variant:
        body["variant"] = finance.resource_variant
    # One dictation (its live links and its file) is one saas operation.
    operation = clean_attempt_id(client_config.get("attempt_id"))
    if operation:
        body["operation_key"] = operation
    return await _post("/sessions", body)


async def _in_this_ledger(user_id: str, client_config: dict[str, Any]) -> bool:
    """Tell whether the dictation's attempt is in this service's coin ledger."""
    attempt_id = clean_attempt_id(client_config.get("attempt_id"))
    if not attempt_id:
        return False
    try:
        return await attempts.find(user_id, attempt_id) is not None
    except Exception:
        # The ledger cannot be read: the charge at the end decides (it reads
        # the ledger again and fails loudly if it still cannot).
        logger.warning(
            "dictation_sub.ledger_unreadable user=%s", user_id, exc_info=True
        )
        return False


def _close_late(
    opening: asyncio.Future[dict[str, Any]], user_id: str, workspace_id: str | None
) -> None:
    """Close a saas session whose open returned after this service gave up."""
    _BACKGROUND.discard(opening)
    if opening.cancelled() or opening.exception() is not None:
        return
    opened = opening.result()
    if opened.get("billing") == "refused" or not opened.get("session_id"):
        return
    logger.warning(
        "dictation_sub.late_session_closed user=%s saas_session=%s",
        user_id,
        opened["session_id"],
    )
    abandon(
        Subscription(
            user_id=user_id,
            workspace_id=workspace_id,
            session_id=str(opened["session_id"]),
            billing=str(opened.get("billing")),
            seconds_left=0.0,
        )
    )


def _units(value: object) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) and number > 0 else 0.0


async def decide(
    user_id: str,
    workspace_id: str | None,
    client_config: dict[str, Any],
    *,
    no_coins: bool = False,
    coin_per_second: float = 0.0,
) -> Decision:
    """
    Ask saas how a new realtime session is paid. Never raises.

    ``no_coins``: this service's coin pre-check failed. Then only a session
    paid from the subscription may run.

    A Decision with a ``subscription`` holds a saas session: the caller must
    hand it over to the end of the session (``finish_session``) or call
    ``abandon``.
    """
    if client_config.get("purpose") != PURPOSE:
        # No purpose, or one this server does not know: as before.
        return Decision()
    if client_config.get("attempt_mode") == SEGMENTS:
        # A meeting's live links add up into one attempt with its file
        # transcription; that sum is kept in coins here, so they stay on coins.
        return Decision(declared=True, reason="attempt")
    if not Settings.finance_api_key or coin_per_second <= 0:
        return Decision(declared=True, reason="unavailable")
    if await _in_this_ledger(user_id, client_config):
        # One attempt has one ledger. This dictation's earlier link was a
        # coin link of this service, so the attempt is in this service's
        # ledger: every later part stays there, and saas is not told.
        return Decision(declared=True, reason="attempt")
    # The open is not cut when this service stops waiting for it: a request
    # that saas still answers has made a session there (a slot, and for a
    # user without coins reserved seconds). It is closed when it returns.
    opening = asyncio.ensure_future(
        _open(user_id, workspace_id, client_config, coin_per_second)
    )
    try:
        opened = await asyncio.wait_for(asyncio.shield(opening), OPEN_TIMEOUT_SECONDS)
        billing = opened["billing"]
        session_id = str(opened["session_id"])
    except Exception as exc:
        if not opening.done():
            _BACKGROUND.add(opening)
            opening.add_done_callback(
                lambda done: _close_late(done, user_id, workspace_id)
            )
        logger.warning(
            "dictation_sub.open_failed user=%s error=%s; the session runs on coins",
            user_id,
            type(exc).__name__,
            exc_info=True,
        )
        return Decision(declared=True, reason="unavailable")
    reason = _REASONS.get(str(opened.get("reason")), opened.get("reason"))
    if billing == "refused":
        # Nothing can pay. With coins (by this service's own check) the
        # session still runs on them, as before.
        return Decision(declared=True, reason=reason, refused=no_coins)
    cap = opened.get("cap_units")
    subscription = Subscription(
        user_id=user_id,
        workspace_id=workspace_id,
        session_id=session_id,
        billing=billing,
        seconds_left=_units(opened.get("units_available")),
        cap_seconds=None if cap is None else _units(cap),
        reason=reason,
    )
    logger.info(
        "dictation_sub.session_started user=%s saas_session=%s billing=%s "
        "seconds_left=%d cap_seconds=%s reason=%s",
        user_id,
        session_id,
        billing,
        subscription.seconds_left,
        "-" if subscription.cap_seconds is None else f"{subscription.cap_seconds:g}",
        reason or "-",
    )
    if billing != "subscription" and no_coins:
        # saas would charge coins this service found missing: not started.
        abandon(subscription)
        return Decision(declared=True, reason=reason, refused=True)
    return Decision(declared=True, subscription=subscription, reason=reason)


# ---------------------------------------------------------- while it runs


async def _apply(subscription: Subscription, answer: dict[str, Any]) -> bool:
    """Take a heartbeat's answer; return False when the session is over."""
    if answer.get("status") != "open":
        # Its lease ran out and saas settled it (or it was finished).
        logger.warning(
            "dictation_sub.session_over user=%s saas_session=%s status=%s",
            subscription.user_id,
            subscription.session_id,
            answer.get("status"),
        )
        # Nothing pays audio from now on: the bridge ends the session at the
        # next audio, like at a cap.
        subscription.over = True
        subscription.cap_seconds = 0.0
        await _changed(subscription)
        return False
    cap = answer.get("cap_units")
    cap_seconds = None if cap is None else _units(cap)
    billing = str(answer.get("billing") or subscription.billing)
    if (billing, cap_seconds) == (subscription.billing, subscription.cap_seconds):
        return True
    logger.warning(
        "dictation_sub.billing_changed user=%s saas_session=%s billing=%s "
        "cap_seconds=%s",
        subscription.user_id,
        subscription.session_id,
        billing,
        "-" if cap_seconds is None else f"{cap_seconds:g}",
    )
    subscription.billing, subscription.cap_seconds = billing, cap_seconds
    if billing != "subscription":
        subscription.reason = "session_limit"
    await _changed(subscription)
    return True


async def _changed(subscription: Subscription) -> None:
    if subscription.on_change is None:
        return
    try:
        await subscription.on_change(subscription)
    except Exception:
        logger.warning("dictation_sub.change_not_applied", exc_info=True)


async def _beat_until_cancelled(subscription: Subscription) -> None:
    wait = min(FIRST_HEARTBEAT_SECONDS, HEARTBEAT_SECONDS)
    while True:
        await asyncio.sleep(wait)
        wait = HEARTBEAT_SECONDS
        used = subscription.units() if subscription.units is not None else 0.0
        try:
            answer = await _post(
                f"/sessions/{subscription.session_id}/heartbeat",
                {"units_used": round(used, 3)},
            )
        except Exception:
            # The next round tries again; the session goes on either way.
            logger.warning(
                "dictation_sub.heartbeat_failed user=%s saas_session=%s",
                subscription.user_id,
                subscription.session_id,
                exc_info=True,
            )
            continue
        if not await _apply(subscription, answer):
            return


def start_heartbeat(subscription: Subscription) -> None:
    """Send heartbeats in the background until ``stop`` is called."""
    subscription._beater = asyncio.create_task(_beat_until_cancelled(subscription))


def stop(subscription: Subscription | None) -> None:
    """Stop the heartbeats (the audio is over). Never raises."""
    if subscription is None:
        return
    beater, subscription._beater = subscription._beater, None
    if beater is not None:
        beater.cancel()


# ------------------------------------------------------------ session end


async def _finish(
    subscription: Subscription, seconds: float, meta_data: dict[str, Any] | None
) -> dict[str, Any] | Exception:
    """Send the finish, again when it fails; the last error when it never arrived."""
    body = {
        "units_used": round(max(0.0, seconds), 3),
        # Built from the saas session: the same for every try.
        "idempotency_key": finish_key(subscription),
        "meta_data": meta_data,
    }
    for attempt, wait in enumerate((*FINISH_WAITS, None)):
        try:
            return await _post(f"/sessions/{subscription.session_id}/finish", body)
        except Exception as exc:
            logger.warning(
                "dictation_sub.finish_retry user=%s saas_session=%s try=%d error=%s",
                subscription.user_id,
                subscription.session_id,
                attempt + 1,
                type(exc).__name__,
            )
            if wait is None:
                return exc
            await asyncio.sleep(wait)
    return RuntimeError("no finish was sent")  # pragma: no cover - never reached


def finish_key(subscription: Subscription) -> str:
    """Return the idempotency key of the session's finish."""
    return f"ai-toolkit:rt-session:{subscription.session_id}"


async def finish_session(
    subscription: Subscription,
    seconds: float,
    *,
    meta_data: dict[str, Any],
    task_uid: str | None,
) -> None:
    """
    End the saas session with the seconds used; saas charges it. Never raises.

    When the finish never arrives, nothing is charged here: saas settles the
    session from its last heartbeat when its lease is over.
    """
    stop(subscription)
    subscription.finished = True
    result = await _finish(subscription, seconds, meta_data)
    if isinstance(result, Exception):
        # Counted and logged with every other usage saas did not record.
        finance._record_meter_failure(
            result,
            user_id=subscription.user_id,
            workspace_id=subscription.workspace_id,
            amount=round(seconds, 3),
            meta_data=meta_data,
            idempotency_key=finish_key(subscription),
        )
        logger.error(
            "dictation_sub.finish_failed user=%s saas_session=%s task_uid=%s "
            "seconds=%g (saas settles it from its last heartbeat)",
            subscription.user_id,
            subscription.session_id,
            task_uid,
            seconds,
        )
        return
    logger.info(
        "dictation_sub.metered user=%s saas_session=%s task_uid=%s seconds=%g "
        "seconds_drawn=%s overflow_seconds=%s coin_amount=%s coin_unpaid=%s "
        "settled=%s",
        subscription.user_id,
        subscription.session_id,
        task_uid,
        seconds,
        result.get("asset_units_drawn"),
        result.get("fallback_units"),
        result.get("fallback_amount"),
        result.get("fallback_unpaid"),
        result.get("settled"),
    )


def abandon(subscription: Subscription | None) -> None:
    """
    Close a saas session that will not be billed (refused, failed, never run).

    In the background, with 0 seconds: its slot is free at once instead of
    after the lease. A session whose end sends its own finish is left alone.
    """
    if subscription is None or subscription.finished or subscription.handed_over:
        return
    stop(subscription)
    subscription.finished = True

    async def close() -> None:
        if isinstance(await _finish(subscription, 0.0, None), Exception):
            logger.warning(
                "dictation_sub.close_failed user=%s saas_session=%s",
                subscription.user_id,
                subscription.session_id,
            )

    _in_background(close())
