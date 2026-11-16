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
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from server.config import Settings
from utils.billing import finance
from utils.billing.attempts import SEGMENTS, clean_attempt_id

logger = logging.getLogger(__name__)

ASSET = "dictation_seconds"
PURPOSE = "dictation"
# saas keeps a session's lease for 90 s; a heartbeat renews it.
HEARTBEAT_SECONDS = 30.0
# Opening the saas session may delay the start of a dictation by at most this
# long; after it the session runs on coins, as before.
OPEN_TIMEOUT_SECONDS = 3.0
REQUEST_TIMEOUT_SECONDS = 10.0
# A finish that fails is sent again this many times in all, with growing
# waits; after that saas settles the session from its last heartbeat.
FINISH_TRIES = 4
FINISH_BACKOFF_SECONDS = 0.5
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


_BACKGROUND: set[asyncio.Task[None]] = set()


def _in_background(work: Awaitable[None]) -> None:
    task = asyncio.ensure_future(work)
    _BACKGROUND.add(task)
    task.add_done_callback(_BACKGROUND.discard)


async def drain() -> None:
    """Wait for sessions that are being closed (tests and shutdown)."""
    while _BACKGROUND:
        await asyncio.gather(*list(_BACKGROUND), return_exceptions=True)


async def _post(path: str, body: dict[str, Any]) -> dict[str, Any]:
    async with finance.get_ufaas_client() as client:
        response = await client.post(path, json=body, timeout=REQUEST_TIMEOUT_SECONDS)
        response.raise_for_status()
        return response.json()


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
    try:
        async with asyncio.timeout(OPEN_TIMEOUT_SECONDS):
            opened = await _open(user_id, workspace_id, client_config, coin_per_second)
        billing = opened["billing"]
        session_id = str(opened["session_id"])
    except Exception as exc:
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
    if subscription.on_change is not None:
        try:
            await subscription.on_change(subscription)
        except Exception:
            logger.warning("dictation_sub.change_not_applied", exc_info=True)
    return True


async def _beat_until_cancelled(subscription: Subscription) -> None:
    while True:
        await asyncio.sleep(HEARTBEAT_SECONDS)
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
) -> dict[str, Any] | None:
    """Send the finish, again when it fails; None when it never arrived."""
    body = {
        "units_used": round(max(0.0, seconds), 3),
        # Built from the saas session: the same for every try.
        "idempotency_key": f"ai-toolkit:rt-session:{subscription.session_id}",
        "meta_data": meta_data,
    }
    for attempt in range(FINISH_TRIES):
        try:
            return await _post(f"/sessions/{subscription.session_id}/finish", body)
        except Exception as exc:
            last = attempt + 1 >= FINISH_TRIES
            logger.warning(
                "dictation_sub.finish_retry user=%s saas_session=%s try=%d error=%s",
                subscription.user_id,
                subscription.session_id,
                attempt + 1,
                type(exc).__name__,
            )
            if last:
                return None
            await asyncio.sleep(FINISH_BACKOFF_SECONDS * 2**attempt)
    return None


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
    if result is None:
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
        if await _finish(subscription, 0.0, None) is None:
            logger.warning(
                "dictation_sub.close_failed user=%s saas_session=%s",
                subscription.user_id,
                subscription.session_id,
            )

    _in_background(close())
