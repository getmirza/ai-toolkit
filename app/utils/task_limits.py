"""
Per-user limit on tasks that run at the same time.

Rule (owner, 2026-11-08): a user on the free tier runs at most 1 task at once,
a paying user at most 3. A package can set another number: put
``max_parallel_tasks`` in the ``meta_data`` of an active enrollment or of one of
its bundles (an API package, for example). That number replaces both defaults.

Tasks above the limit are not rejected: they wait in order and start as soon as
one of the user's own tasks ends. The scope is the workspace, else the user
(the same scope as the free queue and the speech queue).

Single ai-toolkit process, like the other in-process queues; the state is lost
on restart, and a restarted task asks for its slot again.
"""

import asyncio
import logging
import time
from collections import deque
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from server.config import Settings
from utils.free_fallback.policy import admission_scope

logger = logging.getLogger(__name__)

PACKAGE_KEY = "max_parallel_tasks"
_PACKAGE_CACHE_SECONDS = 60.0


@dataclass
class _Waiter:
    future: asyncio.Future[None]
    limit: int


@dataclass
class _Gate:
    active: int = 0
    waiters: deque[_Waiter] = field(default_factory=deque)


_gates: dict[str, _Gate] = {}
_package_cache: dict[str, tuple[float, int | None]] = {}


def tier_of(task: object) -> str:
    """``free`` for a grace-tier task, else ``paid``."""
    return "free" if getattr(task, "is_free_fallback", False) else "paid"


def default_limit(tier: str) -> int:
    """The limit of a tier when no package says otherwise."""
    value = (
        Settings.user_max_parallel_free
        if tier == "free"
        else Settings.user_max_parallel_paid
    )
    return max(1, value)


def _positive_int(value: object) -> int | None:
    try:
        number = int(value)  # type: ignore[call-overload]
    except (TypeError, ValueError):
        return None
    return number if number >= 1 else None


def package_limit_from(enrollments: list[dict]) -> int | None:
    """The package's number: the largest ``max_parallel_tasks`` among active ones."""
    found: list[int] = []
    for enrollment in enrollments:
        if enrollment.get("status", "active") != "active":
            continue
        sources = [enrollment.get("meta_data") or {}]
        sources += [b.get("meta_data") or {} for b in enrollment.get("bundles") or []]
        found += [n for s in sources if (n := _positive_int(s.get(PACKAGE_KEY)))]
    return max(found) if found else None


async def _fetch_enrollments(*, user_id: str, workspace_id: str | None) -> list[dict]:
    from utils.billing.finance import get_ufaas_client

    params = {"user_id": user_id, "limit": 50}
    if workspace_id:
        params["workspace_id"] = workspace_id
    async with get_ufaas_client() as client:
        response = await client.get("/enrollments", params=params)
        response.raise_for_status()
        body = response.json()
    return body.get("items", []) if isinstance(body, dict) else body


async def package_limit(*, user_id: str, workspace_id: str | None) -> int | None:
    """The limit set by the user's package, if any (cached; never raises)."""
    if not Settings.finance_api_key:
        return None
    scope = admission_scope(workspace_id=workspace_id, user_id=user_id)
    cached = _package_cache.get(scope)
    if cached and time.monotonic() - cached[0] < _PACKAGE_CACHE_SECONDS:
        return cached[1]
    try:
        limit = package_limit_from(
            await _fetch_enrollments(user_id=user_id, workspace_id=workspace_id)
        )
    except Exception:
        # Unknown package: the tier default applies. Not cached, so the next
        # task asks again.
        logger.warning("task_limit.package_lookup_failed scope=%s", scope, exc_info=True)
        return None
    _package_cache[scope] = (time.monotonic(), limit)
    return limit


async def resolve_limit(task: object) -> tuple[int, str]:
    """``(limit, source)`` for ``task``: the package's, else its tier's default."""
    user_id = str(getattr(task, "user_id", "") or "")
    workspace_id = getattr(task, "workspace_id", None)
    if user_id:
        package = await package_limit(user_id=user_id, workspace_id=workspace_id)
        if package:
            return package, "package"
    tier = tier_of(task)
    return default_limit(tier), tier


def is_full(scope: str, limit: int) -> bool:
    """True when a new task of ``scope`` would have to wait."""
    gate = _gates.get(scope)
    return bool(gate and (gate.waiters or gate.active >= limit))


def _wake(gate: _Gate) -> None:
    while gate.waiters and gate.active < gate.waiters[0].limit:
        waiter = gate.waiters.popleft()
        if waiter.future.done():  # cancelled while waiting
            continue
        gate.active += 1
        waiter.future.set_result(None)


async def acquire(scope: str, limit: int) -> None:
    """Take one of ``scope``'s slots; wait in order when all are taken."""
    gate = _gates.setdefault(scope, _Gate())
    if not gate.waiters and gate.active < limit:
        gate.active += 1
        return
    waiter = _Waiter(asyncio.get_running_loop().create_future(), limit)
    gate.waiters.append(waiter)
    try:
        await waiter.future
    except asyncio.CancelledError:
        if waiter.future.done() and not waiter.future.cancelled():
            release(scope)  # woken and cancelled at once: give the slot back
        else:
            _remove(gate, waiter)
        raise


def _remove(gate: _Gate, waiter: _Waiter) -> None:
    try:
        gate.waiters.remove(waiter)
    except ValueError:
        pass


def release(scope: str) -> None:
    """Return a slot of ``scope`` and start the next waiting task."""
    gate = _gates.get(scope)
    if gate is None:
        return
    gate.active = max(0, gate.active - 1)
    _wake(gate)
    if gate.active == 0 and not gate.waiters:
        del _gates[scope]


def snapshot() -> dict[str, tuple[int, int]]:
    """``{scope: (running, waiting)}`` for scopes that have any task."""
    return {s: (g.active, len(g.waiters)) for s, g in _gates.items()}


@asynccontextmanager
async def task_slot(task: object) -> AsyncGenerator[None]:
    """Hold one of the task owner's slots while the task runs."""
    user_id = str(getattr(task, "user_id", "") or "")
    if not user_id:
        yield  # no owner to limit
        return
    scope = admission_scope(
        workspace_id=getattr(task, "workspace_id", None), user_id=user_id
    )
    limit, source = await resolve_limit(task)
    waited = is_full(scope, limit)
    started = time.monotonic()
    if waited:
        logger.info(
            "task_limit.waiting task=%s scope=%s limit=%d source=%s",
            getattr(task, "uid", "-"),
            scope,
            limit,
            source,
        )
    await acquire(scope, limit)
    if waited:
        logger.info(
            "task_limit.admitted task=%s scope=%s waited_s=%.1f",
            getattr(task, "uid", "-"),
            scope,
            time.monotonic() - started,
        )
    try:
        yield
    finally:
        release(scope)
