"""Audit writes and one structured access-log line per back-office request."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from utils.tracing import get_trace_id

from .access import Admin
from .models import BackofficeAudit

logger = logging.getLogger(__name__)


async def record(admin: Admin, action: str, target: str) -> None:
    """
    Write one audit row before the data is returned (fail closed).

    ``target`` names what was seen, e.g. ``user:<id>`` or ``task:<type>:<uid>``.
    Revealed values (phone, Telegram id) are never passed in.
    """
    await BackofficeAudit(
        ts=datetime.now(UTC),
        admin_user_id=admin.user_id,
        action=action,
        target=target,
        trace_id=get_trace_id(),
    ).insert()


@contextmanager
def access_log(endpoint: str, admin: Admin) -> Iterator[dict[str, Any]]:
    """Log one line per request: trace, admin, endpoint, duration, rows."""
    started = time.monotonic()
    state: dict[str, Any] = {"rows": 0}
    try:
        yield state
    finally:
        logger.info(
            "backoffice.request trace_id=%s admin=%s endpoint=%s "
            "duration_ms=%d rows=%d",
            get_trace_id(),
            admin.user_id,
            endpoint,
            int((time.monotonic() - started) * 1000),
            state["rows"],
        )
