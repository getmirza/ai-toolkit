"""
Dictation cleanup speed. Product target: p95 of cleanup < 1 s.

* ``mirza_toolkit_dictation_cleanup_seconds``: server time of POST /cleanup.
* ``mirza_toolkit_dictation_user_wait_seconds``: client-reported timing from
  ``dictation_timing`` telemetry; ``release_to_text`` is what the user waits
  after pressing stop, ``cleanup_client`` is the cleanup call as the app saw it.

No text or user identifier is labelled.
"""

from __future__ import annotations

import math
from typing import Any

from utils.prom import REGISTRY, Histogram

BUCKETS = (0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 8, 13, 20)
MAX_CLIENT_MS = 120_000
_CLIENT_FIELDS = {
    "release_to_text_ms": "release_to_text",
    "cleanup_ms": "cleanup_client",
}

CLEANUP_SECONDS = REGISTRY.register(
    Histogram(
        "mirza_toolkit_dictation_cleanup_seconds",
        "Server time of a dictation cleanup request.",
        {
            "outcome": ("ok", "error", "raw"),
            "length_bucket": ("short", "medium", "long"),
        },
        BUCKETS,
    )
)
USER_WAIT_SECONDS = REGISTRY.register(
    Histogram(
        "mirza_toolkit_dictation_user_wait_seconds",
        "Dictation waits reported by the client.",
        {"kind": ("release_to_text", "cleanup_client")},
        BUCKETS,
    )
)


def length_bucket(size: int) -> str:
    """Name the text length class used as a metric label."""
    return "short" if size <= 60 else "medium" if size <= 200 else "long"


def observe_client_timing(data: dict[str, Any]) -> None:
    """Record a ``dictation_timing`` event; skip missing, negative or absurd values."""
    if data.get("event") != "dictation_timing":
        return
    for field, kind in _CLIENT_FIELDS.items():
        value = data.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if not math.isfinite(value) or value <= 0 or value > MAX_CLIENT_MS:
            continue
        USER_WAIT_SECONDS.observe(value / 1000, kind=kind)
