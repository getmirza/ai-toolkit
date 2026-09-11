"""Pure aggregation helpers for the internal operations control room."""

from __future__ import annotations

from collections import Counter
from typing import Any


def summarize_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Return transparent operational totals without a composite health score."""
    event_counts = Counter(str(event.get("event_type", "unknown")) for event in events)
    source_counts = Counter(
        str(event["source_type"])
        for event in events
        if event.get("source_type")
    )
    active_users = {str(event["user_id"]) for event in events if event.get("user_id")}
    jobs = {str(event["job_id"]) for event in events if event.get("job_id")}
    failures = [event for event in events if event.get("event_type") == "job_failed"]
    failure_reasons = Counter(
        str((event.get("attributes") or {}).get("reason", "unknown"))
        for event in failures
    )

    return {
        "events": len(events),
        "active_users": len(active_users),
        "jobs_seen": len(jobs),
        "by_event_type": dict(sorted(event_counts.items())),
        "by_source_type": dict(sorted(source_counts.items())),
        "failure_reasons": dict(sorted(failure_reasons.items())),
    }
