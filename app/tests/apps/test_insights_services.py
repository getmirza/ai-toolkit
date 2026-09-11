from apps.insights.services import summarize_events


def test_summary_keeps_failures_and_sources_separate() -> None:
    summary = summarize_events([
        {
            "event_type": "job_received",
            "job_id": "job-1",
            "user_id": "user-1",
            "source_type": "youtube",
        },
        {
            "event_type": "job_failed",
            "job_id": "job-1",
            "user_id": "user-1",
            "source_type": "youtube",
            "attributes": {"reason": "provider_timeout"},
        },
        {
            "event_type": "job_delivered",
            "job_id": "job-2",
            "user_id": "user-2",
            "source_type": "voice",
        },
    ])

    assert summary == {
        "events": 3,
        "active_users": 2,
        "jobs_seen": 2,
        "by_event_type": {
            "job_delivered": 1,
            "job_failed": 1,
            "job_received": 1,
        },
        "by_source_type": {"voice": 1, "youtube": 2},
        "failure_reasons": {"provider_timeout": 1},
    }
