"""Dictation cleanup speed metrics: server time and client-reported user wait."""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.dictation import metrics, routes
from apps.dictation.schemas import CleanupRequest
from utils.prom import REGISTRY

USER = SimpleNamespace(uid="u1", tenant_id="t1", workspace_id=None)


@pytest.fixture(autouse=True)
def fresh_metrics() -> Iterator[None]:
    REGISTRY.clear()
    yield
    REGISTRY.clear()


def cleanup_with(status: TaskStatusEnum, result: str | None) -> AsyncMock:
    task = SimpleNamespace(uid="x", task_status=status, result=result, error=None)
    return AsyncMock(return_value=task)


@pytest.mark.parametrize(
    ("size", "bucket"),
    [(1, "short"), (60, "short"), (61, "medium"), (200, "medium"), (201, "long")],
)
async def test_cleanup_ok_observed_by_length(size: int, bucket: str) -> None:
    with (
        patch.object(
            routes.services,
            "cleanup_dictation",
            cleanup_with(TaskStatusEnum.completed, "ok"),
        ),
        patch.object(routes, "require_tenant_id", return_value="t"),
        patch.object(routes, "require_user_id", return_value="u"),
    ):
        await routes.cleanup(CleanupRequest(text="a" * size), USER)
    assert metrics.CLEANUP_SECONDS.count(outcome="ok", length_bucket=bucket) == 1
    assert metrics.CLEANUP_SECONDS.count(outcome="error", length_bucket=bucket) == 0


async def test_cleanup_failure_observed_as_error() -> None:
    with (
        patch.object(
            routes.services,
            "cleanup_dictation",
            cleanup_with(TaskStatusEnum.error, None),
        ),
        patch.object(routes, "require_tenant_id", return_value="t"),
        patch.object(routes, "require_user_id", return_value="u"),
        pytest.raises(BaseHTTPException),
    ):
        await routes.cleanup(CleanupRequest(text="hello"), USER)
    assert metrics.CLEANUP_SECONDS.count(outcome="error", length_bucket="short") == 1


async def test_cleanup_exception_observed_as_error() -> None:
    boom = AsyncMock(side_effect=RuntimeError("x"))
    with (
        patch.object(routes.services, "cleanup_dictation", boom),
        patch.object(routes, "require_tenant_id", return_value="t"),
        patch.object(routes, "require_user_id", return_value="u"),
        pytest.raises(RuntimeError),
    ):
        await routes.cleanup(CleanupRequest(text="hello"), USER)
    assert metrics.CLEANUP_SECONDS.count(outcome="error", length_bucket="short") == 1


async def test_timing_telemetry_feeds_user_wait() -> None:
    await routes.report_telemetry(
        {"event": "dictation_timing", "release_to_text_ms": 800, "cleanup_ms": 450.5},
        None,
    )
    assert metrics.USER_WAIT_SECONDS.count(kind="release_to_text") == 1
    assert metrics.USER_WAIT_SECONDS.total(kind="release_to_text") == pytest.approx(0.8)
    assert metrics.USER_WAIT_SECONDS.count(kind="cleanup_client") == 1
    assert metrics.USER_WAIT_SECONDS.total(kind="cleanup_client") == pytest.approx(
        0.4505
    )


@pytest.mark.parametrize(
    "bad", [None, -5, 0, 120_001, 10**9, "fast", True, float("nan")]
)
async def test_bad_timing_values_ignored(bad: object) -> None:
    await routes.report_telemetry(
        {"event": "dictation_timing", "release_to_text_ms": bad, "cleanup_ms": bad},
        None,
    )
    assert metrics.USER_WAIT_SECONDS.count(kind="release_to_text") == 0
    assert metrics.USER_WAIT_SECONDS.count(kind="cleanup_client") == 0


async def test_other_events_and_missing_fields_ignored() -> None:
    await routes.report_telemetry({"event": "crash", "release_to_text_ms": 500}, None)
    await routes.report_telemetry({"event": "dictation_timing"}, None)
    assert metrics.USER_WAIT_SECONDS.count(kind="release_to_text") == 0


def test_buckets_resolve_around_one_second() -> None:
    for bound in (0.5, 0.75, 1, 1.5, 2):
        assert bound in metrics.CLEANUP_SECONDS.buckets
        assert bound in metrics.USER_WAIT_SECONDS.buckets
