"""Unit tests for the transcription time-estimate endpoint."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from apps.transcribe import estimate_routes, eta


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(estimate_routes.router)
    app.dependency_overrides[estimate_routes.auth] = lambda: SimpleNamespace(
        user_id="user-1"
    )
    return TestClient(app)


@pytest.mark.unit
class TestTranscribeEstimateRoute:
    def test_returns_seconds_range_and_basis(self) -> None:
        with patch.object(eta, "_queue_wait_seconds", AsyncMock(return_value=0.0)):
            response = _client().get(
                "/estimates/transcribe", params={"audio_seconds": 1200}
            )

        assert response.status_code == 200
        body = response.json()
        expected = eta.estimate(duration_s=1200)
        assert body["estimated_seconds"] == expected.seconds
        assert body["estimated_range_seconds"] == [expected.low, expected.high]
        assert body["basis"] == "duration"

    def test_missing_duration_has_no_public_estimate(self) -> None:
        with patch.object(eta, "_queue_wait_seconds", AsyncMock(return_value=0.0)):
            response = _client().get("/estimates/transcribe")

        assert response.json() == {
            "estimated_seconds": None,
            "estimated_range_seconds": None,
            "basis": "unknown_duration",
        }

    def test_social_link_adds_download_time(self) -> None:
        with patch.object(eta, "_queue_wait_seconds", AsyncMock(return_value=0.0)):
            plain = (
                _client()
                .get("/estimates/transcribe", params={"audio_seconds": 4500})
                .json()
            )
            social = (
                _client()
                .get(
                    "/estimates/transcribe",
                    params={
                        "audio_seconds": 4500,
                        "source_url": "https://x.com/someone/status/123456",
                    },
                )
                .json()
            )

        assert social["estimated_seconds"] > plain["estimated_seconds"]
        assert social["basis"] == "duration+social"

    def test_queue_wait_is_included(self) -> None:
        with patch.object(eta, "_queue_wait_seconds", AsyncMock(return_value=30.0)):
            response = _client().get(
                "/estimates/transcribe", params={"audio_seconds": 60}
            )

        assert response.json()["estimated_seconds"] == (
            eta.estimate(duration_s=60).seconds + 30
        )

    def test_queue_failure_still_answers(self) -> None:
        with patch.object(
            eta, "_queue_wait_seconds", AsyncMock(side_effect=RuntimeError("redis"))
        ):
            response = _client().get(
                "/estimates/transcribe", params={"audio_seconds": 60}
            )

        assert response.status_code == 200

    @pytest.mark.parametrize("value", ["-1", "abc", "999999999"])
    def test_rejects_invalid_duration(self, value: str) -> None:
        response = _client().get(
            "/estimates/transcribe", params={"audio_seconds": value}
        )

        assert response.status_code == 422
