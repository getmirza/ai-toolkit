"""GET /transcribes/realtime: a user's extension (realtime) sessions."""

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from apps.transcribe import realtime_sessions as rs
from apps.transcribe.models import TranscribeTask
from server.config import Settings

INTERNAL = "http://media:8000/api/media/v1/"
PUBLIC = "https://getmirza.ir/api/media/v1/"
NOW = datetime(2026, 10, 17, tzinfo=UTC)


@pytest.fixture(autouse=True)
def media_bases(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Settings, "media_base_url", INTERNAL)
    monkeypatch.setattr(Settings, "media_public_base_url", PUBLIC)


def _row(**kw: object) -> SimpleNamespace:
    base = {
        "uid": "t1",
        "result": "سلام دنیا",
        "file_url": f"{INTERNAL}f/abc",
        "audio_duration_seconds": 12.5,
        "task_status": "completed",
        "is_deleted": False,
        "meta_data": {"realtime": True, "audio_saved": True},
        "created_at": NOW,
    }
    return SimpleNamespace(**{**base, **kw})


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(rs.router)
    app.dependency_overrides[rs.auth] = lambda: SimpleNamespace(uid="usr")
    return TestClient(app)


def _find(rows: list, total: int | None = None) -> MagicMock:
    query = MagicMock()
    query.sort.return_value.skip.return_value.limit.return_value.to_list = AsyncMock(
        return_value=rows
    )
    query.count = AsyncMock(return_value=len(rows) if total is None else total)
    return MagicMock(return_value=query)


def _list(rows: list, total: int | None = None, **params: object):
    find = _find(rows, total)
    with (
        patch.object(rs, "require_tenant_id", return_value="ten"),
        patch.object(rs, "require_user_id", return_value="usr"),
        patch.object(TranscribeTask, "find", find),
    ):
        response = _client().get("/transcribes/realtime", params=params)
    return response, find


@pytest.mark.unit
class TestList:
    def test_item_shape_and_public_audio_url(self) -> None:
        response, _ = _list([_row()])
        assert response.status_code == 200
        body = response.json()
        assert body["total"] == 1
        assert body["items"][0] == {
            "uid": "t1",
            "created_at": NOW.isoformat().replace("+00:00", "Z"),
            "duration_seconds": 12.5,
            "audio_url": f"{PUBLIC}f/abc",
            "text": "سلام دنیا",
            "status": "completed",
            "audio_saved": True,
        }

    def test_query_is_scoped_to_user_tenant_and_realtime(self) -> None:
        _, find = _list([])
        query = find.call_args.args[0]
        assert query["tenant_id"] == "ten"
        assert query["user_id"] == "usr"
        assert query["is_deleted"] is False
        assert query["meta_data.realtime"] is True

    def test_pagination_is_applied_and_total_is_the_full_count(self) -> None:
        response, find = _list([_row()], total=41, offset=20, limit=10)
        body = response.json()
        assert (body["total"], body["offset"], body["limit"]) == (41, 20, 10)
        find.return_value.sort.assert_called_once_with("-created_at")
        find.return_value.sort.return_value.skip.assert_called_once_with(20)
        find.return_value.sort.return_value.skip.return_value.limit.assert_called_once_with(10)

    @pytest.mark.parametrize("params", [{"limit": 0}, {"limit": 101}, {"offset": -1}])
    def test_bad_pagination_is_rejected(self, params: dict) -> None:
        response, _ = _list([], **params)
        assert response.status_code == 422

    @pytest.mark.parametrize(
        "file_url", ["realtime://audio-not-saved", "realtime://missing-audio", ""]
    )
    def test_placeholder_audio_is_hidden(self, file_url: str) -> None:
        response, _ = _list([_row(file_url=file_url, meta_data={"realtime": True, "audio_saved": False})])
        item = response.json()["items"][0]
        assert item["audio_url"] is None
        assert item["audio_saved"] is False

    def test_missing_transcript_is_empty_string(self) -> None:
        response, _ = _list([_row(result=None)])
        assert response.json()["items"][0]["text"] == ""

    def test_audio_saved_defaults_to_true_for_old_rows(self) -> None:
        response, _ = _list([_row(meta_data={"realtime": True})])
        assert response.json()["items"][0]["audio_saved"] is True


@pytest.mark.unit
class TestDetail:
    def _get(self, row: object):
        get_item = AsyncMock(return_value=row)
        with (
            patch.object(rs, "require_tenant_id", return_value="ten"),
            patch.object(rs, "require_user_id", return_value="usr"),
            patch.object(TranscribeTask, "get_item", get_item),
        ):
            response = _client().get("/transcribes/realtime/t1")
        return response, get_item

    def test_returns_the_session_scoped_to_the_owner(self) -> None:
        response, get_item = self._get(_row())
        assert response.status_code == 200
        assert response.json()["uid"] == "t1"
        get_item.assert_awaited_once_with("t1", tenant_id="ten", user_id="usr")

    def test_unknown_or_foreign_uid_is_404(self) -> None:
        response, _ = self._get(None)
        assert response.status_code == 404

    def test_non_realtime_task_is_404(self) -> None:
        response, _ = self._get(_row(meta_data={}))
        assert response.status_code == 404

    def test_deleted_task_is_404(self) -> None:
        response, _ = self._get(_row(is_deleted=True))
        assert response.status_code == 404
