"""Regression tests: GET /dictation/history must not 500 on audio/legacy rows."""

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from apps.dictation import routes
from server.config import Settings

INTERNAL = "http://media:8000/api/media/v1/"
PUBLIC = "https://getmirza.ir/api/media/v1/"
NOW = datetime(2026, 10, 16, tzinfo=UTC)


@pytest.fixture(autouse=True)
def media_bases(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Settings, "media_base_url", INTERNAL)
    monkeypatch.setattr(Settings, "media_public_base_url", PUBLIC)


def _find(rows: list) -> MagicMock:
    query = MagicMock()
    query.sort.return_value.limit.return_value.to_list = AsyncMock(return_value=rows)
    return MagicMock(return_value=query)


def _transcribe(**kw: object) -> SimpleNamespace:
    base = {
        "uid": "t1",
        "result": "متن",
        "file_url": f"{INTERNAL}f/abc",
        "audio_duration_seconds": 3.0,
        "created_at": NOW,
    }
    return SimpleNamespace(**{**base, **kw})


def _dictation(**kw: object) -> SimpleNamespace:
    base = {
        "uid": "d1",
        "result": "پاک‌نویس",
        "meta_data": {"transcribe_task_uid": "t1"},
        "input_variables": {"content": "خام"},
        "created_at": NOW,
    }
    return SimpleNamespace(**{**base, **kw})


async def _history(
    *,
    scope: str,
    q: str | None = None,
    transcribes: list | None = None,
    dictations: list | None = None,
    linked: object = None,
) -> tuple[list[dict], MagicMock]:
    from apps.ocr.models import OcrTask
    from apps.transcribe.models import TranscribeTask

    tr_find = _find(transcribes or [])
    get_item = (
        AsyncMock(side_effect=linked)
        if isinstance(linked, Exception)
        else AsyncMock(return_value=linked)
    )
    with (
        patch.object(routes, "require_tenant_id", return_value="ten"),
        patch.object(routes, "require_user_id", return_value="usr"),
        patch.object(routes.PrompticTask, "find", _find(dictations or [])),
        patch.object(TranscribeTask, "find", tr_find),
        patch.object(TranscribeTask, "get_item", get_item),
        patch.object(OcrTask, "find", _find([])),
    ):
        items = await routes.get_dictation_history(
            limit=10, q=q, scope=scope, user=SimpleNamespace()
        )
    return items, tr_find


class TestTranscribeRows:
    async def test_internal_media_url_is_made_public(self) -> None:
        items, _ = await _history(scope="transcribe", transcribes=[_transcribe()])
        assert items[0]["audio_url"] == f"{PUBLIC}f/abc"
        assert items[0]["text"] == "متن"
        assert items[0]["duration_seconds"] == pytest.approx(3.0)

    @pytest.mark.parametrize(
        ("file_url", "expected"),
        [
            ("realtime://session-1", None),
            ("", None),
            ("https://cdn.example.com/a.mp3", "https://cdn.example.com/a.mp3"),
            (f"{PUBLIC}f/xyz", f"{PUBLIC}f/xyz"),
        ],
    )
    async def test_non_internal_urls_do_not_break(
        self, file_url: str, expected: str | None
    ) -> None:
        items, _ = await _history(
            scope="transcribe", transcribes=[_transcribe(file_url=file_url)]
        )
        assert items[0]["audio_url"] == expected

    async def test_empty_result_rows_are_skipped(self) -> None:
        items, _ = await _history(
            scope="transcribe", transcribes=[_transcribe(result=None)]
        )
        assert items == []

    async def test_row_without_created_at_does_not_break(self) -> None:
        items, _ = await _history(
            scope="transcribe", transcribes=[_transcribe(created_at=None)]
        )
        assert items[0]["created_at"] is None

    async def test_search_filters_on_result_field(self) -> None:
        _, tr_find = await _history(
            scope="transcribe", q="جلسه", transcribes=[_transcribe()]
        )
        query = tr_find.call_args.args[0]
        assert "result" in query
        assert "text" not in query


class TestDictationRows:
    async def test_linked_transcription_with_audio(self) -> None:
        items, _ = await _history(
            scope="dictation", dictations=[_dictation()], linked=_transcribe()
        )
        assert items[0]["audio_url"] == f"{PUBLIC}f/abc"
        assert items[0]["duration_seconds"] == pytest.approx(3.0)
        assert items[0]["raw_text"] == "خام"

    async def test_without_transcribe_link(self) -> None:
        items, _ = await _history(
            scope="dictation", dictations=[_dictation(meta_data=None)]
        )
        assert items[0]["audio_url"] is None
        assert items[0]["duration_seconds"] is None

    async def test_realtime_transcription_has_no_audio(self) -> None:
        items, _ = await _history(
            scope="dictation",
            dictations=[_dictation()],
            linked=_transcribe(file_url="realtime://s1"),
        )
        assert items[0]["audio_url"] is None

    async def test_missing_or_failing_linked_task_does_not_500(self) -> None:
        for linked in (None, RuntimeError("db down")):
            items, _ = await _history(
                scope="dictation", dictations=[_dictation()], linked=linked
            )
            assert items[0]["audio_url"] is None
            assert items[0]["text"] == "پاک‌نویس"

    async def test_legacy_row_without_input_variables(self) -> None:
        items, _ = await _history(
            scope="dictation",
            dictations=[_dictation(input_variables=None, meta_data={})],
        )
        assert items[0]["raw_text"] is None


async def test_scope_all_merges_newest_first() -> None:
    older = _transcribe(uid="old", created_at=datetime(2026, 1, 1, tzinfo=UTC))
    items, _ = await _history(
        scope="all",
        transcribes=[older],
        dictations=[_dictation()],
        linked=_transcribe(),
    )
    assert [i["uid"] for i in items] == ["d1", "old"]
