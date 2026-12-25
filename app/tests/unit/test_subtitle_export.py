"""Unit tests for subtitle cues and the (translated) SRT export."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.transcribe import subtitle_export, subtitle_routes, subtitles
from apps.transcribe.subtitle_export import SubtitleExportError
from apps.transcribe.subtitles import (
    SubtitleCue,
    cues_from_tokens,
    cues_from_youtube_tracks,
    from_stored,
    to_stored,
)


def _tok(text: str, start: int, end: int, **extra: object) -> SimpleNamespace:
    return SimpleNamespace(text=text, start_ms=start, end_ms=end, **extra)


def _task(cues: list[SubtitleCue] | None = None, **extra: object) -> SimpleNamespace:
    task = SimpleNamespace(
        uid="t1",
        user_id="user-1",
        workspace_id="ws-1",
        task_status=TaskStatusEnum.completed,
        result="plain text",
        provider_meta={"title": "Learn Arabic | lesson/1"},
        subtitle_cues=to_stored(cues or []),
        subtitle_exports=None,
        save=AsyncMock(),
    )
    for key, value in extra.items():
        setattr(task, key, value)
    return task


CUES = [
    SubtitleCue(0, 1500, "Hello everyone."),
    SubtitleCue(1500, 4000, "Today we learn a word."),
    SubtitleCue(4000, 6000, "It means weapon."),
]


@pytest.mark.unit
class TestCuesFromTokens:
    def test_sentences_become_cues_with_their_own_times(self) -> None:
        tokens = [
            _tok("Hel", 0, 200),
            _tok("lo", 200, 400),
            _tok(" every", 450, 800),
            _tok("one.", 800, 1100),
            _tok(" Today", 1300, 1600),
            _tok(" we", 1600, 1700),
            _tok(" start.", 1700, 2100),
        ]

        assert cues_from_tokens(tokens) == [
            SubtitleCue(0, 1100, "Hello everyone."),
            SubtitleCue(1300, 2100, "Today we start."),
        ]

    def test_a_long_pause_ends_the_cue(self) -> None:
        tokens = [_tok("سلام", 0, 300), _tok(" خوبی", 3000, 3400)]

        assert [c.text for c in cues_from_tokens(tokens)] == ["سلام", "خوبی"]

    def test_long_speech_is_split_at_a_word_break(self) -> None:
        tokens = [_tok(f" word{i}", i * 500, i * 500 + 400) for i in range(30)]

        cues = cues_from_tokens(tokens)

        assert len(cues) > 1
        assert all(c.end_ms - c.start_ms <= 6500 for c in cues)
        assert " ".join(c.text for c in cues) == " ".join(f"word{i}" for i in range(30))

    def test_offset_and_special_tokens(self) -> None:
        tokens = [
            _tok("<end>", 0, 0),
            _tok("Hi", 100, 300),
            _tok(" Hola", 100, 300, translation_status="translation"),
        ]

        assert cues_from_tokens(tokens, offset_ms=60_000) == [
            SubtitleCue(60_100, 60_300, "Hi")
        ]

    def test_no_tokens_gives_no_cues(self) -> None:
        assert cues_from_tokens([]) == []


@pytest.mark.unit
class TestTranscriptionCues:
    def test_reads_soniox_tokens_at_the_chunk_offset(self) -> None:
        from apps.transcribe import services

        result = SimpleNamespace(tokens=[_tok("Hi", 0, 300)])

        assert services._safe_cues(result, 1000) == [SubtitleCue(1000, 1300, "Hi")]

    def test_a_cue_failure_never_fails_the_transcription(self) -> None:
        from apps.transcribe import services

        assert services._safe_cues(SimpleNamespace(tokens=5)) == []
        assert services._safe_cues(SimpleNamespace()) == []


@pytest.mark.unit
class TestCuesFromYoutube:
    def test_reads_seconds_and_trims_overlaps(self) -> None:
        tracks = [
            {
                "language": "ar",
                "transcript": [
                    {"text": "مرحبا", "start": "0.5", "dur": "3.0"},
                    {"text": "  كيف\nحالك ", "start": "2.0", "dur": "1.5"},
                    {"text": "", "start": "4.0", "dur": "1"},
                ],
            },
            {"language": "en", "transcript": [{"text": "Hi", "start": 0, "dur": 1}]},
        ]

        assert cues_from_youtube_tracks(tracks) == [
            SubtitleCue(500, 2000, "مرحبا"),
            SubtitleCue(2000, 3500, "كيف حالك"),
        ]

    def test_missing_duration_gets_a_default(self) -> None:
        cues = cues_from_youtube_tracks([{"transcript": [{"text": "x", "start": 1}]}])

        assert cues == [SubtitleCue(1000, 3500, "x")]

    def test_no_usable_track(self) -> None:
        assert cues_from_youtube_tracks([{"transcript": None}, "bad"]) == []

    def test_stored_round_trip(self) -> None:
        stored = [c.model_dump() for c in to_stored(CUES)]

        assert from_stored(stored) == CUES


@pytest.mark.unit
class TestParseNumbered:
    def test_reads_numbered_lines_in_range(self) -> None:
        raw = "1|سلام\n 2 | دوم \nnote\n3|\n9|بیرون\n1|تکراری"

        assert subtitle_export.parse_numbered(raw, 3) == {1: "سلام", 2: "دوم"}


def _llm(*replies: str) -> AsyncMock:
    return AsyncMock(side_effect=[(reply, {"usage": {}}) for reply in replies])


def _billing(quota: float = 1000.0):
    return (
        patch.object(
            subtitle_export.finance, "check_quota", AsyncMock(return_value=quota)
        ),
        patch.object(subtitle_export.finance, "meter_cost", AsyncMock()),
        patch.object(subtitle_export, "_cost_for", return_value=0.5),
    )


@pytest.mark.unit
class TestExportSubtitles:
    async def test_original_language_is_free_and_uses_no_model(self) -> None:
        llm = _llm()
        with patch.object(subtitle_export, "call_openrouter", llm):
            export = await subtitle_export.export_subtitles(_task(CUES), None)

        llm.assert_not_awaited()
        assert export.filename == "Learn Arabic lesson 1.orig.srt"
        assert export.content.startswith("1\n00:00:00,000 --> 00:00:01,500\nHello")
        assert export.usage_amount == pytest.approx(0.0)

    async def test_translation_keeps_timing_and_retries_missing_lines(self) -> None:
        task = _task(CUES)
        llm = _llm("1|سلام به همه.\n3|یعنی سلاح.", "2|امروز یک کلمه یاد می‌گیریم.")
        quota, meter, cost = _billing()
        with (
            quota,
            meter as metered,
            cost,
            patch.object(subtitle_export, "call_openrouter", llm),
        ):
            export = await subtitle_export.export_subtitles(task, "fa")

        assert llm.await_count == 2
        assert export.content == (
            "1\n00:00:00,000 --> 00:00:01,500\nسلام به همه.\n\n"
            "2\n00:00:01,500 --> 00:00:04,000\nامروز یک کلمه یاد می‌گیریم.\n\n"
            "3\n00:00:04,000 --> 00:00:06,000\nیعنی سلاح.\n"
        )
        assert export.usage_amount == pytest.approx(1.0)
        metered.assert_awaited_once()
        assert metered.await_args.args[1] == pytest.approx(1.0)
        assert task.subtitle_exports == {"fa": export.content}
        task.save.assert_awaited_once()

    async def test_line_still_missing_keeps_its_original_text(self) -> None:
        llm = _llm("1|یک\n2|دو", "1|یک")
        quota, meter, cost = _billing()
        with quota, meter, cost, patch.object(subtitle_export, "call_openrouter", llm):
            export = await subtitle_export.export_subtitles(_task(CUES), "fa")

        assert "It means weapon." in export.content
        assert export.cue_count == 3

    async def test_repeat_request_is_served_from_the_task_without_billing(self) -> None:
        task = _task(CUES, subtitle_exports={"fa": "cached srt"})
        llm = _llm()
        quota, meter, cost = _billing()
        with (
            quota,
            meter as metered,
            cost,
            patch.object(subtitle_export, "call_openrouter", llm),
        ):
            export = await subtitle_export.export_subtitles(task, "fa")

        assert export.content == "cached srt"
        llm.assert_not_awaited()
        metered.assert_not_awaited()

    async def test_insufficient_quota_spends_nothing(self) -> None:
        llm = _llm()
        quota, meter, cost = _billing(quota=0.0)
        with (
            quota,
            meter,
            cost,
            patch.object(subtitle_export, "_estimate_preflight_cost", return_value=2),
            patch.object(subtitle_export, "call_openrouter", llm),
            pytest.raises(SubtitleExportError) as error,
        ):
            await subtitle_export.export_subtitles(_task(CUES), "fa")

        assert error.value.code == "insufficient_quota"
        llm.assert_not_awaited()

    async def test_model_failure_is_a_clean_error_and_not_billed(self) -> None:
        quota, meter, cost = _billing()
        failing = AsyncMock(side_effect=RuntimeError("all models failed"))
        with (
            quota,
            meter as metered,
            cost,
            patch.object(subtitle_export, "call_openrouter", failing),
            pytest.raises(SubtitleExportError) as error,
        ):
            await subtitle_export.export_subtitles(_task(CUES), "en")

        assert error.value.code == "translation_failed"
        metered.assert_not_awaited()

    @pytest.mark.parametrize(
        ("task", "language", "code"),
        [
            (_task(CUES), "xx", "unsupported_language"),
            (_task([]), None, "no_timestamps"),
            (_task(CUES, task_status=TaskStatusEnum.processing), None, "not_completed"),
        ],
    )
    async def test_refusals(
        self, task: object, language: str | None, code: str
    ) -> None:
        with pytest.raises(SubtitleExportError) as error:
            await subtitle_export.export_subtitles(task, language)

        assert error.value.code == code

    async def test_old_task_with_timestamped_text_still_exports(self) -> None:
        task = _task([], result="[00:00:01.000] سلام\n[00:00:02.000] خداحافظ")

        export = await subtitle_export.export_subtitles(task, None)

        assert export.cue_count == 2


@pytest.mark.unit
class TestRoute:
    def _client(self, user_id: str = "user-1") -> TestClient:
        app = FastAPI()
        from fastapi_mongo_base.core.exceptions import BaseHTTPException
        from fastapi_mongo_base.errors.handlers import base_http_exception_handler

        app.add_exception_handler(BaseHTTPException, base_http_exception_handler)
        app.include_router(subtitle_routes.router)
        app.dependency_overrides[subtitle_routes.auth] = lambda: SimpleNamespace(
            user_id=user_id, workspace_id="ws-1"
        )
        return TestClient(app)

    def _models(self, task: object | None):
        model = MagicMock()
        model.find_one = AsyncMock(return_value=task)
        return patch.dict(subtitle_routes._MODELS, {"youtube": model})

    def test_returns_the_file_for_the_owner(self) -> None:
        with self._models(_task(CUES)):
            response = self._client().post(
                "/subtitle-exports", json={"task_type": "youtube", "task_uid": "t1"}
            )

        assert response.status_code == 200
        body = response.json()
        assert body["language"] == "orig"
        assert body["cue_count"] == 3
        assert "-->" in body["content"]

    def test_other_users_task_looks_missing(self) -> None:
        with self._models(_task(CUES, user_id="someone-else")):
            response = self._client().post(
                "/subtitle-exports", json={"task_type": "youtube", "task_uid": "t1"}
            )

        assert response.status_code == 404

    @pytest.mark.parametrize(
        ("code", "status"),
        [
            ("unsupported_language", 400),
            ("insufficient_quota", 402),
            ("no_timestamps", 422),
            ("translation_failed", 502),
        ],
    )
    def test_errors_map_to_http_status(self, code: str, status: int) -> None:
        failing = patch.object(
            subtitle_routes.subtitle_export,
            "export_subtitles",
            AsyncMock(side_effect=SubtitleExportError(code)),
        )
        with self._models(_task(CUES)), failing:
            response = self._client().post(
                "/subtitle-exports",
                json={"task_type": "youtube", "task_uid": "t1", "language": "fa"},
            )

        assert response.status_code == status


@pytest.mark.unit
class TestLocalEngineTiming:
    """Free-tier (Shenava) results have word times or segments, not Soniox tokens."""

    def test_timed_words_become_cues(self) -> None:
        words = [
            {"word": "سلام", "start": 0.0, "end": 0.4},
            {"word": "دوستان", "start": 0.5, "end": 1.0},
            {"word": "امروز", "start": 3.0, "end": 3.5},
        ]

        assert subtitles.cues_from_words(words) == [
            SubtitleCue(0, 1000, "سلام دوستان"),
            SubtitleCue(3000, 3500, "امروز"),
        ]

    def test_a_task_with_only_segments_has_readable_cues(self) -> None:
        text = " ".join(["کلمه"] * 36)  # 179 characters over 19 seconds
        segment = {"start": 10.0, "end": 29.0, "speaker": 1, "text": text}

        cues = subtitle_export.task_cues(_task(segments=[segment]))

        assert " ".join(cue.text for cue in cues) == text
        assert cues[0].start_ms == 10_000
        assert cues[-1].end_ms == 29_000
        assert all(len(cue.text) <= 84 for cue in cues)
        assert all(cue.end_ms - cue.start_ms <= 6000 for cue in cues)

    def test_stored_cues_win_over_segments(self) -> None:
        segment = {"start": 0.0, "end": 1.0, "speaker": 1, "text": "other"}

        assert subtitle_export.task_cues(_task(CUES, segments=[segment])) == CUES

    def test_broken_word_times_never_fail_the_task(self) -> None:
        assert subtitles.cues_from_words([None]) == []
        assert subtitles.cues_from_words([{"word": "a", "start": float("nan")}]) == []
