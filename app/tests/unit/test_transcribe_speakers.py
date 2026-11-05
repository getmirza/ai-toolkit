"""Speaker segments from Soniox tokens, and how a finished task stores them."""

from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.transcribe import services, speakers
from apps.transcribe.models import TranscribeTask
from apps.transcribe.speakers import Segment, segments_from_tokens

pytestmark = pytest.mark.unit


def _tok(text: str, start: int, end: int, speaker: str | None = "1", **extra: object):
    return SimpleNamespace(
        text=text, start_ms=start, end_ms=end, speaker=speaker, **extra
    )


class TestSegmentsFromTokens:
    def test_a_new_speaker_starts_a_new_segment(self) -> None:
        tokens = [
            _tok("سلام", 0, 400, "1"),
            _tok(" آقای", 450, 700, "1"),
            _tok(" منیری", 700, 1100, "1"),
            _tok(" سلام", 1200, 1500, "2"),
            _tok(" عرض", 1500, 1800, "2"),
            _tok(" شد", 1800, 2000, "2"),
        ]

        assert segments_from_tokens(tokens) == [
            Segment(start=0.0, end=1.1, speaker=1, text="سلام آقای منیری"),
            Segment(start=1.2, end=2.0, speaker=2, text="سلام عرض شد"),
        ]

    def test_speakers_are_numbered_by_first_appearance(self) -> None:
        # Soniox may call the first voice "3"; clients always see 1, 2, ...
        tokens = [
            _tok("الو", 0, 300, "3"),
            _tok(" بله", 400, 700, "1"),
            _tok(" خب", 800, 900, "3"),
        ]

        assert [s.speaker for s in segments_from_tokens(tokens)] == [1, 2, 1]

    def test_a_word_without_a_speaker_keeps_the_current_one(self) -> None:
        tokens = [_tok("یک", 0, 300, "2"), _tok(" دو", 300, 600, None)]

        assert segments_from_tokens(tokens) == [
            Segment(start=0.0, end=0.6, speaker=1, text="یک دو")
        ]

    def test_sentence_end_and_long_pause_split_one_speaker(self) -> None:
        tokens = [
            _tok("اول.", 0, 500),
            _tok(" دوم", 600, 900),
            _tok(" سوم", 3000, 3300),  # 2.1 s pause
        ]

        assert [s.text for s in segments_from_tokens(tokens)] == ["اول.", "دوم", "سوم"]

    def test_long_speech_is_split_between_words_at_twenty_seconds(self) -> None:
        tokens = [_tok(f" w{i}", i * 900, i * 900 + 800) for i in range(60)]

        segments = segments_from_tokens(tokens)

        assert len(segments) > 1
        assert all(s.end - s.start <= 20.0 for s in segments)
        expected = " ".join(f"w{i}" for i in range(60))
        assert " ".join(s.text for s in segments) == expected

    def test_markers_and_translations_are_skipped(self) -> None:
        tokens = [
            _tok("<end>", 0, 0),
            _tok("سلام", 0, 300),
            _tok(" hello", 300, 600, translation_status="translation"),
        ]

        assert [s.text for s in segments_from_tokens(tokens)] == ["سلام"]

    def test_offset_moves_a_chunk_to_its_place_in_the_file(self) -> None:
        segment = segments_from_tokens([_tok("سلام", 100, 400)], offset_ms=60_000)[0]

        assert (segment.start, segment.end) == (60.1, 60.4)

    def test_punctuation_after_a_pause_joins_the_text_before_it(self) -> None:
        # Real Soniox output: "پاراگراف اول", a 1 s pause, then "." alone.
        tokens = [
            _tok("پاراگراف", 3810, 4200, "2"),
            _tok(" اول", 4200, 4530, "2"),
            _tok(".", 5550, 5610, "2"),
            _tok(" سلام", 5700, 6000, "1"),
        ]

        assert [(s.speaker, s.text) for s in segments_from_tokens(tokens)] == [
            (1, "پاراگراف اول."),
            (2, "سلام"),
        ]

    def test_no_tokens_gives_no_segments(self) -> None:
        assert segments_from_tokens([]) == []


class TestBuild:
    SEGMENTS: ClassVar[list[Segment]] = [
        Segment(start=0.0, end=40.0, speaker=1, text="الف"),
        Segment(start=40.0, end=100.0, speaker=2, text="ب"),
        Segment(start=100.0, end=130.0, speaker=1, text="ج"),
    ]

    def test_long_audio_keeps_speakers(self) -> None:
        info = speakers.build(self.SEGMENTS, audio_seconds=130, engine="soniox:v5")

        assert info is not None
        assert [s.speaker for s in info.segments] == [1, 2, 1]
        assert [(s.id, s.label, s.seconds) for s in info.speakers] == [
            (1, "گویندهٔ ۱", 70.0),
            (2, "گویندهٔ ۲", 60.0),
        ]
        assert info.diarization.model_dump() == {
            "status": "done",
            "engine": "soniox:v5",
            "num_speakers": 2,
            "reason": None,
        }

    def test_short_audio_is_one_speaker(self) -> None:
        info = speakers.build(self.SEGMENTS, audio_seconds=119, engine="soniox:v5")

        assert info is not None
        assert {s.speaker for s in info.segments} == {1}
        assert info.diarization.status == "skipped"
        assert info.diarization.reason == "short_audio"
        assert info.diarization.num_speakers == 1
        # Times and text are kept; only the speaker numbers are dropped.
        assert [s.text for s in info.segments] == ["الف", "ب", "ج"]

    def test_a_skip_reason_wins_over_length(self) -> None:
        info = speakers.build(
            self.SEGMENTS, audio_seconds=3600, engine="soniox:v5", skip_reason="chunked"
        )

        assert info is not None
        assert info.diarization.reason == "chunked"
        assert {s.speaker for s in info.segments} == {1}

    def test_nothing_to_store_without_segments(self) -> None:
        assert speakers.build([], audio_seconds=600, engine="soniox:v5") is None


class TestSafeHelpers:
    def test_bad_tokens_never_fail_the_task(self) -> None:
        assert services._safe_segments(SimpleNamespace(tokens=5)) == []
        assert services._safe_segments(SimpleNamespace()) == []

    def test_bad_duration_never_fails_the_task(self) -> None:
        segments = [Segment(start=0, end=1, speaker=1, text="x")]

        assert services._safe_speaker_info(segments, audio_seconds="?") is None  # type: ignore[arg-type]

    def test_engine_names_the_configured_model(self) -> None:
        segments = [Segment(start=0, end=1, speaker=1, text="x")]
        with patch.object(services.Settings, "soniox_async_model", "stt-async-v5"):
            info = services._safe_speaker_info(segments, audio_seconds=10)

        assert info is not None
        assert info.diarization.engine == "soniox:stt-async-v5"


class TestSaveResult:
    async def test_speaker_fields_are_written_with_the_result(self) -> None:
        task = MagicMock()
        task.update_and_emit = AsyncMock()
        info = speakers.build(
            [Segment(start=0, end=200, speaker=1, text="متن")],
            audio_seconds=200,
            engine="soniox:v5",
        )

        await services.save_result(task, "متن", speaker_info=info)

        assert task.segments == info.segments
        assert task.speakers == info.speakers
        assert task.diarization == info.diarization

    async def test_an_engine_without_word_times_leaves_them_empty(self) -> None:
        task = MagicMock()
        task.update_and_emit = AsyncMock()
        task.segments = ["stale"]

        await services.save_result(task, "متن")

        assert task.segments is None
        assert task.speakers is None
        assert task.diarization is None


class TestWebhook:
    async def test_soniox_tokens_become_segments_on_the_task(self, monkeypatch) -> None:
        from soniox.types import TranscriptionJobStatus

        from apps.transcribe import hedge

        monkeypatch.setattr(hedge, "claim", AsyncMock(return_value=True))
        task = MagicMock()
        task.uid = "task_1"
        task.transcription_job_id = "job_1"
        task.task_status = TaskStatusEnum.processing
        task.audio_duration = 300.0
        task.update_and_emit = AsyncMock()
        client = MagicMock()
        client.get_transcription_job_async = AsyncMock(
            return_value=SimpleNamespace(audio_duration_ms=300_000)
        )
        client.get_transcription_result_async = AsyncMock(
            return_value=SimpleNamespace(
                text="سلام. سلام عرض شد.",
                tokens=[
                    _tok("سلام.", 0, 500, "1"),
                    _tok(" سلام", 900, 1200, "2"),
                    _tok(" عرض", 1200, 1500, "2"),
                    _tok(" شد.", 1500, 1800, "2"),
                ],
            )
        )
        webhook = SimpleNamespace(id="job_1", status=TranscriptionJobStatus.COMPLETED)

        with (
            patch.object(services, "get_soniox_client", return_value=client),
            patch.object(services.finance, "meter_cost", new_callable=AsyncMock),
            patch.object(services.conditions, "get_conditions") as get_conditions,
        ):
            get_conditions.return_value.release_condition = AsyncMock()
            await services.process_transcription_webhook(task, webhook)

        assert [(s.speaker, s.text) for s in task.segments] == [
            (1, "سلام."),
            (2, "سلام عرض شد."),
        ]
        assert task.diarization.status == "done"
        assert task.diarization.num_speakers == 2


def test_segments_stay_out_of_webhooks() -> None:
    task = TranscribeTask.model_construct()

    assert "segments" in task.webhook_exclude_fields
    # The small summary fields still reach the bot.
    assert "speakers" not in task.webhook_exclude_fields
    assert "diarization" not in task.webhook_exclude_fields
