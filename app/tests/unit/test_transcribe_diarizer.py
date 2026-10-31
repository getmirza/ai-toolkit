"""Our own diarizer: turns from the sidecar, and words getting their speakers."""

import asyncio
from io import BytesIO
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pytest_httpx import HTTPXMock

from apps.transcribe import diarizer, free_engine, services, speakers
from apps.transcribe.speakers import Turn

pytestmark = pytest.mark.unit

TWO_SPEAKERS = [Turn(0, 2000, 1), Turn(2000, 5000, 2)]


def _tok(text: str, start: int, end: int, speaker: str | None = "1"):
    return SimpleNamespace(text=text, start_ms=start, end_ms=end, speaker=speaker)


@pytest.fixture
def diarizer_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(diarizer.Settings, "diarizer_base_url", "http://diar")
    diarizer._running.clear()


class TestApplyTurns:
    def test_each_word_takes_the_turn_it_overlaps_most(self) -> None:
        words = speakers.words_from_sidecar([
            {"word": "سلام", "start": 0.2, "end": 0.8},
            {"word": "خوبی", "start": 1.8, "end": 2.6},  # mostly in turn 2
            {"word": "بله", "start": 3.0, "end": 3.4},
        ])

        out = speakers.apply_turns(words, TWO_SPEAKERS)

        assert [w.speaker for w in out] == ["1", "2", "2"]

    def test_a_word_in_a_gap_takes_the_nearest_turn(self) -> None:
        turns = [Turn(0, 1000, 1), Turn(5000, 6000, 2)]
        words = speakers.words_from_sidecar([{"word": "آه", "start": 4.5, "end": 4.7}])

        assert speakers.apply_turns(words, turns)[0].speaker == "2"

    def test_a_word_is_never_split_between_speakers(self) -> None:
        # Soniox pieces: " سل" + "ام" is one word that crosses the turn edge.
        words = list(speakers._words([_tok(" سل", 1800, 1990), _tok("ام", 1990, 2400)]))

        out = speakers.apply_turns(words, TWO_SPEAKERS)

        assert [w.speaker for w in out] == ["1", "1"]

    def test_turns_override_soniox_labels(self) -> None:
        # Soniox heard one voice; our diarizer heard two.
        tokens = [_tok("الو.", 0, 1500, "1"), _tok(" سلام.", 2500, 3500, "1")]

        segments = speakers.segments_from_tokens(tokens, turns=TWO_SPEAKERS)

        assert [(s.speaker, s.text) for s in segments] == [(1, "الو."), (2, "سلام.")]


class TestBuildStatuses:
    SEGMENTS: ClassVar[list[speakers.Segment]] = [
        speakers.Segment(start=0, end=200, speaker=2, text="x")
    ]

    def test_failed_keeps_times_but_drops_speakers(self) -> None:
        info = speakers.build(
            self.SEGMENTS,
            audio_seconds=200,
            engine="shenava",
            failed_reason="diarizer_unavailable",
        )

        assert info is not None
        assert info.diarization.status == "failed"
        assert info.diarization.reason == "diarizer_unavailable"
        assert info.segments[0].speaker == 1

    def test_a_note_keeps_status_done(self) -> None:
        info = speakers.build(
            self.SEGMENTS,
            audio_seconds=200,
            engine="soniox:v5",
            note="diarizer_unavailable",
        )

        assert info is not None
        assert (info.diarization.status, info.diarization.reason) == (
            "done",
            "diarizer_unavailable",
        )
        assert info.segments[0].speaker == 2


class TestDiarizeCall:
    async def test_turns_are_read_from_the_sidecar(
        self, diarizer_on: None, httpx_mock: HTTPXMock
    ) -> None:
        httpx_mock.add_response(
            url="http://diar/diarize",
            json={
                "turns": [{"start": 0.0, "end": 2.5, "speaker": 1}],
                "num_speakers": 1,
            },
        )

        assert await diarizer.diarize(b"OGG", limit_seconds=5) == [Turn(0, 2500, 1)]

    async def test_any_error_is_none(
        self, diarizer_on: None, httpx_mock: HTTPXMock
    ) -> None:
        httpx_mock.add_response(url="http://diar/diarize", status_code=503)

        assert await diarizer.diarize(b"OGG", limit_seconds=5) is None

    def test_off_without_a_url_and_for_short_audio(self, diarizer_on: None) -> None:
        assert diarizer.wanted(600)
        assert diarizer.wanted(0)  # unknown length: try
        assert not diarizer.wanted(30)
        with patch.object(diarizer.Settings, "diarizer_base_url", None):
            assert not diarizer.wanted(600)


def _task(seconds: float = 600.0) -> MagicMock:
    task = MagicMock(uid="t1", audio_duration=seconds)
    task.file_content = AsyncMock(return_value=BytesIO(b"OGG"))
    return task


class TestTurnsFor:
    async def test_the_early_run_is_used(self, diarizer_on: None) -> None:
        task = _task()
        with patch.object(
            diarizer, "diarize", AsyncMock(return_value=TWO_SPEAKERS)
        ) as call:
            diarizer.start(task)
            assert await diarizer.turns_for(task) == TWO_SPEAKERS

        call.assert_awaited_once()  # not run a second time
        assert "t1" not in diarizer._running

    async def test_without_an_early_run_it_runs_now(self, diarizer_on: None) -> None:
        with patch.object(diarizer, "diarize", AsyncMock(return_value=TWO_SPEAKERS)):
            assert await diarizer.turns_for(_task()) == TWO_SPEAKERS

    async def test_too_slow_is_none(
        self, diarizer_on: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(diarizer.Settings, "diarizer_wait_base_seconds", 0.05)
        monkeypatch.setattr(diarizer.Settings, "diarizer_wait_per_audio_second", 0.0)

        async def slow(*_: object, **__: object) -> list[Turn]:
            await asyncio.sleep(5)
            return TWO_SPEAKERS

        with patch.object(diarizer, "diarize", slow):
            assert await diarizer.turns_for(_task()) is None

    async def test_short_audio_is_not_diarized(self, diarizer_on: None) -> None:
        with patch.object(diarizer, "diarize", AsyncMock()) as call:
            diarizer.start(_task(30))
            assert await diarizer.turns_for(_task(30)) is None

        call.assert_not_awaited()


class TestSonioxSpeakers:
    TOKENS = SimpleNamespace(
        tokens=[_tok("الو.", 0, 1500, "1"), _tok(" سلام.", 2500, 3500, "1")]
    )

    async def test_our_turns_win(self, diarizer_on: None) -> None:
        with patch.object(diarizer, "turns_for", AsyncMock(return_value=TWO_SPEAKERS)):
            info = await services._soniox_speaker_info(_task(), self.TOKENS)

        assert info is not None
        assert info.diarization.engine == diarizer.ENGINE
        assert info.diarization.num_speakers == 2

    async def test_soniox_labels_when_the_diarizer_is_down(
        self, diarizer_on: None
    ) -> None:
        with patch.object(diarizer, "turns_for", AsyncMock(return_value=None)):
            info = await services._soniox_speaker_info(_task(), self.TOKENS)

        assert info is not None
        assert info.diarization.engine.startswith("soniox:")
        assert info.diarization.reason == "diarizer_unavailable"
        assert info.diarization.status == "done"


class TestSidecarSpeakers:
    WORDS: ClassVar[list[dict]] = [
        {"word": "الو", "start": 0.1, "end": 1.0},
        {"word": "سلام", "start": 2.5, "end": 3.0},
    ]

    def test_with_turns(self) -> None:
        info = services.sidecar_speaker_info(
            self.WORDS, TWO_SPEAKERS, audio_seconds=600, engine="shenava"
        )

        assert info is not None
        assert [s.speaker for s in info.segments] == [1, 2]
        assert info.diarization.engine == diarizer.ENGINE

    def test_long_audio_without_turns_is_failed(self) -> None:
        info = services.sidecar_speaker_info(
            self.WORDS, None, audio_seconds=600, engine="shenava"
        )

        assert info is not None
        assert info.diarization.status == "failed"
        assert {s.speaker for s in info.segments} == {1}

    def test_short_audio_is_skipped(self) -> None:
        info = services.sidecar_speaker_info(
            self.WORDS, None, audio_seconds=20, engine="shenava"
        )

        assert info is not None
        assert info.diarization.status == "skipped"

    def test_no_words_no_speakers(self) -> None:
        assert (
            services.sidecar_speaker_info([], None, audio_seconds=600, engine="x")
            is None
        )


class TestShenavaWithWords:
    async def test_words_are_requested_and_read(self, httpx_mock: HTTPXMock) -> None:
        httpx_mock.add_response(
            url="http://stt/audio/transcriptions",
            json={
                "text": "سلام",
                "duration": 1.5,
                "words": [{"word": "سلام", "start": 0.1, "end": 0.6}],
            },
        )
        engine = free_engine.SidecarAsrEngine("http://stt", model="m")

        text, duration, words = await engine.transcribe_with_words(b"OGG")

        assert (text, duration, words[0]["word"]) == ("سلام", 1.5, "سلام")
        assert b"timestamp_granularities[]" in httpx_mock.get_request().content

    async def test_an_old_sidecar_without_words_still_works(
        self, httpx_mock: HTTPXMock
    ) -> None:
        httpx_mock.add_response(
            url="http://stt/audio/transcriptions",
            json={"text": "سلام", "duration": 1.5},
        )
        engine = free_engine.SidecarAsrEngine("http://stt", model="m")

        assert await engine.transcribe_with_words(b"OGG") == ("سلام", 1.5, [])

    async def test_shenava_and_diarizer_run_together(self, diarizer_on: None) -> None:
        engine = MagicMock()
        engine.transcribe_with_words = AsyncMock(return_value=("متن", 600.0, []))
        with patch.object(diarizer, "diarize", AsyncMock(return_value=TWO_SPEAKERS)):
            result = await free_engine.transcribe_and_diarize(
                engine, b"OGG", audio_seconds=600
            )

        assert result == ("متن", 600.0, [], TWO_SPEAKERS)


async def test_start_never_raises(diarizer_on: None) -> None:
    broken = MagicMock(uid="t9")
    type(broken).audio_duration = property(lambda _: 1 / 0)

    diarizer.start(broken)  # logged, not raised

    assert "t9" not in diarizer._running
