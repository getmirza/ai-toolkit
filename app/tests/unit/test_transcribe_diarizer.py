"""Our own diarizer: turns from the sidecar, and words getting their speakers."""

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from io import BytesIO
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from pytest_httpx import HTTPXMock

from apps.transcribe import diarizer, free_engine, services, speakers
from apps.transcribe.models import TranscribeTask
from apps.transcribe.speakers import Turn

pytestmark = pytest.mark.unit

TWO_SPEAKERS = [Turn(0, 2000, 1), Turn(2000, 5000, 2)]


def _tok(text: str, start: int, end: int, speaker: str | None = "1"):
    return SimpleNamespace(text=text, start_ms=start, end_ms=end, speaker=speaker)


@pytest.fixture
def diarizer_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(diarizer.Settings, "diarizer_base_url", "http://diar")
    diarizer._running.clear()
    diarizer._in_line.clear()
    diarizer._limits.clear()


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

    async def test_rejected_audio_is_a_warning_not_an_error(
        self,
        diarizer_on: None,
        httpx_mock: HTTPXMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A 400 means this file cannot be read (empty or undecodable)."""
        httpx_mock.add_response(
            url="http://diar/diarize", status_code=400, json={"detail": "empty file"}
        )

        with caplog.at_level(logging.WARNING):
            assert await diarizer.diarize(b"OGG", limit_seconds=5) is None

        records = [r for r in caplog.records if "diarizer" in r.getMessage()]
        assert records
        assert {r.levelno for r in records} == {logging.WARNING}
        assert "empty file" in records[0].getMessage()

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

    async def test_a_file_waiting_behind_another_still_gets_its_speakers(
        self, diarizer_on: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 2026-11-01: three long files came together; the sidecar does one at
        # a time, so the third finished 2 s after its own time limit and its
        # speakers were thrown away. Time in line must count too.
        monkeypatch.setattr(diarizer.Settings, "diarizer_wait_base_seconds", 0.3)
        monkeypatch.setattr(diarizer.Settings, "diarizer_wait_per_audio_second", 0.002)
        one_at_a_time = asyncio.Lock()

        async def sidecar(_: bytes, *, limit_seconds: float) -> list[Turn] | None:
            async def work() -> list[Turn]:
                async with one_at_a_time:
                    await asyncio.sleep(0.6)  # each file: 0.6 s of work
                return TWO_SPEAKERS

            try:
                return await asyncio.wait_for(work(), limit_seconds)
            except TimeoutError:
                return None

        first, second = _task(300), _task(300)  # own limit 0.3 + 0.6 = 0.9 s
        second.uid = "t2"
        with patch.object(diarizer, "diarize", sidecar):
            diarizer.start(first)
            diarizer.start(second)  # done at 1.2 s, after 0.6 s in line
            got = await asyncio.gather(
                diarizer.turns_for(first), diarizer.turns_for(second)
            )

        assert got == [TWO_SPEAKERS, TWO_SPEAKERS]
        assert not diarizer._in_line  # nobody is left in line

    async def test_short_audio_is_not_diarized(self, diarizer_on: None) -> None:
        with patch.object(diarizer, "diarize", AsyncMock()) as call:
            diarizer.start(_task(30))
            assert await diarizer.turns_for(_task(30)) is None

        call.assert_not_awaited()


class TestSonioxSpeakers:
    TOKENS = SimpleNamespace(
        tokens=[_tok("الو.", 0, 1500, "1"), _tok(" سلام.", 2500, 3500, "1")]
    )

    async def test_a_finished_diarizer_goes_out_with_the_text(
        self, diarizer_on: None
    ) -> None:
        task = _task()
        with patch.object(diarizer, "diarize", AsyncMock(return_value=TWO_SPEAKERS)):
            diarizer.start(task)
            await asyncio.sleep(0)  # let the early run finish
            info, later = services._soniox_speaker_info(task, self.TOKENS)

        assert later is None
        assert info is not None
        assert info.diarization.engine == diarizer.ENGINE
        assert info.diarization.num_speakers == 2

    def test_a_running_diarizer_does_not_hold_the_text(self, diarizer_on: None) -> None:
        info, later = services._soniox_speaker_info(_task(), self.TOKENS)

        assert info is not None
        assert info.diarization.status == "pending"
        assert info.diarization.engine.startswith("soniox:")
        assert later is not None
        final = later(TWO_SPEAKERS)
        assert final is not None
        assert final.diarization.status == "done"
        assert final.diarization.num_speakers == 2

    def test_soniox_labels_stay_when_the_diarizer_fails(
        self, diarizer_on: None
    ) -> None:
        _, later = services._soniox_speaker_info(_task(), self.TOKENS)

        assert later is not None
        final = later(None)
        assert final is not None
        assert final.diarization.engine.startswith("soniox:")
        assert final.diarization.reason == "diarizer_unavailable"
        assert final.diarization.status == "done"

    def test_short_audio_has_nothing_to_wait_for(self, diarizer_on: None) -> None:
        info, later = services._soniox_speaker_info(_task(30), self.TOKENS)

        assert later is None
        assert info is not None
        assert info.diarization.status == "skipped"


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

    def test_shenava_text_goes_out_before_the_speakers(self, diarizer_on: None) -> None:
        info, later = services.sidecar_speakers(
            _task(), TestSidecarSpeakers.WORDS, audio_seconds=600, engine="shenava"
        )

        assert info is not None
        assert info.diarization.status == "pending"
        assert {s.speaker for s in info.segments} == {1}
        assert later is not None
        final = later(TWO_SPEAKERS)
        assert final is not None
        assert [s.speaker for s in final.segments] == [1, 2]
        failed = later(None)
        assert failed is not None
        assert failed.diarization.status == "failed"


async def test_start_never_raises(diarizer_on: None) -> None:
    broken = MagicMock(uid="t9")
    type(broken).audio_duration = property(lambda _: 1 / 0)

    diarizer.start(broken)  # logged, not raised

    assert "t9" not in diarizer._running


class TestFollowUp:
    """Final speakers reach the database later, without a second webhook."""

    @pytest.fixture(autouse=True)
    def no_webhooks(self, monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
        emit = AsyncMock()
        monkeypatch.setattr(TranscribeTask, "emit_signals", emit)
        return emit

    async def _saved(
        self, status: str, engine: str = "shenava", **extra: object
    ) -> TranscribeTask:
        task = await TranscribeTask.create_item({
            "tenant_id": "tenant",
            "user_id": str(uuid4()),
            "file_url": f"https://media.test/{uuid4()}.ogg",
            **extra,
        })
        pending = speakers.build(
            [speakers.Segment(start=0, end=3, speaker=1, text="الو سلام")],
            audio_seconds=600,
            engine=engine,
            pending=status == "pending",
        )
        assert pending is not None
        task.segments, task.speakers = pending.segments, pending.speakers
        task.diarization = pending.diarization
        await task.save()
        return task

    async def test_final_speakers_replace_pending_ones(
        self, db: None, diarizer_on: None, no_webhooks: AsyncMock
    ) -> None:
        task = await self._saved("pending")
        waiter = await self._saved("pending", cache_source_uid=task.uid)
        _, later = services.sidecar_speakers(
            task, TestSidecarSpeakers.WORDS, audio_seconds=600, engine="shenava"
        )
        with patch.object(diarizer, "turns_for", AsyncMock(return_value=TWO_SPEAKERS)):
            diarizer.follow_up(task, later)
            await asyncio.gather(*diarizer._follow_ups)

        for uid in (task.uid, waiter.uid):
            saved = await TranscribeTask.get_by_uid(uid)
            assert saved is not None
            assert saved.diarization is not None
            assert saved.diarization.status == "done"
            assert saved.diarization.num_speakers == 2
            assert [s.speaker for s in saved.segments or []] == [1, 2]
        no_webhooks.assert_not_awaited()

    async def test_a_row_that_is_not_pending_is_left_alone(
        self, db: None, diarizer_on: None
    ) -> None:
        task = await self._saved("done")
        final = services.sidecar_speaker_info(
            TestSidecarSpeakers.WORDS, TWO_SPEAKERS, audio_seconds=600, engine="x"
        )
        assert final is not None

        await diarizer.store(task.uid, final)

        saved = await TranscribeTask.get_by_uid(task.uid)
        assert saved is not None
        assert saved.diarization is not None
        assert saved.diarization.num_speakers == 1

    async def test_a_failing_follow_up_is_logged_not_raised(
        self, diarizer_on: None
    ) -> None:
        with patch.object(diarizer, "turns_for", AsyncMock(side_effect=RuntimeError)):
            diarizer.follow_up(_task(), lambda _: None)
            await asyncio.gather(*diarizer._follow_ups)

        diarizer.follow_up(_task(), None)  # nothing to finish: no task
        assert not diarizer._follow_ups

    async def test_pending_left_by_a_restart_is_settled_after_two_hours(
        self, db: None
    ) -> None:
        soniox = await self._saved("pending", engine="soniox:stt-async-v5")
        shenava = await self._saved("pending")
        later = datetime.now(UTC) + timedelta(hours=3)

        assert await diarizer.settle_abandoned() == 0  # still fresh
        assert await diarizer.settle_abandoned(later) >= 2

        by_soniox = await TranscribeTask.get_by_uid(soniox.uid)
        by_shenava = await TranscribeTask.get_by_uid(shenava.uid)
        assert by_soniox is not None and by_soniox.diarization is not None
        assert by_shenava is not None and by_shenava.diarization is not None
        assert by_soniox.diarization.status == "done"
        assert by_soniox.diarization.reason == "diarizer_unavailable"
        assert by_shenava.diarization.status == "failed"


def test_a_long_queue_never_outlasts_the_abandon_window(
    diarizer_on: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Two 5-hour files ahead of another 5-hour file (review of PR #89).
    monkeypatch.setattr(diarizer, "_in_line", {"a": 18_000.0, "b": 18_000.0})

    limit = diarizer._limit_for(_task(18_000))

    assert limit < diarizer.ABANDONED_AFTER_SECONDS
