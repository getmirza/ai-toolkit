"""
A meeting's file task is finished from its live text (compose_run.py).

Owner decision 2026-11-15: after Stop the whole recording is not sent to the
file provider again; only what the live links missed is. Any doubt or error
ends in today's full transcription. The user pays what he pays today.

The recording here is a real 150 s WAV (ffmpeg cuts it for real); Soniox and
saas are fakes.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import wave
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from io import BytesIO
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from soniox.types import TranscriptionJobStatus

from apps.transcribe import (
    compose,
    compose_run,
    diarizer,
    live_timeline,
    reconciler,
    services,
)
from apps.transcribe.models import TranscribeTask
from apps.transcribe.speakers import Turn
from utils import content_cache
from utils.billing import attempts, finance

from . import test_billing_attempts
from .test_billing_attempts import PER_SECOND, FakeSaas, batch_charge, live_charge

# The fake saas of the attempt tests, as a fixture of this module too.
saas = test_billing_attempts.saas

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed"),
]

DURATION_MS = 150_000
URL = "https://media.test/f/meeting.ogg"


def _recording() -> bytes:
    buf = BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(bytes(DURATION_MS * 32))
    return buf.getvalue()


RECORDING = _recording()


@pytest.fixture(autouse=True)
def _setup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TranscribeTask, "emit_signals", AsyncMock())
    monkeypatch.setattr(compose.Settings, "compose_mode", "on")
    monkeypatch.setattr(compose.Settings, "compose_link_wait_seconds", 0.0)
    monkeypatch.setattr(logging.getLogger(compose_run.__name__), "disabled", False)


class FakeSoniox:
    """The Soniox file API: one job for the gap recording."""

    def __init__(self, tokens: list[tuple[str, int, int]]) -> None:
        self.tokens = tokens
        self.uploads: list[float] = []  # seconds of each uploaded recording
        self.fail_upload = False
        self.transcribe_url_async = AsyncMock()
        self.delete_file_async = AsyncMock()

    async def transcribe_file_async(self, path: str, config: object) -> Any:
        if self.fail_upload:
            raise RuntimeError
        assert getattr(config, "webhook_url", None) is None
        with wave.open(path, "rb") as wav:
            self.uploads.append(wav.getnframes() / wav.getframerate())
        return SimpleNamespace(id="gap-job", file_id="gap-file")

    async def get_transcription_job_async(self, job_id: str) -> Any:
        return SimpleNamespace(
            id=job_id, status=TranscriptionJobStatus.COMPLETED, error_message=None
        )

    async def get_transcription_result_async(self, job_id: str) -> Any:
        return SimpleNamespace(
            tokens=[
                SimpleNamespace(text=text, start_ms=start, end_ms=end)
                for text, start, end in self.tokens
            ]
        )


# What Soniox hears in the gap recording (the file from 57.5 s to 66.5 s).
GAP_TOKENS = [
    (" two", 500, 900),  # the live text has it: dropped
    (" three", 2000, 2400),
    (" four", 6000, 6400),
    (" five", 8000, 8400),  # the live text has it: dropped
]


@pytest.fixture
def soniox(monkeypatch: pytest.MonkeyPatch) -> FakeSoniox:
    fake = FakeSoniox(GAP_TOKENS)
    monkeypatch.setattr(services, "get_soniox_client", lambda: fake)
    return fake


@pytest.fixture
def meter(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    usage = SimpleNamespace(amount=Decimal("3.0"), uid="usage-1")
    mock = AsyncMock(return_value=usage)
    monkeypatch.setattr(compose_run.finance, "meter_cost", mock)
    return mock


def words(*items: tuple[str, int, int]) -> list[SimpleNamespace]:
    return [SimpleNamespace(text=t, start_ms=s, end_ms=e) for t, s, e in items]


async def store_link(
    user_id: str,
    attempt_id: str,
    link_id: str,
    *,
    to_ms: float | None,
    clean: bool,
    said: list[SimpleNamespace],
) -> None:
    await live_timeline.save(
        user_id=user_id,
        attempt_id=attempt_id,
        link_id=link_id,
        session_id=uuid4().hex[:16],
        task_uid=None,
        span=None if to_ms is None else (0.0, to_ms),
        received_ms=to_ms,
        clean=clean,
        end_reason="client_end" if clean else "client_disconnected",
        providers=["soniox"],
        words=said,
    )


async def meeting(
    *, links: bool = True, **meta: object
) -> tuple[TranscribeTask, str, str]:
    """
    Make a 150 s recording with two live links.

    Link a was cut by the network at 60 s; link b ran from 65 s to the end.
    """
    user_id, attempt_id = f"user-{uuid4()}", f"att-{uuid4()}"
    if links:
        await store_link(
            user_id,
            attempt_id,
            "a",
            to_ms=60_000,
            clean=False,
            said=words(
                (" one", 1000, 1400), (" two", 58_000, 58_400), (" lo", 59_300, 59_800)
            ),
        )
        await store_link(
            user_id,
            attempt_id,
            "b",
            to_ms=85_000,
            clean=True,
            said=words((" five", 500, 900), (" six", 30_000, 30_400)),
        )
    task = await TranscribeTask.create_item({
        "tenant_id": "tenant",
        "user_id": user_id,
        "file_url": URL,
        "task_status": "processing",
        "meta_data": {
            "attempt_id": attempt_id,
            "compose": {
                "duration_ms": DURATION_MS,
                "links": [{"id": "a", "start_ms": 0}, {"id": "b", "start_ms": 65_000}],
            },
            **meta,
        },
    })
    task._file_content = BytesIO(RECORDING)
    return task, user_id, attempt_id


# --- the composed result ---------------------------------------------------------


async def test_only_the_gap_is_transcribed_and_the_text_is_whole(
    db: None, soniox: FakeSoniox, meter: AsyncMock, caplog: pytest.LogCaptureFixture
) -> None:
    task, _, attempt_id = await meeting()

    with caplog.at_level(logging.INFO):
        done = await compose_run.run(task)

    assert done is task
    saved = await TranscribeTask.find_one({"uid": task.uid})
    assert saved.task_status == "completed"
    assert saved.result == "one two three four five six"
    # One job, and it holds the 6 s gap with its padding, not the 150 s file.
    assert soniox.uploads == [pytest.approx(9.0, abs=0.05)]
    soniox.transcribe_url_async.assert_not_awaited()
    soniox.delete_file_async.assert_awaited_once_with("gap-file")
    assert saved.audio_duration_seconds == pytest.approx(150.0)
    assert saved.meta_data["compose_report"] == {
        "mode": "composed",
        "reason": None,
        "links_named": 2,
        "links": 2,
        "audio_seconds": 150.0,
        "coverage_pct": 96.0,
        "gap_seconds": 6.0,
        "gaps": 1,
    }
    assert [(s.start, s.text) for s in saved.segments] == [
        (1.0, "one"),
        (58.0, "two"),
        (59.5, "three"),
        (63.5, "four"),
        (65.5, "five"),
        (95.0, "six"),
    ]
    assert saved.subtitle_cues
    # One line for support, with the numbers and without the text.
    ours = [r.getMessage() for r in caplog.records if r.name.startswith("apps.")]
    line = next(message for message in ours if "transcribe.compose " in message)
    assert f"task={task.uid}" in line
    assert f"attempt={attempt_id}" in line
    assert "outcome=composed" in line
    assert "coverage_pct=96.0" in line
    assert "gap_seconds=6.0" in line
    assert not [m for m in ours for word in ("three", "four", "six") if word in m]


async def test_full_coverage_needs_no_provider_at_all(
    db: None, soniox: FakeSoniox, meter: AsyncMock
) -> None:
    user_id, attempt_id = f"user-{uuid4()}", f"att-{uuid4()}"
    await store_link(
        user_id,
        attempt_id,
        "only",
        to_ms=DURATION_MS,
        clean=True,
        said=words((" all", 1000, 1500), (" live", 149_000, 149_500)),
    )
    task = await TranscribeTask.create_item({
        "tenant_id": "tenant",
        "user_id": user_id,
        "file_url": URL,
        "task_status": "processing",
        "meta_data": {
            "attempt_id": attempt_id,
            "compose": {
                "duration_ms": DURATION_MS,
                "links": [{"id": "only", "start_ms": 0}],
            },
        },
    })
    task._file_content = BytesIO(RECORDING)

    assert await compose_run.run(task) is task

    assert task.result == "all live"
    assert soniox.uploads == []
    assert task.meta_data["compose_report"]["coverage_pct"] == pytest.approx(100.0)


async def test_speakers_come_from_our_diarizer_on_the_whole_file(
    db: None, soniox: FakeSoniox, meter: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    heard: list[int] = []

    async def diarize(audio: bytes, *, limit_seconds: float) -> list[Turn]:
        heard.append(len(audio))
        return [Turn(0, 64_000, 1), Turn(64_000, 150_000, 2)]

    monkeypatch.setattr(diarizer.Settings, "diarizer_base_url", "http://diarizer")
    monkeypatch.setattr(diarizer, "diarize", diarize)
    task, _, _ = await meeting()

    await compose_run.run(task)
    await asyncio.gather(*diarizer._follow_ups)

    saved = await TranscribeTask.find_one({"uid": task.uid})
    assert heard == [len(RECORDING)]  # the whole file, once
    assert saved.diarization.status == "done"
    assert saved.diarization.engine == diarizer.ENGINE
    assert {(s.text, s.speaker) for s in saved.segments} >= {
        ("one", 1),
        ("five", 2),
        ("six", 2),
    }


async def test_a_link_stored_a_little_late_is_waited_for(
    db: None, soniox: FakeSoniox, meter: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A dropped link is stored when its provider has finished, which can be
    # after the app sent the file.
    monkeypatch.setattr(compose.Settings, "compose_link_wait_seconds", 5.0)
    monkeypatch.setattr(compose_run, "LINK_POLL_SECONDS", 0.01)
    task, user_id, attempt_id = await meeting(links=False)

    async def late() -> None:
        await asyncio.sleep(0.03)
        await store_link(
            user_id,
            attempt_id,
            "a",
            to_ms=60_000,
            clean=True,
            said=words((" one", 1000, 1400)),
        )
        await store_link(
            user_id,
            attempt_id,
            "b",
            to_ms=85_000,
            clean=True,
            said=words((" six", 30_000, 30_400)),
        )

    later = asyncio.create_task(late())
    done = await compose_run.run(task)
    await later

    assert done is task
    assert task.meta_data["compose_report"]["links"] == 2


# --- doubt and errors: today's full transcription ---------------------------------


async def expect_full_pass(task: TranscribeTask, reason: str) -> None:
    assert await compose_run.run(task) is None
    assert task.task_status == "processing"
    assert task.result is None
    assert task.meta_data["compose_report"]["mode"] == "full"
    assert task.meta_data["compose_report"]["reason"] == reason


async def test_links_the_server_never_stored_mean_the_whole_file(
    db: None, soniox: FakeSoniox, meter: AsyncMock, caplog: pytest.LogCaptureFixture
) -> None:
    task, _, _ = await meeting(links=False)

    with caplog.at_level(logging.INFO):
        await expect_full_pass(task, "no_link")

    assert soniox.uploads == []
    meter.assert_not_awaited()
    assert "outcome=full_pass reason=no_link" in caplog.text


async def test_too_much_uncovered_means_the_whole_file(
    db: None, soniox: FakeSoniox, meter: AsyncMock
) -> None:
    # Only link a (60 of 150 s) reached the server.
    task, user_id, attempt_id = await meeting(links=False)
    await store_link(
        user_id,
        attempt_id,
        "a",
        to_ms=60_000,
        clean=False,
        said=words((" one", 1000, 1400)),
    )

    await expect_full_pass(task, "uncovered")

    assert task.meta_data["compose_report"]["coverage_pct"] == pytest.approx(39.3)
    assert soniox.uploads == []
    meter.assert_not_awaited()


async def test_a_link_on_the_backup_provider_is_not_covered(
    db: None, soniox: FakeSoniox, meter: AsyncMock
) -> None:
    # Speechmatics gives no word times: link b (85 of 150 s) counts as a gap.
    task, user_id, attempt_id = await meeting(links=False)
    await store_link(
        user_id,
        attempt_id,
        "a",
        to_ms=60_000,
        clean=True,
        said=words((" one", 1000, 1400)),
    )
    await store_link(user_id, attempt_id, "b", to_ms=None, clean=False, said=[])

    await expect_full_pass(task, "uncovered")


async def test_an_error_in_the_gap_job_means_the_whole_file(
    db: None, soniox: FakeSoniox, meter: AsyncMock
) -> None:
    task, _, _ = await meeting()
    soniox.fail_upload = True

    await expect_full_pass(task, "error")

    meter.assert_not_awaited()


async def test_a_compose_that_takes_too_long_means_the_whole_file(
    db: None, soniox: FakeSoniox, meter: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def never(job_id: str) -> None:
        await asyncio.sleep(3600)

    monkeypatch.setattr(services, "_wait_for_job_completion", never)
    monkeypatch.setattr(compose_run, "LIMIT_SECONDS", 1.0)
    task, _, _ = await meeting()

    await expect_full_pass(task, "timeout")

    soniox.delete_file_async.assert_awaited_once_with("gap-file")
    meter.assert_not_awaited()


async def test_a_file_that_is_not_the_reported_length_means_the_whole_file(
    db: None, soniox: FakeSoniox, meter: AsyncMock
) -> None:
    task, _, _ = await meeting()
    task.meta_data["compose"]["duration_ms"] = DURATION_MS + 5000

    await expect_full_pass(task, "length_mismatch")


async def test_the_same_link_stored_twice_means_the_whole_file(
    db: None, soniox: FakeSoniox, meter: AsyncMock
) -> None:
    task, user_id, attempt_id = await meeting()
    await store_link(
        user_id,
        attempt_id,
        "a",
        to_ms=10_000,
        clean=True,
        said=words((" again", 0, 100)),
    )

    await expect_full_pass(task, "duplicate_link")


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"compose": {}}, "bad_request"),
        ({"compose": {"duration_ms": "150000", "links": []}}, "bad_request"),
        ({"compose": {"duration_ms": 150_000, "links": []}}, "no_journal"),
        ({"compose": {"duration_ms": 150_000, "links": [{"id": "a"}]}}, "bad_request"),
        (
            {"compose": {"duration_ms": 150_000, "links": [{"id": "", "start_ms": 0}]}},
            "bad_request",
        ),
        ({"attempt_id": None}, "bad_request"),
    ],
)
async def test_a_request_that_cannot_be_read_means_the_whole_file(
    db: None, soniox: FakeSoniox, meter: AsyncMock, change: dict, reason: str
) -> None:
    task, _, _ = await meeting(**change)

    await expect_full_pass(task, reason)

    assert soniox.uploads == []


async def test_another_users_links_are_never_used(
    db: None, soniox: FakeSoniox, meter: AsyncMock
) -> None:
    task, _, attempt_id = await meeting()
    other = await TranscribeTask.create_item({
        "tenant_id": "tenant",
        "user_id": f"user-{uuid4()}",
        "file_url": URL,
        "task_status": "processing",
        "meta_data": {**task.meta_data, "attempt_id": attempt_id},
    })
    other._file_content = BytesIO(RECORDING)

    await expect_full_pass(other, "no_link")


# --- the normal file task ----------------------------------------------------------


def plain_task(**changes: object) -> MagicMock:
    task = MagicMock()
    task.uid = "task-1"
    task.user_id = "user-1"
    task.file_url = URL
    task.provider = "soniox"
    task.ask_before_free_fallback = False
    task.meta_data = {
        "attempt_id": "att-1",
        "compose": {"duration_ms": 1000, "links": [{"id": "a", "start_ms": 0}]},
    }
    task.update_and_emit = AsyncMock()
    for name, value in changes.items():
        setattr(task, name, value)
    return task


@pytest.fixture
def pipeline(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """``process_transcribe`` with funds, and its two ways to get the text."""
    full = AsyncMock(return_value="full pass")
    composed = AsyncMock(return_value="composed")
    monkeypatch.setattr(
        services, "_quota_for_transcription", AsyncMock(return_value=(100.0, 1.0))
    )
    monkeypatch.setattr(services, "_prepare_video_audio", AsyncMock())
    monkeypatch.setattr(services, "run_on_soniox", full)
    monkeypatch.setattr(compose_run, "run", composed)
    return SimpleNamespace(full=full, composed=composed)


async def test_an_old_app_gets_exactly_todays_full_transcription(
    pipeline: SimpleNamespace,
) -> None:
    task = plain_task(meta_data={"attempt_id": "att-1"})

    assert await services.process_transcribe(task) == "full pass"

    pipeline.composed.assert_not_awaited()
    pipeline.full.assert_awaited_once_with(task, sync=False)
    assert task.meta_data == {"attempt_id": "att-1"}


async def test_compose_is_not_run_while_it_is_off(
    pipeline: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compose.Settings, "compose_mode", "off")

    assert await services.process_transcribe(plain_task()) == "full pass"

    pipeline.composed.assert_not_awaited()


async def test_compose_can_be_on_for_one_account(
    pipeline: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compose.Settings, "compose_mode", "off")
    monkeypatch.setattr(compose.Settings, "compose_user_ids", ["user-1"])

    assert await services.process_transcribe(plain_task()) == "composed"
    assert await services.process_transcribe(plain_task(user_id="user-2")) == (
        "full pass"
    )

    pipeline.full.assert_awaited_once()


async def test_a_composed_task_does_not_start_a_full_transcription(
    pipeline: SimpleNamespace,
) -> None:
    assert await services.process_transcribe(plain_task()) == "composed"

    pipeline.full.assert_not_awaited()


async def test_a_doubt_runs_the_full_transcription_in_the_same_task(
    pipeline: SimpleNamespace,
) -> None:
    pipeline.composed.return_value = None
    task = plain_task()

    assert await services.process_transcribe(task) == "full pass"

    pipeline.composed.assert_awaited_once_with(task)
    pipeline.full.assert_awaited_once_with(task, sync=False)


async def test_a_task_without_funds_is_not_composed(
    pipeline: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        services, "_quota_for_transcription", AsyncMock(return_value=(0.0, 1.0))
    )
    monkeypatch.setattr(services, "_route_unfunded", AsyncMock(return_value="unfunded"))

    assert await services.process_transcribe(plain_task()) == "unfunded"

    pipeline.composed.assert_not_awaited()


# --- billing: what the user pays today ----------------------------------------------


async def test_the_user_is_charged_the_whole_recording_not_the_gap(
    db: None, soniox: FakeSoniox, meter: AsyncMock
) -> None:
    task, _, attempt_id = await meeting()

    await compose_run.run(task)

    meter.assert_awaited_once()
    assert meter.await_args.args[0] == task.user_id
    assert meter.await_args.args[1] == pytest.approx(
        finance.estimate_transcribe_cost(minutes=150 / 60, provider="soniox")
    )
    meta = meter.await_args.kwargs["meta_data"]
    assert meta["service"] == "transcribe"
    assert meta["task_uid"] == task.uid
    assert meta["attempt_id"] == attempt_id
    assert meta["audio_duration_ms"] == DURATION_MS
    assert task.usage_amount == pytest.approx(3.0)
    assert task.usage_id == "usage-1"


async def test_a_slow_lane_meeting_keeps_its_half_price(
    db: None, soniox: FakeSoniox, meter: AsyncMock
) -> None:
    task, _, _ = await meeting()
    task.lane = "batch"

    await compose_run.run(task)

    assert meter.await_args.args[1] == pytest.approx(
        finance.estimate_transcribe_cost(minutes=150 / 60, provider="soniox") / 2
    )


async def test_a_charge_that_fails_still_delivers_the_text(
    db: None, soniox: FakeSoniox, meter: AsyncMock
) -> None:
    meter.side_effect = RuntimeError("saas is down")
    task, _, _ = await meeting()

    assert await compose_run.run(task) is task

    assert task.result == "one two three four five six"


@pytest.mark.parametrize("composed", [True, False])
async def test_a_meeting_costs_the_same_composed_or_not(
    db: None,
    soniox: FakeSoniox,
    saas: FakeSaas,
    composed: bool,
) -> None:
    # Today: the live links add up (60 s + 85 s) and the 150 s file covers
    # them, so the recording costs 150 s once. Composed must cost the same.
    task, payer, attempt_id = await meeting()
    await live_charge(payer, attempt_id, 60, mode="segments")
    await live_charge(payer, attempt_id, 85, mode="segments")

    if composed:
        assert await compose_run.run(task) is task
    else:
        await batch_charge(payer, attempt_id, 150, task_uid=task.uid)

    assert saas.total(payer) == pytest.approx(150 * PER_SECOND)
    record = await attempts.find(payer, attempt_id)
    assert record["charged"] == pytest.approx(150 * PER_SECOND)
    # The gap job is ours: three parts (two links, one file), nothing else.
    assert len(record["parts"]) == 3
    assert len(saas.live(payer)) == 3


async def test_a_full_pass_of_the_same_task_after_its_compose_adds_no_charge(
    db: None,
    soniox: FakeSoniox,
    saas: FakeSaas,
) -> None:
    # The compose charge and a later full pass of the same task use one key.
    task, payer, attempt_id = await meeting()
    await compose_run.run(task)

    await batch_charge(payer, attempt_id, 150, task_uid=task.uid)

    assert saas.total(payer) == pytest.approx(150 * PER_SECOND)
    assert len(saas.live(payer)) == 1


async def test_retries_of_a_compose_file_stay_in_the_attempt_without_live_links(
    db: None,
    saas: FakeSaas,
) -> None:
    # Recorded offline (no live link): the app may still send the file again
    # after a lost task. Before, the third task was charged on its own.
    payer, attempt_id = f"user-{uuid4()}", f"att-{uuid4()}"
    meta = {"service": "transcribe", "provider": "soniox", "attempt_id": attempt_id}
    price = finance.estimate_transcribe_cost(minutes=1)

    for number in range(attempts.MAX_SEGMENT_BATCH_PARTS):
        await finance.meter_cost(
            payer, price, meta_data={**meta, "task_uid": f"t{number}", "compose": True}
        )

    assert saas.total(payer) == pytest.approx(price)


async def test_other_file_tasks_keep_their_two_parts(
    db: None,
    saas: FakeSaas,
) -> None:
    payer, attempt_id = f"user-{uuid4()}", f"att-{uuid4()}"

    for _ in range(3):
        await batch_charge(payer, attempt_id, 60)

    # As before: the third is not one dictation any more, so it is charged.
    assert saas.total(payer) == pytest.approx(2 * 60 * PER_SECOND)


def test_the_file_task_of_a_meeting_names_compose_in_its_charge() -> None:
    asked = SimpleNamespace(meta_data={"attempt_id": "a-1", "compose": {"links": []}})
    plain = SimpleNamespace(meta_data={"attempt_id": "a-1"})

    assert attempts.attempt_meta(asked) == {"attempt_id": "a-1", "compose": True}
    assert attempts.attempt_meta(plain) == {"attempt_id": "a-1"}
    assert attempts.attempt_meta(SimpleNamespace(meta_data={"compose": {}})) == {}


# --- the content cache ---------------------------------------------------------------


@pytest.fixture
def owner() -> dict[str, str]:
    return {"tenant_id": "tenant", "user_id": str(uuid4()), "workspace_id": "ws"}


COMPOSE_META = {"attempt_id": "att-1", "compose": {"duration_ms": 1, "links": []}}


async def test_a_compose_task_never_takes_another_tasks_text(
    db: None, owner: dict[str, str]
) -> None:
    source = await TranscribeTask.create_item({**owner, "file_url": URL})
    assert not await content_cache.reuse_or_register(source)
    source.result, source.task_status = "the full transcription", "completed"
    await source.save()

    target = await TranscribeTask.create_item({
        **owner,
        "file_url": URL,
        "meta_data": COMPOSE_META,
    })

    assert not await content_cache.reuse_or_register(target)
    assert target.cache_source_uid is None


async def test_a_composed_text_is_never_given_to_another_task(
    db: None, owner: dict[str, str]
) -> None:
    composed = await TranscribeTask.create_item({
        **owner,
        "file_url": URL,
        "meta_data": {**COMPOSE_META, "compose_report": {"mode": "composed"}},
    })
    assert not await content_cache.reuse_or_register(composed)
    composed.result, composed.task_status = "text from the live links", "completed"
    await composed.save()

    # A later plain task for the same file (for example "more exact text").
    later = await TranscribeTask.create_item({**owner, "file_url": URL})

    assert not await content_cache.reuse_or_register(later)
    assert later.cache_source_uid is None


async def test_while_compose_is_off_the_cache_works_as_before(
    db: None, owner: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compose.Settings, "compose_mode", "off")
    source = await TranscribeTask.create_item({
        **owner,
        "file_url": URL,
        "meta_data": COMPOSE_META,
    })
    assert not await content_cache.reuse_or_register(source)
    source.result, source.task_status = "the full transcription", "completed"
    await source.save()

    target = await TranscribeTask.create_item({
        **owner,
        "file_url": URL,
        "meta_data": COMPOSE_META,
    })

    assert await content_cache.reuse_or_register(target)
    assert target.cache_source_uid == source.uid


# --- a restart during compose ---------------------------------------------------------


async def test_a_compose_cut_off_by_a_restart_gets_the_full_transcription(
    db: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    full = AsyncMock()
    monkeypatch.setattr(reconciler.services, "run_on_soniox", full)
    now = datetime.now(UTC)
    old = now - timedelta(seconds=reconciler.COMPOSE_STUCK_SECONDS + 60)
    collection = TranscribeTask.get_pymongo_collection()
    await collection.delete_many({"processing_phase": compose_run.PHASE})
    uids = {}
    for name, phase, updated in (
        ("stuck", compose_run.PHASE, old),
        ("running", compose_run.PHASE, now),
        ("at_soniox", "soniox_transcription", old),
    ):
        task = await TranscribeTask.create_item({
            "tenant_id": "tenant",
            "user_id": "user-1",
            "file_url": URL,
            "task_status": "processing",
            "processing_phase": phase,
        })
        await collection.update_one(
            {"uid": task.uid}, {"$set": {"updated_at": updated}}
        )
        uids[name] = task.uid

    assert await reconciler.restart_stuck_compose(now=now) == 1
    assert await reconciler.restart_stuck_compose(now=now) == 0

    full.assert_awaited_once()
    assert full.await_args.args[0].uid == uids["stuck"]
    stuck = await collection.find_one({"uid": uids["stuck"]})
    assert stuck["processing_phase"] == "soniox_transcription"


async def test_a_compose_the_last_process_left_is_taken_without_the_long_wait(
    db: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    full = AsyncMock()
    monkeypatch.setattr(reconciler.services, "run_on_soniox", full)
    now = datetime.now(UTC)
    monkeypatch.setattr(reconciler, "_PROCESS_STARTED", now - timedelta(seconds=30))
    collection = TranscribeTask.get_pymongo_collection()
    await collection.delete_many({"processing_phase": compose_run.PHASE})
    task = await TranscribeTask.create_item({
        "tenant_id": "tenant",
        "user_id": "user-1",
        "file_url": URL,
        "task_status": "processing",
        "processing_phase": compose_run.PHASE,
    })
    await collection.update_one(
        {"uid": task.uid}, {"$set": {"updated_at": now - timedelta(seconds=60)}}
    )

    assert await reconciler.restart_stuck_compose(now=now) == 1
    full.assert_awaited_once()
