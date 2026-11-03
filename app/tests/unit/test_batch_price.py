"""The batch (slow) lane costs half of its base model; fast stays unchanged."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi_mongo_base.tasks import TaskStatusEnum
from soniox.types import TranscriptionJobStatus

from apps.transcribe import batch_price, economy, hedge, services

from .test_transcribe_economy import PRODUCTION_PRICING, _engine
from .test_transcribe_economy import _task as economy_task

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("lane", "expected"), [("batch", 5.0), ("fast", 10.0), (None, 10.0)]
)
def test_only_batch_is_halved(lane, expected):
    task = MagicMock(lane=lane)
    assert batch_price.transcription_cost(task, 10.0) == expected


def test_batch_charge_is_marked_in_the_billing_record():
    assert batch_price.meter_meta(MagicMock(lane="batch")) == {
        "lane": "batch",
        "price_factor": 0.5,
    }
    assert batch_price.meter_meta(MagicMock(lane="fast")) == {}


async def run_economy(task):
    usage = MagicMock(amount=0.0, uid="usage-1")
    with (
        patch.object(economy.Settings, "free_stt_base_url", "http://stt"),
        patch.object(economy, "get_engine", return_value=_engine(duration=120)),
        patch.object(
            economy.finance, "meter_cost", AsyncMock(return_value=usage)
        ) as meter,
        patch.object(economy.services, "save_result", AsyncMock(return_value=task)),
        patch.object(economy.conditions, "get_conditions") as get_conditions,
    ):
        get_conditions.return_value.release_condition = AsyncMock()
        with patch("utils.billing.finance.Settings") as settings:
            settings.pricing = PRODUCTION_PRICING
            await economy.process_economy(task)
    return meter


async def test_slow_economy_is_half_the_economy_price():
    full = 2 * 0.1 * 1.2  # 2 minutes at the economy price (see test_transcribe_economy)
    fast = await run_economy(economy_task(lane="fast"))
    slow = await run_economy(economy_task(lane="batch"))
    assert fast.await_args.args[1] == pytest.approx(full)
    assert slow.await_args.args[1] == pytest.approx(full / 2)
    assert slow.await_args.kwargs["meta_data"]["lane"] == "batch"
    assert "lane" not in fast.await_args.kwargs["meta_data"]


async def run_soniox_webhook(lane):
    task = MagicMock(uid="task_123", user_id="user_123", lane=lane)
    task.transcription_job_id = "job_123"
    task.task_status = TaskStatusEnum.processing
    task.update_and_emit = AsyncMock()
    task.save = AsyncMock(return_value=task)
    webhook = MagicMock(id="job_123", status=TranscriptionJobStatus.COMPLETED)
    job = MagicMock(audio_duration_ms=60000)  # 1 minute
    with (
        patch("apps.transcribe.services.Settings"),
        patch(
            "apps.transcribe.services.soniox.get_transcription_job_async",
            new_callable=AsyncMock,
            return_value=job,
        ),
        patch(
            "apps.transcribe.services.soniox.get_transcription_result_async",
            new_callable=AsyncMock,
            return_value=MagicMock(text="t"),
        ),
        patch(
            "apps.transcribe.services.finance.meter_cost", new_callable=AsyncMock
        ) as meter,
        patch("apps.transcribe.services.conditions.Conditions") as conditions,
    ):
        conditions.return_value.release_condition = AsyncMock()
        await services.process_transcription_webhook(task, webhook)
    return meter


async def test_slow_standard_is_half_the_standard_price(monkeypatch):
    # The tasks are mocks, not stored rows: Soniox wins the hedge claim (as in
    # test_transcribe_services.TestTranscriptionQuotaAndMetering).
    monkeypatch.setattr(hedge, "claim", AsyncMock(return_value=True))
    fast = await run_soniox_webhook("fast")
    slow = await run_soniox_webhook("batch")
    assert fast.call_args[0][1] == pytest.approx(
        1.2
    )  # same as the existing webhook test
    assert slow.call_args[0][1] == pytest.approx(0.6)
    assert slow.call_args.kwargs["meta_data"]["price_factor"] == pytest.approx(0.5)


async def test_credit_check_asks_for_the_price_the_task_will_pay():
    asked = []

    async def check_quota(user_id, amount, **_kwargs):
        asked.append(amount)
        return 1_000.0

    for lane in ("fast", "batch"):
        task = MagicMock(lane=lane, audio_duration=600.0, user_id="u", workspace_id="w")
        with patch.object(services.finance, "check_quota", side_effect=check_quota):
            assert await services._check_and_deduct_quota(task, "soniox")
    assert asked[1] == pytest.approx(asked[0] / 2)


def test_batch_voices_get_no_hedge(monkeypatch):
    monkeypatch.setattr(hedge.Settings, "transcribe_hedge_after_seconds", 0.01)
    monkeypatch.setattr(hedge.Settings, "transcribe_hedge_max_audio_seconds", 120.0)
    monkeypatch.setattr(hedge.Settings, "free_stt_base_url", "http://stt")
    assert hedge.wanted(MagicMock(provider="soniox", audio_duration=23.0, lane="fast"))
    assert not hedge.wanted(
        MagicMock(provider="soniox", audio_duration=23.0, lane="batch")
    )
