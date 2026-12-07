"""Back-office task list, task detail, summary and the mapping helpers."""

from __future__ import annotations

import httpx
import pytest

from apps.backoffice import tasks
from apps.backoffice.sources import (
    channel_of,
    channel_query,
    clip,
    public_url,
    short_error,
    utc,
)
from apps.backoffice.tasks import cost_of
from tests.unit.backoffice_support import (
    READ_SCOPE,
    as_caller,
    db,
    hours_ago,
    human,
    new_user,
    seed_charge,
    seed_task,
)

pytestmark = pytest.mark.unit


async def _uids(client: httpx.AsyncClient, **params: object) -> list[str]:
    response = await client.get("/backoffice/tasks", params=params)
    assert response.status_code == 200, response.text
    return [row["uid"] for row in response.json()["items"]]


@pytest.mark.usefixtures("cleanup")
class TestTaskList:
    async def test_merges_types_newest_first(self, client: httpx.AsyncClient) -> None:
        user = new_user()
        transcribe = await seed_task("TranscribeTask", user, created=hours_ago(3))
        ocr = await seed_task("OcrTask", user, created=hours_ago(2))
        promptic = await seed_task(
            "TenantUserEntity", user, created=hours_ago(1.5), prompt_name="summarize"
        )
        webpage = await seed_task("WebpageTask", user, created=hours_ago(0.5))
        with as_caller(human(READ_SCOPE)):
            response = await client.get("/backoffice/tasks", params={"user_id": user})
        rows = response.json()["items"]
        assert [row["uid"] for row in rows] == [webpage, promptic, ocr, transcribe]
        assert [row["type"] for row in rows] == [
            "webpage",
            "promptic",
            "ocr",
            "transcribe",
        ]
        assert rows[1]["prompt_name"] == "summarize"

    async def test_filters_by_type_status_and_channel(
        self, client: httpx.AsyncClient
    ) -> None:
        user = new_user()
        await seed_task("OcrTask", user, status="error", task_report="boom")
        await seed_task("OcrTask", user)
        app_task = await seed_task("WebpageTask", user, meta_data={"client": "qalam"})
        with as_caller(human(READ_SCOPE)):
            by_type = await _uids(client, user_id=user, type="ocr")
            by_status = await _uids(client, user_id=user, status="error")
            by_channel = await _uids(client, user_id=user, channel="app")
        assert len(by_type) == 2
        assert len(by_status) == 1
        assert by_channel == [app_task]

    async def test_pages_with_cursor_without_gaps(
        self, client: httpx.AsyncClient
    ) -> None:
        user = new_user()
        made = [
            await seed_task("TranscribeTask", user, created=hours_ago(i + 1))
            for i in range(5)
        ]
        seen: list[str] = []
        before = None
        with as_caller(human(READ_SCOPE)):
            for _ in range(5):
                params = {"user_id": user, "limit": 2}
                if before:
                    params["before"] = before
                response = await client.get("/backoffice/tasks", params=params)
                body = response.json()
                seen.extend(row["uid"] for row in body["items"])
                before = body["next_before"]
                if before is None:
                    break
        assert seen == made
        assert before is None

    async def test_since_and_until_bound_the_window(
        self, client: httpx.AsyncClient
    ) -> None:
        user = new_user()
        recent = await seed_task("OcrTask", user, created=hours_ago(1))
        await seed_task("OcrTask", user, created=hours_ago(48))
        with as_caller(human(READ_SCOPE)):
            uids = await _uids(
                client,
                user_id=user,
                since=hours_ago(24).isoformat(),
            )
        assert uids == [recent]

    async def test_cost_is_kept_coins_and_refund_flag(
        self, client: httpx.AsyncClient
    ) -> None:
        user = new_user()
        task = await seed_task("TranscribeTask", user)
        await seed_charge(task, 2.0)
        await seed_charge(task, 1.5, refunded=True)
        with as_caller(human(READ_SCOPE)):
            response = await client.get("/backoffice/tasks", params={"user_id": user})
        row = response.json()["items"][0]
        assert row["cost"] == pytest.approx(2.0)
        assert row["refunded"] is True

    async def test_error_text_is_short_and_loses_url_queries(
        self, client: httpx.AsyncClient
    ) -> None:
        user = new_user()
        await seed_task(
            "WebpageTask",
            user,
            status="error",
            task_report="fetch failed https://cdn.example.com/a.pdf?sig=SECRET",
        )
        with as_caller(human(READ_SCOPE)):
            response = await client.get("/backoffice/tasks", params={"user_id": user})
        error = response.json()["items"][0]["error"]
        assert "SECRET" not in error
        assert "https://cdn.example.com/a.pdf" in error

    async def test_until_bounds_the_window(self, client: httpx.AsyncClient) -> None:
        user = new_user()
        old = await seed_task("OcrTask", user, created=hours_ago(48))
        await seed_task("OcrTask", user, created=hours_ago(1))
        with as_caller(human(READ_SCOPE)):
            uids = await _uids(client, user_id=user, until=hours_ago(24).isoformat())
        assert uids == [old]

    async def test_user_without_tasks_gets_an_empty_page(
        self, client: httpx.AsyncClient
    ) -> None:
        with as_caller(human(READ_SCOPE)):
            response = await client.get(
                "/backoffice/tasks", params={"user_id": new_user()}
            )
        assert response.json() == {
            "items": [],
            "next_before": None,
            "next_before_uid": None,
        }

    async def test_duration_comes_from_the_timeline(
        self, client: httpx.AsyncClient
    ) -> None:
        user = new_user()
        await seed_task(
            "OcrTask",
            user,
            task_timeline={
                "started_utc": "2026-11-12T10:00:00+00:00",
                "terminal_utc": "2026-11-12T10:01:30+00:00",
            },
        )
        with as_caller(human(READ_SCOPE)):
            response = await client.get("/backoffice/tasks", params={"user_id": user})
        assert response.json()["items"][0]["duration_s"] == pytest.approx(90.0)

    async def test_bad_type_is_422(self, client: httpx.AsyncClient) -> None:
        with as_caller(human(READ_SCOPE)):
            response = await client.get("/backoffice/tasks", params={"type": "nope"})
        assert response.status_code == 422


@pytest.mark.usefixtures("cleanup")
class TestTaskDetail:
    async def test_detail_clips_text_and_strips_signed_urls(
        self, client: httpx.AsyncClient
    ) -> None:
        user = new_user()
        trace = "0f0e0d0c-0b0a-4908-8706-050403020100"
        uid = await seed_task(
            "TenantUserEntity",
            user,
            prompt_name="cleanup",
            input_variables={"content": "x" * 25_000, "language": "fa"},
            result="y" * 25_000,
            task_timeline={"trace_id": trace, "terminal_status": "completed"},
            meta_data={"client": "qalam", "feedback": {"rating": "bad"}},
            file_url="https://media.example.com/f.ogg?X-Sig=SECRET",
        )
        await db()["RequestEvent"].insert_one({
            "trace_id": trace,
            "service": "ai-toolkit",
            "step": "cleanup.done",
            "status": "ok",
            "ts": hours_ago(1),
            "refs": [f"task:{uid}"],
        })
        with as_caller(human(READ_SCOPE)):
            response = await client.get(f"/backoffice/tasks/promptic/{uid}")
        body = response.json()
        assert response.status_code == 200
        assert body["result"]["truncated"] is True
        assert body["result"]["length"] == 25_000
        assert len(body["result"]["text"]) == 20_000
        assert len(body["input"]["variables"]["content"]) == 20_000
        assert "SECRET" not in response.text
        assert body["input"]["file_url"] == "https://media.example.com/f.ogg"
        assert body["feedback"] == {"rating": "bad"}
        assert [e["step"] for e in body["trace_events"]] == ["cleanup.done"]

    async def test_unknown_task_is_404(self, client: httpx.AsyncClient) -> None:
        with as_caller(human(READ_SCOPE)):
            response = await client.get("/backoffice/tasks/webpage/missing")
        assert response.status_code == 404

    async def test_detail_never_returns_webhook_headers(
        self, client: httpx.AsyncClient
    ) -> None:
        user = new_user()
        uid = await seed_task(
            "YoutubeTranscriptTask",
            user,
            webhook_url="https://hooks.example.com/x?token=SECRET",
            webhook_custom_headers={"x-api-key": "SECRET"},
        )
        with as_caller(human(READ_SCOPE)):
            response = await client.get(f"/backoffice/tasks/youtube/{uid}")
        assert "SECRET" not in response.text


@pytest.mark.usefixtures("cleanup")
class TestSummary:
    async def test_summary_counts_move_with_new_work(
        self, client: httpx.AsyncClient
    ) -> None:
        with as_caller(human(READ_SCOPE)):
            before = (await client.get("/backoffice/summary")).json()
            user = new_user()
            task = await seed_task("OcrTask", user, status="error")
            await seed_charge(task, 3.0)
            # Summary is cached for a minute: drop the cache to see the new work.
            tasks._summary_cache.clear()
            after = (await client.get("/backoffice/summary")).json()
        assert after["users_total"] == before["users_total"] + 1
        assert after["active_7d"] == before["active_7d"] + 1
        assert after["failures_24h"] == before["failures_24h"] + 1
        assert after["tasks"]["24h"]["ocr"]["error"] == (
            before["tasks"]["24h"].get("ocr", {}).get("error", 0) + 1
        )
        assert after["cost"]["24h"] - before["cost"]["24h"] == pytest.approx(3.0)


class TestMappingHelpers:
    def test_utc_accepts_iso_text_and_rejects_junk(self) -> None:
        assert utc("2026-11-12T10:00:00") is not None
        assert utc("not a date") is None
        assert utc(12) is None
        assert utc(None) is None

    def test_clip_limits_text(self) -> None:
        assert clip("abcdef", 3) == "abc"
        assert clip("") is None

    @pytest.mark.parametrize(
        ("meta", "channel"),
        [
            ({"platform": "telegram", "client": "bot"}, "telegram"),
            ({"platform": "bale"}, "bale"),
            ({"client": "qalam"}, "app"),
            ({"client": "extension"}, "extension"),
            ({"client": "dashboard"}, "web"),
            ({"client": "api_key"}, "api"),
            ({"client": "bot"}, None),
            (None, None),
        ],
    )
    def test_channel_of(self, meta: dict | None, channel: str | None) -> None:
        assert channel_of(meta) == channel

    def test_channel_query_matches_channel_of(self) -> None:
        # The filter must select exactly the tasks that report that channel.
        assert channel_query("telegram") == {"meta_data.platform": "telegram"}
        app = channel_query("app")
        assert app["meta_data.client"] == {"$in": ["qalam"]}

    def test_cost_of_ignores_refunded_charges(self) -> None:
        assert cost_of([
            {"amount": 2.0, "refunded_at": None},
            {"amount": 5.0, "refunded_at": hours_ago(1)},
        ]) == (2.0, True)
        assert cost_of([]) == (0.0, False)

    def test_public_url_drops_query_and_inline_data(self) -> None:
        assert public_url("https://a.example/x.pdf?sig=1") == "https://a.example/x.pdf"
        assert public_url("media://f/abc") == "media://f/abc"
        assert public_url("data:audio/ogg;base64,QUFB") == "(inline data, not shown)"
        assert public_url("") is None

    def test_short_error_is_capped(self) -> None:
        assert short_error(None) is None
        assert len(short_error("e" * 500) or "") == 200


@pytest.mark.usefixtures("cleanup")
class TestCursorAndBounds:
    async def test_cursor_keeps_rows_with_the_same_instant(
        self, client: httpx.AsyncClient
    ) -> None:
        user = new_user()
        instant = hours_ago(2)
        made = {
            await seed_task("TranscribeTask", user, created=instant),
            await seed_task("OcrTask", user, created=instant),
            await seed_task("WebpageTask", user, created=instant),
        }
        seen: list[str] = []
        before, before_uid = None, None
        with as_caller(human(READ_SCOPE)):
            for _ in range(5):
                params: dict[str, object] = {"user_id": user, "limit": 1}
                if before:
                    params.update(before=before, before_uid=before_uid)
                body = (await client.get("/backoffice/tasks", params=params)).json()
                seen.extend(row["uid"] for row in body["items"])
                before, before_uid = body["next_before"], body["next_before_uid"]
                if before is None:
                    break
        assert set(seen) == made
        assert len(seen) == 3

    async def test_non_string_variables_are_serialized_and_clipped(
        self, client: httpx.AsyncClient
    ) -> None:
        user = new_user()
        uid = await seed_task(
            "TenantUserEntity",
            user,
            prompt_name="structure",
            input_variables={
                "terms": ["a", "b"],
                "count": 3,
                "blob": {"x": "y" * 30_000},
            },
        )
        with as_caller(human(READ_SCOPE)):
            body = (await client.get(f"/backoffice/tasks/promptic/{uid}")).json()
        variables = body["input"]["variables"]
        assert variables["terms"] == '["a", "b"]'
        assert variables["count"] == "3"
        assert len(variables["blob"]) == 20_000

    async def test_overlong_ids_are_422(self, client: httpx.AsyncClient) -> None:
        with as_caller(human(READ_SCOPE)):
            user = await client.get(f"/backoffice/users/{'x' * 65}")
            task = await client.get(f"/backoffice/tasks/ocr/{'x' * 65}")
        assert user.status_code == 422
        assert task.status_code == 422

    async def test_summary_is_cached_for_a_minute(
        self, client: httpx.AsyncClient
    ) -> None:
        with as_caller(human(READ_SCOPE)):
            first = (await client.get("/backoffice/summary")).json()
            await seed_task("OcrTask", new_user(), status="error")
            second = (await client.get("/backoffice/summary")).json()
        assert first["generated_at"] == second["generated_at"]


class _Cursor:
    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows

    async def to_list(self, length: int) -> list[dict]:
        return self.rows[:length]


class _AsyncAggregateCollection:
    """PyMongo's AsyncCollection: aggregate() is a coroutine returning a cursor."""

    async def aggregate(self, pipeline: list) -> _Cursor:
        return _Cursor([{"_id": "completed", "n": 2}])


class _SyncAggregateCollection:
    """Motor-style collection: aggregate() returns the cursor directly."""

    def aggregate(self, pipeline: list) -> _Cursor:
        return _Cursor([{"_id": "error", "n": 1}])


@pytest.mark.unit
class TestAggregateHelper:
    async def test_awaits_a_coroutine_aggregate_as_production_pymongo_does(
        self,
    ) -> None:
        # Production 0.1.142: summary and users returned 500 with
        # "'coroutine' object has no attribute 'to_list'".
        from apps.backoffice.sources import aggregate

        rows = await aggregate(_AsyncAggregateCollection(), [], 10)  # type: ignore[arg-type]
        assert rows == [{"_id": "completed", "n": 2}]

    async def test_accepts_a_cursor_returned_directly(self) -> None:
        from apps.backoffice.sources import aggregate

        rows = await aggregate(_SyncAggregateCollection(), [], 10)  # type: ignore[arg-type]
        assert rows == [{"_id": "error", "n": 1}]


@pytest.mark.usefixtures("cleanup")
class TestUnfundedState:
    """Tasks stopped for lack of credit are their own state, not failures."""

    async def test_row_shows_unfunded_and_keeps_the_reason(
        self, client: httpx.AsyncClient
    ) -> None:
        user = new_user()
        ocr = await seed_task(
            "OcrTask", user, status="error", task_report="insufficient_quota:100:909"
        )
        stt = await seed_task(
            "TranscribeTask", user, status="error", error="insufficient_quota"
        )
        declined = await seed_task(
            "TranscribeTask", user, status="error", error="free_choice_declined"
        )
        broken = await seed_task(
            "OcrTask", user, status="error", task_report="interrupted_repeatedly"
        )
        with as_caller(human(READ_SCOPE)):
            response = await client.get("/backoffice/tasks", params={"user_id": user})
        rows = {row["uid"]: row for row in response.json()["items"]}
        assert rows[ocr]["status"] == "unfunded"
        assert rows[ocr]["error"] == "insufficient_quota:100:909"
        assert rows[stt]["status"] == "unfunded"
        assert rows[declined]["status"] == "unfunded"
        assert rows[broken]["status"] == "error"

    async def test_quota_text_in_task_report_does_not_hide_a_real_error(
        self, client: httpx.AsyncClient
    ) -> None:
        # The row shows ``error`` first, so the rule reads ``error`` first too.
        user = new_user()
        uid = await seed_task(
            "OcrTask",
            user,
            status="error",
            error="Document Intelligence pipeline failed",
            task_report="insufficient_quota:1:2",
        )
        with as_caller(human(READ_SCOPE)):
            unfunded = await _uids(client, user_id=user, status="unfunded")
            failed = await _uids(client, user_id=user, status="error")
        assert unfunded == []
        assert failed == [uid]

    async def test_status_filter_separates_unfunded_from_error(
        self, client: httpx.AsyncClient
    ) -> None:
        user = new_user()
        unfunded = await seed_task(
            "OcrTask", user, status="error", task_report="insufficient_quota:5:9"
        )
        broken = await seed_task("OcrTask", user, status="error", task_report="boom")
        no_text = await seed_task("WebpageTask", user, status="error")
        await seed_task("OcrTask", user)
        with as_caller(human(READ_SCOPE)):
            by_unfunded = await _uids(client, user_id=user, status="unfunded")
            by_error = await _uids(client, user_id=user, status="error")
        assert by_unfunded == [unfunded]
        assert sorted(by_error) == sorted([broken, no_text])

    async def test_summary_counts_unfunded_apart_from_failures(
        self, client: httpx.AsyncClient
    ) -> None:
        with as_caller(human(READ_SCOPE)):
            before = (await client.get("/backoffice/summary")).json()
            user = new_user()
            await seed_task(
                "OcrTask", user, status="error", task_report="insufficient_quota:1:9"
            )
            await seed_task("OcrTask", user, status="error", task_report="boom")
            tasks._summary_cache.clear()
            after = (await client.get("/backoffice/summary")).json()
        day_before = before["tasks"]["24h"].get("ocr", {})
        day_after = after["tasks"]["24h"]["ocr"]
        assert day_after["error"] == day_before.get("error", 0) + 1
        assert day_after["unfunded"] == day_before.get("unfunded", 0) + 1
        assert after["failures_24h"] == before["failures_24h"] + 1
        assert after["unfunded_24h"] == before["unfunded_24h"] + 1


@pytest.mark.usefixtures("cleanup")
class TestSummaryDaily:
    """30-day Tehran-timezone daily series on GET /backoffice/summary."""

    async def test_daily_series_tehran_boundary_coins_tasks_prompts_and_returning(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from datetime import UTC, datetime

        from apps.backoffice import routes

        # Fixed historical clock: 2024-01-15 05:00 UTC == 2024-01-15 08:30 Tehran.
        # Kept far in the past so datetime.now() rows left by other suites in
        # the session-scoped mock DB never fall into the 30-day window.
        fixed_now = datetime(2024, 1, 15, 5, 0, tzinfo=UTC)
        monkeypatch.setattr(routes, "_now", lambda: fixed_now)

        # Users:
        # u_old had an earlier task outside the 30-day window (45 days ago) and returns on Jan 14 & Jan 15
        # u_deleted had only a soft-deleted task 45 days ago, so Jan 14 is its first real active day
        # u_new first appears on Jan 14 (twice on Jan 14) and returns on Jan 15
        u_old = new_user()
        u_deleted = new_user()
        u_new = new_user()

        await seed_task(
            "UserOwnedEntity",
            u_old,
            prompt_name="translate",
            created=datetime(2023, 12, 1, 12, 0, tzinfo=UTC),
        )
        await seed_task(
            "TranscribeTask",
            u_deleted,
            is_deleted=True,
            created=datetime(2023, 12, 1, 12, 0, tzinfo=UTC),
        )

        # Before Jan 14 Tehran (2024-01-13 20:29 UTC == 2024-01-13 23:59 Tehran)
        t_old_prev = await seed_task(
            "TranscribeTask",
            u_old,
            created=datetime(2024, 1, 13, 20, 29, tzinfo=UTC),
        )
        # On Jan 14 Tehran boundary: 2024-01-13 20:30 UTC == 2024-01-14 00:00 Tehran
        t_jan14_audio = await seed_task(
            "TranscribeTask",
            u_new,
            created=datetime(2024, 1, 13, 20, 30, tzinfo=UTC),
        )
        t_jan14_ocr = await seed_task(
            "OcrTask",
            u_new,
            created=datetime(2024, 1, 14, 10, 0, tzinfo=UTC),
        )
        await seed_task(
            "TenantUserEntity",
            u_old,
            prompt_name="cleanup",
            created=datetime(2024, 1, 14, 12, 0, tzinfo=UTC),
        )
        await seed_task(
            "WebpageTask",
            u_deleted,
            created=datetime(2024, 1, 14, 15, 0, tzinfo=UTC),
        )
        # On Jan 15 Tehran (2024-01-15 04:00 UTC == 2024-01-15 07:30 Tehran)
        t_jan15_prompt = await seed_task(
            "TenantUserEntity",
            u_new,
            prompt_name="summarize",
            created=datetime(2024, 1, 15, 4, 0, tzinfo=UTC),
        )
        await seed_task(
            "TenantUserEntity",
            u_old,
            prompt_name="cleanup",
            created=datetime(2024, 1, 15, 4, 10, tzinfo=UTC),
        )
        await seed_task(
            "YoutubeTranscriptTask",
            u_old,
            created=datetime(2024, 1, 15, 4, 20, tzinfo=UTC),
        )

        # Charges: one refunded (ignored), net per service & day
        await seed_charge(
            t_old_prev,
            1.5,
            created=datetime(2024, 1, 13, 20, 29, tzinfo=UTC),
            service="transcribe",
        )
        await seed_charge(
            t_jan14_audio,
            4.25,
            created=datetime(2024, 1, 13, 20, 30, tzinfo=UTC),
            service="transcribe",
        )
        await seed_charge(
            t_jan14_ocr,
            2.0,
            created=datetime(2024, 1, 14, 10, 0, tzinfo=UTC),
            service="ocr",
        )
        await seed_charge(
            t_jan14_ocr,
            99.0,
            refunded=True,
            created=datetime(2024, 1, 14, 10, 5, tzinfo=UTC),
            service="ocr",
        )
        await seed_charge(
            t_jan15_prompt,
            0.75,
            created=datetime(2024, 1, 15, 4, 0, tzinfo=UTC),
            service="promptic",
        )

        with as_caller(human(READ_SCOPE)):
            body = (await client.get("/backoffice/summary")).json()

        daily = body["daily"]
        assert daily["days"] == 30
        assert daily["timezone"] == "Asia/Tehran"
        assert daily["truncated"] is False
        dates = daily["dates"]
        assert len(dates) == 30
        assert dates[0] == "2023-12-17"
        assert dates[-1] == "2024-01-15"

        idx13 = dates.index("2024-01-13")
        idx14 = dates.index("2024-01-14")
        idx15 = dates.index("2024-01-15")
        idx_empty = dates.index("2023-12-20")

        # Empty day zero-filled
        assert daily["coins"][idx_empty] == pytest.approx(0.0)
        assert daily["tasks"]["transcribe"][idx_empty] == 0
        assert daily["users"]["active"][idx_empty] == 0

        # Coins by Tehran day & service (refunds excluded)
        assert daily["coins"][idx13] == pytest.approx(1.5)
        assert daily["coins"][idx14] == pytest.approx(6.25)
        assert daily["coins"][idx15] == pytest.approx(0.75)
        assert daily["coins_by_service"]["transcribe"][idx14] == pytest.approx(4.25)
        assert daily["coins_by_service"]["ocr"][idx14] == pytest.approx(2.0)
        assert daily["coins_by_service"]["promptic"][idx15] == pytest.approx(0.75)

        # Tasks & prompts daily
        assert daily["tasks"]["transcribe"][idx13] == 1
        assert daily["tasks"]["transcribe"][idx14] == 1
        assert daily["tasks"]["ocr"][idx14] == 1
        assert daily["tasks"]["promptic"][idx14] == 1
        assert daily["tasks"]["webpage"][idx14] == 1
        assert daily["tasks"]["promptic"][idx15] == 2
        assert daily["tasks"]["youtube"][idx15] == 1
        assert daily["prompts_daily"]["cleanup"][idx14] == 1
        assert daily["prompts_daily"]["cleanup"][idx15] == 1
        assert daily["prompts_daily"]["summarize"][idx15] == 1
        assert daily["prompt_totals"][0] == {"name": "cleanup", "count": 2}
        assert {"name": "summarize", "count": 1} in daily["prompt_totals"]

        # New active vs returning users
        # Jan 13: u_old already had a task on Dec 1 => returning=1, new_active=0
        assert daily["users"]["new_active"][idx13] == 0
        assert daily["users"]["returning"][idx13] == 1
        # Jan 14: u_new and u_deleted first appear (deleted Dec 1 task ignored) + u_old returning => new_active=2, returning=1
        assert daily["users"]["new_active"][idx14] == 2
        assert daily["users"]["returning"][idx14] == 1
        assert daily["users"]["active"][idx14] == 3
        # Jan 15: both u_old and u_new are returning => new_active=0, returning=2
        assert daily["users"]["new_active"][idx15] == 0
        assert daily["users"]["returning"][idx15] == 2
        assert daily["users"]["active"][idx15] == 2
