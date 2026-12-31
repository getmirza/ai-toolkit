"""Back-office journey page: one person's actions in order, with the failures."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from apps.backoffice import journey, journey_store, problem_source
from apps.backoffice.tasks import TEHRAN
from apps.dictation import routes as dictation_routes
from server.config import Settings
from server.server import app as fastapi_app
from tests.unit.backoffice_support import (
    READ_SCOPE,
    api_key,
    as_caller,
    db,
    human,
    new_user,
    seed_task,
)

pytestmark = pytest.mark.unit
# Noon of yesterday in Tehran: never near a day border.
NOON = (datetime.now(TEHRAN) - timedelta(days=1)).replace(
    hour=12, minute=0, second=0, microsecond=0
)


def at(seconds: float) -> datetime:
    return (NOON + timedelta(seconds=seconds)).astimezone(UTC)


def signal(seconds: float, event: str = "dictation_timing", **data: Any) -> dict:
    return {
        "user_id": "u",
        "event": event,
        "at": at(seconds),
        "received_at": at(seconds),
        "version": "1.2.8",
        "data": data,
    }


def report(seconds: float, kind: str, **extra: Any) -> dict[str, Any]:
    return {
        "event_id": f"{abs(hash((seconds, kind))):032x}"[:32],
        "issue_id": "7",
        "source": "app",
        "app": "keyboard",
        "kind": kind,
        "key": f"app:{kind}",
        "title": kind,
        "detail": "why",
        "at": at(seconds),
        "received_at": at(seconds),
        **extra,
    }


def task(seconds: float, **extra: Any) -> dict[str, Any]:
    return {
        "type": "transcribe",
        "uid": f"t{seconds}",
        "at": at(seconds),
        "status": "completed",
        "channel": None,
        "prompt": None,
        "seconds": 12.0,
        "error": None,
        "problem": None,
        "version": None,
        "dictation": True,
        **extra,
    }


def kinds(items: list[dict[str, Any]]) -> list[str]:
    return [item["kind"] for item in items]


class TestShape:
    def test_only_listed_fields_and_short_words_are_kept(self) -> None:
        now = datetime.now(UTC)
        row = journey_store.shape(
            "u",
            {
                "event": "dictation_timing",
                "timestamp": now.timestamp() * 1000,
                "app_version": "1.2.8",
                "text_length": 12,
                "text": "a private sentence",
                "status": "یک جمله‌ی خصوصی",
                "failure_reason": "x" * 200,
                "path": {"a": 1},
            },
            now,
        )
        assert row is not None
        assert row["data"] == {"text_length": 12}

    @pytest.mark.parametrize("event", ["log", None, ["x"], {"a": 1}])
    def test_other_events_are_not_kept(self, event: object) -> None:
        assert journey_store.shape("u", {"event": event}, datetime.now(UTC)) is None

    @pytest.mark.parametrize("stamp", [None, True, "x", 1, 1e300, float("nan")])
    def test_an_impossible_phone_clock_gives_the_arrival_time(
        self, stamp: object
    ) -> None:
        now = datetime.now(UTC)
        row = journey_store.shape(
            "u", {"event": "voice_to_keys", "timestamp": stamp}, now
        )
        assert row is not None
        assert row["at"] == now


class TestDictations:
    def test_records_of_one_dictation_become_one_line(self) -> None:
        items = journey.build(
            [
                signal(0, release_to_text_ms=2000, text_length=80, task_uid="a"),
                signal(0.2, live_text_final="replaced"),
                signal(0.3, path="live", status="ok", audio_s=9, route="relay"),
            ],
            [task(0.1, uid="a")],
            [],
        )
        assert kinds(items) == ["dictation"]
        assert items[0]["outcome"] == "ok"
        assert items[0]["replaced"] is True
        assert items[0]["seconds"] == 9
        assert items[0]["task_uid"] == "a"

    def test_two_quick_dictations_stay_two(self) -> None:
        items = journey.build(
            [
                signal(0, accepted_by_enter=True, text_length=1),
                signal(3, accepted_by_enter=True, text_length=1),
            ],
            [],
            [],
        )
        assert [i["stopped"] for i in items] == ["enter", "enter"]

    @pytest.mark.parametrize(
        ("data", "outcome"),
        [
            ({"cancelled": True}, "cancelled"),
            ({"path": "live", "status": "failed"}, "failed"),
            (
                {"path": "live", "status": "failed", "failure_reason": "no_speech"},
                "no_speech",
            ),
            ({"live_text_final": "failed"}, "partial"),
            # The words were already sent: what the link did later was not felt.
            (
                {"accepted_by_enter": False, "taken_by_app": True, "status": "failed"},
                "ok",
            ),
        ],
    )
    def test_outcome(self, data: dict[str, Any], outcome: str) -> None:
        [item] = journey.build([signal(0, **data)], [], [])
        assert item["outcome"] == outcome
        assert item["trouble"] is (outcome not in ("ok", "cancelled"))

    def test_a_report_is_shown_on_its_dictation(self) -> None:
        items = journey.build(
            [signal(0, path="live", status="failed", audio_s=20)],
            [],
            [
                report(-15, "dictation_link_stalled"),
                report(1, "dictation_failed.connection"),
                report(2, "keyboard_closed"),
                report(3, "dictation_recovery_failed"),
            ],
        )
        assert kinds(items) == ["dictation", "problem", "problem"]
        assert items[0]["outcome"] == "failed"
        assert {p["problem"] for p in items[0]["problems"]} == {
            "dictation_link_stalled",
            "dictation_failed.connection",
        }

    def test_a_server_dictation_without_app_records_is_still_a_dictation(
        self,
    ) -> None:
        [ok, failed] = journey.build(
            [], [task(0), task(60, status="error", error="boom")], []
        )
        assert (ok["kind"], ok["outcome"]) == ("dictation", "server_done")
        assert (failed["outcome"], failed["reason"]) == ("failed", "boom")

    @pytest.mark.parametrize(
        ("early", "outcome"),
        [("failed", "partial"), ("abandoned", "ok"), ("none", "ok")],
    )
    def test_live_words_in_the_field_are_never_called_no_text(
        self, early: str, outcome: str
    ) -> None:
        items = journey.build(
            [
                signal(0, path="live", status="failed", failure_reason="no_speech"),
                signal(0.1, live_text_final=early),
            ],
            [task(0, status="error")],
            [report(1, "dictation_failed.connection")],
        )
        assert items[0]["outcome"] == outcome
        # One dictation is told once: its report is on it, not beside it.
        assert len(items) == (1 if outcome == "partial" else 2)

    @pytest.mark.parametrize(
        ("status", "kind", "outcome"),
        [
            ("error", "dictation_failed.raw_text", "partial"),
            ("completed", "dictation_failed.no_speech", "no_speech"),
            ("completed", "dictation_failed.connection", "failed"),
        ],
    )
    def test_what_the_person_was_told_beats_the_server(
        self, status: str, kind: str, outcome: str
    ) -> None:
        items = journey.build([], [task(0, status=status)], [report(0.5, kind)])
        assert [i.get("outcome") for i in items] == [outcome]

    def test_a_failed_task_does_not_take_the_place_of_the_right_one(self) -> None:
        items = journey.build(
            [signal(40, path="live", status="ok", audio_s=35)],
            [task(0, status="error"), task(39.5)],
            [],
        )
        assert [i["outcome"] for i in items] == ["failed", "ok"]

    def test_links_of_one_recording_are_one_dictation(self) -> None:
        items = journey.build(
            [signal(60, path="live", status="ok", audio_s=60)],
            [
                task(20, attempt_id="a", status="error"),
                task(59, attempt_id="a"),
                task(300, attempt_id="b", status="error"),
                task(320, attempt_id="b"),
            ],
            [],
        )
        assert [i["outcome"] for i in items] == ["ok", "server_done"]

    def test_a_task_still_running_is_not_a_failure(self) -> None:
        [item] = journey.build([], [task(0, status="processing")], [])
        assert (item["outcome"], item["trouble"]) == ("unknown", False)

    def test_a_failure_before_a_good_dictation_stays_on_its_own(self) -> None:
        items = journey.build(
            [signal(8, path="live", status="ok", audio_s=5)],
            [],
            [report(0, "dictation_failed.connection")],
        )
        assert kinds(items) == ["problem", "dictation"]
        assert items[1]["outcome"] == "ok"

    def test_a_cancel_taken_back_belongs_to_the_text_that_follows(self) -> None:
        [item] = journey.build(
            [
                signal(0, cancel_undone=True, cancelled_during="finishing"),
                signal(2, handed_on="file"),
                signal(10, release_to_text_ms=9000),
            ],
            [],
            [],
        )
        assert (item["outcome"], item["undone"]) == ("ok", True)

    def test_a_quick_retry_does_not_hide_the_failure(self) -> None:
        items = journey.build(
            [
                signal(0, path="live", status="failed", failure_reason="no_speech"),
                signal(3.5, accepted_by_enter=True, text_length=4),
            ],
            [],
            [],
        )
        assert [i["outcome"] for i in items] == ["no_speech", "ok"]

    def test_the_tidy_shows_only_when_it_failed(self) -> None:
        tidy = {"type": "promptic", "prompt": "cleanup"}
        items = journey.build(
            [], [task(0, **tidy), task(5, status="error", error="slow", **tidy)], []
        )
        assert [i["error"] for i in items] == ["slow"]


class TestSignals:
    def test_typing_after_voice_says_what_came_first(self) -> None:
        [item] = journey.build(
            [
                signal(0, "voice_to_keys", state="DictationState$Failed"),
                signal(1, "voice_to_keys_next", kind="delete", ms="900"),
            ],
            [],
            [],
        )
        assert (item["during"], item["next"]) == ("failed", "delete")

    def test_a_late_key_belongs_to_no_switch(self) -> None:
        [item] = journey.build(
            [
                signal(0, "voice_to_keys", state="DictationState$Idle"),
                signal(500, "voice_to_keys_next", kind="delete"),
            ],
            [],
            [],
        )
        assert item["next"] is None


class TestSteps:
    def test_the_app_a_person_was_in_is_not_shown(self) -> None:
        raw = {
            "at": at(0),
            "category": "action",
            "text": "autocorrect_undone package=com.bank field=TEXT",
        }
        step = journey._step(raw)
        assert step is not None
        assert step["text"] == "autocorrect_undone"

    def test_technical_lines_are_left_out(self) -> None:
        assert journey._step({"at": at(0), "category": "log", "text": "x"}) is None


@pytest.fixture
async def stored(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, cleanup: None
) -> AsyncIterator[str]:
    monkeypatch.setattr(Settings, "glitchtip_api_token", None)
    user = new_user()
    yield user
    for name in (
        journey_store.EVENTS,
        problem_source.EVENTS,
        "dictation_keyboard_device",
    ):
        await db()[name].delete_many({"user_id": user})


class TestRoute:
    async def test_only_a_signed_in_person_may_look(
        self, client: httpx.AsyncClient, stored: str
    ) -> None:
        for caller, code in (
            (human(), 403),
            (api_key(READ_SCOPE), 403),
            (human(READ_SCOPE), 200),
        ):
            with as_caller(caller):
                response = await client.get(f"/backoffice/journeys/{stored}")
            assert response.status_code == code
        rows = await (
            db()["backoffice_audit"].find({"target": f"user:{stored}"}).to_list(10)
        )
        assert [r["action"] for r in rows] == ["view_journey"]

    async def test_a_day_with_everything(
        self,
        client: httpx.AsyncClient,
        stored: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        other = new_user()
        await db()[journey_store.EVENTS].insert_many([
            {**signal(0, release_to_text_ms=900), "user_id": stored},
            {**signal(30, "voice_to_keys", state="x$Idle"), "user_id": stored},
            {**signal(31, "voice_to_keys", state="x$Idle"), "user_id": other},
        ])
        await db()[problem_source.EVENTS].insert_one(
            report(60, "keyboard_closed", user_id=stored)
        )
        await db()["dictation_keyboard_device"].insert_one({
            "uid": stored,
            "install_id": stored,
            "user_id": stored,
            "versions": [{"version": "1.2.9", "at": at(90).isoformat()}],
        })
        await seed_task("OcrTask", stored, "error", at(120), error="boom")
        await seed_task("OcrTask", stored, "completed", at(-86_400))

        async def steps(issue: str, event: str) -> list[dict[str, Any]]:
            return [
                {"at": at(50), "category": "action", "text": "app_open x=1"},
                {"at": at(-90_000), "category": "action", "text": "app_open"},
            ]

        monkeypatch.setattr(problem_source, "read_steps", steps)
        with as_caller(human(READ_SCOPE)):
            response = await client.get(f"/backoffice/journeys/{stored}")
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["date"] == NOON.date().isoformat()
        assert kinds(data["items"]) == [
            "dictation",
            "to_keys",
            "step",
            "problem",
            "version",
            "task",
        ]
        assert data["steps_complete"] is True
        assert len(data["days"]) == 30
        [day] = [d for d in data["days"] if d["date"] == data["date"]]
        assert (day["count"], day["trouble"]) == (5, 2)
        with as_caller(human(READ_SCOPE)):
            before = await client.get(
                f"/backoffice/journeys/{stored}",
                params={"day": (NOON.date() - timedelta(days=1)).isoformat()},
            )
        assert kinds(before.json()["items"]) == ["task"]

    async def test_a_tracker_that_is_down_hides_only_the_steps(
        self,
        client: httpx.AsyncClient,
        stored: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        await db()[problem_source.EVENTS].insert_one(
            report(60, "keyboard_closed", user_id=stored)
        )

        async def down(issue: str, event: str) -> None:
            raise httpx.ConnectError("down")

        monkeypatch.setattr(problem_source, "read_steps", down)
        with as_caller(human(READ_SCOPE)):
            data = (await client.get(f"/backoffice/journeys/{stored}")).json()
        assert kinds(data["items"]) == ["problem"]
        assert data["steps_complete"] is False


class TestTelemetryIsKept:
    async def _send(
        self, client: httpx.AsyncClient, user: str, body: dict[str, Any]
    ) -> None:
        caller = human()
        caller.sub = user
        fastapi_app.dependency_overrides[dictation_routes.auth] = lambda: caller
        try:
            response = await client.post("/dictation/telemetry", json=body)
        finally:
            fastapi_app.dependency_overrides.pop(dictation_routes.auth, None)
        assert response.status_code == 204, response.text

    async def test_a_repeated_report_is_kept_once(
        self, client: httpx.AsyncClient, stored: str
    ) -> None:
        body = {"event": "dictation_route_poor", "event_id": "e-1", "route": "direct"}
        await self._send(client, stored, body)
        await self._send(client, stored, body)
        await self._send(client, stored, {"event": "log", "message": "x"})
        rows = await db()[journey_store.EVENTS].find({"user_id": stored}).to_list(9)
        assert [r["data"] for r in rows] == [{"route": "direct"}]

    async def test_a_dead_store_never_reaches_the_phone(
        self,
        client: httpx.AsyncClient,
        stored: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def broken(name: str) -> None:
            raise RuntimeError

        monkeypatch.setattr(journey_store, "collection", broken)
        await self._send(client, stored, {"event": "voice_to_keys", "state": "x"})
