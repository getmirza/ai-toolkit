"""Back-office problems page: reports of the error tracker plus failed tasks."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import httpx
import pytest
from pytest_httpx import HTTPXMock

from apps.backoffice import problem_source, problems
from server.config import Settings
from tests.unit.backoffice_support import (
    READ_SCOPE,
    UPDATE_SCOPE,
    api_key,
    as_caller,
    db,
    hours_ago,
    human,
    new_user,
    seed_task,
)

pytestmark = pytest.mark.unit
KEYBOARD = "app.getmirza.keyboard"


def event(
    text: str = "dictation_slow: text 12030 ms after letting go",
    *,
    problem: str | None = "dictation_slow",
    user: str = "u1",
    build: int = 280,
    hours: float = 1,
    environment: str = "production",
    kind: str = "default",
) -> dict[str, Any]:
    """Return one event as the tracker's project list gives it."""
    at = hours_ago(hours).isoformat()
    tags = {
        "environment": environment,
        "release": f"{KEYBOARD}@1.2.{build}+{build}",
        "user.id": user,
        "device": "SM-A145F",
    }
    if problem:
        tags["problem"] = problem
    return {
        "id": uuid4().hex,
        "groupID": "7",
        "type": kind,
        "title": text,
        "dateCreated": at,
        "dateReceived": at,
        "tags": [{"key": k, "value": v} for k, v in tags.items()],
        "contexts": {"os": {"version": "14"}},
        "entries": [],
    }


@pytest.fixture(autouse=True)
async def _clean(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[None]:
    monkeypatch.setattr(problem_source, "_last_sync", None)
    monkeypatch.setattr(Settings, "glitchtip_api_token", None)
    names = (
        problem_source.EVENTS,
        problem_source.SYNC,
        "backoffice_problem_decisions",
    )
    for name in names:
        await db()[name].delete_many({})
    yield
    for name in names:
        await db()[name].delete_many({})


async def store(*events: dict[str, Any]) -> None:
    rows = [problem_source.parse_event("mirza-qalam", e) for e in events]
    await db()[problem_source.EVENTS].insert_many([r for r in rows if r])


async def complete_since(hours: float) -> None:
    await db()[problem_source.SYNC].update_one(
        {"_id": "mirza-qalam"},
        {"$set": {"complete_since": hours_ago(hours)}},
        upsert=True,
    )


async def listed(client: httpx.AsyncClient, **params: object) -> dict[str, Any]:
    with as_caller(human(READ_SCOPE)):
        response = await client.get("/backoffice/problems", params=params)
    assert response.status_code == 200, response.text
    return {item["key"]: item for item in response.json()["items"]}


class TestParseEvent:
    def test_test_builds_and_second_copies_are_not_user_problems(self) -> None:
        assert (
            problem_source.parse_event("mirza-qalam", event(environment="debug"))
            is None
        )
        assert problem_source.parse_event("mirza-qalam", event(kind="error")) is None

    @pytest.mark.parametrize(
        ("told", "key"),
        [
            ("صدایی شنیده نشد", "app:dictation_failed.no_speech"),
            (
                "زمان دیکته‌ی آنلاین شما تمام شد. می‌توانید اشتراک بگیرید",
                "app:dictation_failed.no_credit",
            ),
            (
                "ارسال صدا نشد. اتصال وسط کار قطع شد.",
                "app:dictation_failed.connection",
            ),
            ("ارسال صدا نشد. وارد نشده‌اید", "app:dictation_failed.signed_out"),
            (
                "بازنویسی نشد و متن خام درج شد. اعتبار کافی نیست",
                "app:dictation_failed.raw_text",
            ),
            ("چیز تازه", "app:dictation_failed"),
        ],
    )
    def test_failed_dictation_is_split_by_what_the_person_saw(
        self, told: str, key: str
    ) -> None:
        row = problem_source.parse_event(
            "mirza-qalam",
            event(f"dictation_failed: {told}", problem="dictation_failed"),
        )
        assert row is not None
        assert row["key"] == key

    def test_crash_keeps_one_key_whatever_the_numbers(self) -> None:
        a, b = (
            problem_source.parse_event(
                "mirza-qalam",
                event(f"NullPointerException: at {n}", problem=None, kind="error"),
            )
            for n in (1, 22)
        )
        assert a is not None
        assert b is not None
        assert a["key"] == b["key"]
        assert a["kind"] == "crash"

    def test_wrong_phone_clock_never_puts_an_error_in_the_future(self) -> None:
        late = event()
        late["dateCreated"] = (datetime.now(UTC) + timedelta(days=400)).isoformat()
        row = problem_source.parse_event("mirza-qalam", late)
        assert row is not None
        assert row["at"] == row["received_at"]


class TestList:
    async def test_counts_people_not_only_events(
        self, client: httpx.AsyncClient
    ) -> None:
        await store(
            *(event(user="one") for _ in range(5)),
            event("x: y", problem="x", user="a"),
            event("x: y", problem="x", user="b"),
        )
        items = await listed(client)
        assert list(items) == ["app:x", "app:dictation_slow"]
        assert items["app:dictation_slow"]["count"] == 5
        assert items["app:dictation_slow"]["people"] == 1

    async def test_old_versions_only(self, client: httpx.AsyncClient) -> None:
        await store(event(build=207), event("x: y", problem="x", build=280))
        items = await listed(client)
        assert items["app:dictation_slow"]["in_newest"] is False
        assert items["app:x"]["in_newest"] is True

    async def test_test_versions_do_not_make_a_problem_old(
        self, client: httpx.AsyncClient
    ) -> None:
        tester = event("x: y", problem="x", build=282)
        for tag in tester["tags"]:
            if tag["key"] == "release":
                tag["value"] = f"{KEYBOARD}@1.2.15-alpha2+282"
        await store(event(build=280), tester)
        items = await listed(client)
        assert items["app:dictation_slow"]["in_newest"] is True
        assert items["app:x"]["in_newest"] is None  # on the test version only

    async def test_reports_without_a_person_are_counted_apart(
        self, client: httpx.AsyncClient
    ) -> None:
        nobody = event()
        nobody["tags"] = [t for t in nobody["tags"] if t["key"] != "user.id"]
        await store(event(), nobody)
        item = (await listed(client))["app:dictation_slow"]
        assert (item["people"], item["count"], item["unknown_count"]) == (1, 2, 1)

    async def test_trend_needs_a_full_period_before(
        self, client: httpx.AsyncClient
    ) -> None:
        await store(event(hours=2), event(hours=30))
        await complete_since(hours=30)
        assert (await listed(client, days=1))["app:dictation_slow"][
            "previous_count"
        ] is None
        await complete_since(hours=80)
        assert (await listed(client, days=1))["app:dictation_slow"][
            "previous_count"
        ] == 1

    @pytest.mark.usefixtures("cleanup")
    async def test_failed_task_is_listed_and_missing_credit_is_not(
        self, client: httpx.AsyncClient
    ) -> None:
        user = new_user()
        uid = await seed_task("OcrTask", user, status="error", error="Bad page: 7")
        await seed_task("OcrTask", user, status="error", error="insufficient_quota:1:2")
        items = await listed(client)
        assert items["task:ocr.Bad_page"]["people"] == 1
        assert not any("insufficient" in key for key in items)
        with as_caller(human(READ_SCOPE)):
            response = await client.get("/backoffice/problems/task:ocr.Bad_page/people")
        assert response.json()["recent"][0]["task_uid"] == uid
        assert response.json()["people"][0]["user_id"] == user


class TestSurfaces:
    """Keyboard problems and bot problems never share a line or a number."""

    @pytest.mark.usefixtures("cleanup")
    async def test_one_failure_on_both_is_two_lines_with_their_own_people(
        self, client: httpx.AsyncClient
    ) -> None:
        typist, stranger, bot_user = new_user(), new_user(), new_user()
        await store(event(user=typist))
        live = {"realtime": True, "attempt_id": "a"}
        for user, meta in (
            (typist, live),
            (stranger, live),
            (new_user(), {"realtime": True}),  # a meeting
            (typist, {**live, "attempt_mode": "segments"}),  # Qalam's recorder
            (typist, {"platform": "telegram", "client": "bot"}),
            (bot_user, {"platform": "bale", "client": "bot"}),
        ):
            await seed_task(
                "TranscribeTask", user, status="error", error="Zqx: 1", meta_data=meta
            )
        key = "task:transcribe.Zqx"
        with as_caller(human(READ_SCOPE)):
            data = (await client.get("/backoffice/problems")).json()
            bot = await client.get(f"/backoffice/problems/{key}/people?surface=bot")
        lines = {i["surface"]: i for i in data["items"] if i["key"] == key}
        assert {s: i["people"] for s, i in lines.items()} == {
            "keyboard": 1,
            "other": 3,  # meeting, recorder, a person not known to have the keyboard
            "bot": 2,
        }
        assert lines["keyboard"]["apps"] == ["keyboard"]
        assert {p["user_id"] for p in bot.json()["people"]} == {typist, bot_user}

    @pytest.mark.usefixtures("cleanup")
    async def test_a_failed_rewrite_is_a_keyboard_problem(
        self, client: httpx.AsyncClient
    ) -> None:
        await seed_task(
            "promptic",
            new_user(),
            status="error",
            error="zq_rewrite",
            prompt_name="keyboard_rewrite",
            meta_data={"client": "qalam", "source": "dictation"},
        )
        item = (await listed(client))["task:promptic.zq_rewrite"]
        assert item["surface"] == "keyboard"

    async def test_new_on_the_keyboard_though_old_in_qalam(
        self, client: httpx.AsyncClient
    ) -> None:
        old = event(hours=20)
        old["tags"][1]["value"] = "app.getmirza.qalam@1.0.1+10"
        await store(old, event(hours=1))
        await complete_since(hours=24 * 29)
        with as_caller(human(READ_SCOPE)):
            items = (await client.get("/backoffice/problems")).json()["items"]
        first = {i["surface"]: datetime.fromisoformat(i["first_seen"]) for i in items}
        assert first["keyboard"] - first["other"] > timedelta(hours=18)

    @pytest.mark.parametrize(
        ("source", "app", "surface"),
        [
            ("app", "keyboard", "keyboard"),
            ("app", "qalam", "other"),
            ("app", "unknown", "other"),
            ("server", "mirza-bot", "bot"),
            ("server", "saas", "server"),
            ("task", "telegram", "bot"),
            ("task", "web", "other"),
        ],
    )
    def test_every_source_has_one_surface(
        self, source: str, app: str, surface: str
    ) -> None:
        assert problems.surface_of({"source": source, "app": app}) == surface


class TestDecision:
    async def decide(
        self, client: httpx.AsyncClient, state: str | None, key: str
    ) -> httpx.Response:
        with as_caller(human(READ_SCOPE, UPDATE_SCOPE)):
            return await client.put(
                f"/backoffice/problems/{key}/decision",
                json={"state": state, "note": "یادداشت"},
            )

    async def test_is_kept_changed_and_taken_back(
        self, client: httpx.AsyncClient
    ) -> None:
        await store(event())
        key = "app:dictation_slow"
        for state in ("later", "fix"):
            assert (await self.decide(client, state, key)).status_code == 200
            decision = (await listed(client))[key]["decision"]
            assert decision["state"] == state
            assert decision["note"] == "یادداشت"
        assert (await self.decide(client, None, key)).status_code == 200
        assert (await listed(client))[key]["decision"] is None

    async def test_fixed_comes_back_only_from_a_newer_version(
        self, client: httpx.AsyncClient
    ) -> None:
        key = "app:dictation_slow"
        # 275 is out when it is decided, though this problem was not seen on it.
        await store(event(build=273), event("x: y", problem="x", build=275))
        await self.decide(client, "fixed", key)
        later = event(build=275)
        later["dateCreated"] = later["dateReceived"] = datetime.now(UTC).isoformat()
        await store(later)
        assert (await listed(client))[key]["came_back"] is False
        newer = event(build=280)
        newer["dateCreated"] = newer["dateReceived"] = datetime.now(UTC).isoformat()
        await store(newer)
        assert (await listed(client))[key]["came_back"] is True

    async def test_needs_a_person_with_the_update_scope(
        self, client: httpx.AsyncClient
    ) -> None:
        url = "/backoffice/problems/app:x/decision"
        for caller in (human(READ_SCOPE), human(), api_key("admin:ai/*")):
            with as_caller(caller):
                response = await client.put(url, json={"state": "fix"})
            assert response.status_code == 403
        with as_caller(human()):
            assert (await client.get("/backoffice/problems")).status_code == 403
        with as_caller(api_key("admin:ai/*")):
            response = await client.get("/backoffice/problems/app:x/people")
        assert response.status_code == 403


class TestSync:
    @pytest.fixture(autouse=True)
    def _token(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(Settings, "glitchtip_api_token", "t")
        monkeypatch.setattr(Settings, "glitchtip_api_url", "https://tracker.test/api/0")
        monkeypatch.setattr(problem_source, "SERVER_PROJECTS", ())

    async def test_reads_every_page_once_then_only_what_is_new(
        self, httpx_mock: HTTPXMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base = "https://tracker.test/api/0/projects/mahdi/mirza-qalam/events/"
        new, old = event(hours=1), event(hours=9)
        link = {"Link": f'<{base}?cursor=2>; rel="next"; results="true"'}
        httpx_mock.add_response(url=f"{base}?limit=100", json=[new], headers=link)
        httpx_mock.add_response(url=f"{base}?cursor=2", json=[old])
        await problem_source.sync()
        await problem_source.sync()  # within two minutes: no request
        assert len(httpx_mock.get_requests()) == 2

        monkeypatch.setattr(problem_source, "_last_sync", None)
        newest = event(hours=0.5)
        httpx_mock.add_response(
            url=f"{base}?limit=100", json=[newest, new, old], headers=link
        )
        await problem_source.sync()
        assert len(httpx_mock.get_requests()) == 3
        assert await db()[problem_source.EVENTS].count_documents({}) == 3
        since = (await problem_source.complete_since())["mirza-qalam"]
        assert since < hours_ago(24 * 29)

    async def test_tracker_down_still_shows_what_is_stored(
        self, client: httpx.AsyncClient, httpx_mock: HTTPXMock
    ) -> None:
        await store(event())
        httpx_mock.add_exception(httpx.ConnectError("down"))
        with as_caller(human(READ_SCOPE)):
            data = (await client.get("/backoffice/problems")).json()
            again = (await client.get("/backoffice/problems")).json()
        assert data["sync"]["failed"] == again["sync"]["failed"] == ["mirza-qalam"]
        assert len(data["items"]) == 1
        assert len(httpx_mock.get_requests()) == 1  # a dead tracker is not asked again

    @pytest.mark.parametrize(
        ("limit", "value"), [("MAX_PAGES", 1), ("READ_LIMIT_S", -1.0)]
    )
    async def test_a_history_too_long_to_read_is_kept_and_said(
        self,
        limit: str,
        value: float,
        client: httpx.AsyncClient,
        httpx_mock: HTTPXMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(problem_source, limit, value)
        httpx_mock.add_response(
            json=[event(hours=1), event(hours=5)],
            headers={"Link": '<https://tracker.test/2>; rel="next"; results="true"'},
        )
        with as_caller(human(READ_SCOPE)):
            data = (await client.get("/backoffice/problems")).json()
        assert data["truncated"] is True
        assert data["items"][0]["first_seen"] is None
        assert data["items"][0]["previous_count"] is None

    async def test_steps_of_a_stored_report(
        self, client: httpx.AsyncClient, httpx_mock: HTTPXMock
    ) -> None:
        report = event()
        await store(report)
        crumb = {"timestamp": hours_ago(1).isoformat(), "data": {}}
        report["entries"] = [
            {
                "type": "breadcrumbs",
                "data": {
                    "values": [
                        {**crumb, "category": "ui.lifecycle", "message": "noise"},
                        {**crumb, "category": "action", "message": "app_open"},
                    ]
                },
            }
        ]
        httpx_mock.add_response(json=report)
        with as_caller(human(READ_SCOPE)):
            found = await client.get(f"/backoffice/problems/steps/{report['id']}")
            absent = await client.get(f"/backoffice/problems/steps/{uuid4().hex}")
        assert [s["text"] for s in found.json()["steps"]] == ["app_open"]
        assert absent.status_code == 404


def test_day_labels_follow_tehran() -> None:
    start = datetime(2026, 12, 30, 21, 0, tzinfo=UTC)  # already the 31st in Tehran
    assert problems.day_labels(start, start + timedelta(hours=25)) == [
        "2026-12-31",
        "2027-01-01",
    ]
