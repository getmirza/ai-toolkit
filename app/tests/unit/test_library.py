"""The user's library: one source per client_ref, a changes feed that never skips."""

import uuid
from datetime import UTC, datetime

import httpx
import pytest
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from pydantic import ValidationError
from pymongo.errors import DuplicateKeyError
from usso import UserData

from apps.library import routes, services
from apps.library.models import Library, Source, SourceEvent
from apps.library.schemas import EventCreate, SourceUpsert
from server.server import app as fastapi_app

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.fixture
def who() -> tuple[str, str]:
    """Give a user nobody else shares, so tests never see each other's rows."""
    suffix = uuid.uuid4().hex[:10]
    return f"tenant-{suffix}", f"user-{suffix}"


def ref(n: int) -> str:
    return f"rec-{n:04d}-{uuid.uuid4().hex[:6]}"


class TestLibraries:
    async def test_main_library_is_made_once(self, db: None, who: tuple[str, str]):
        first = await services.ensure_default_library(*who)
        second = await services.ensure_default_library(*who)
        assert first.uid == second.uid
        assert first.is_default
        assert first.name == "کتابخانهٔ اصلی"

    async def test_main_first_then_the_others(self, db: None, who: tuple[str, str]):
        await services.create_library(*who, "دورهٔ حمیدی")
        rows = await services.list_libraries(*who)
        assert [r.is_default for r in rows] == [True, False]
        assert rows[1].name == "دورهٔ حمیدی"

    async def test_rename_and_archive(self, db: None, who: tuple[str, str]):
        course = await services.create_library(*who, "قدیمی")
        await services.patch_library(*who, course.uid, name="جدید", archived=True)
        assert [r.name for r in await services.list_libraries(*who)] == [
            "کتابخانهٔ اصلی"
        ]
        with_archived = await services.list_libraries(*who, include_archived=True)
        assert {r.name for r in with_archived} == {"کتابخانهٔ اصلی", "جدید"}

    async def test_main_library_cannot_be_archived(
        self, db: None, who: tuple[str, str]
    ):
        main = await services.ensure_default_library(*who)
        with pytest.raises(BaseHTTPException) as caught:
            await services.patch_library(*who, main.uid, name=None, archived=True)
        assert caught.value.status_code == 409

    async def test_nobody_reaches_another_users_library(
        self, db: None, who: tuple[str, str]
    ):
        mine = await services.create_library(*who, "من")
        stranger = (who[0], who[1] + "-other")
        with pytest.raises(BaseHTTPException) as caught:
            await services.get_library(*stranger, mine.uid)
        assert caught.value.status_code == 404


class TestUpsert:
    async def test_same_ref_makes_one_source(self, db: None, who: tuple[str, str]):
        r = ref(1)
        first, created1 = await services.upsert_by_ref(
            *who, r, SourceUpsert(title="جلسه", duration_ms=5000)
        )
        second, created2 = await services.upsert_by_ref(
            *who, r, SourceUpsert(title="جلسه")
        )
        assert (created1, created2) == (True, False)
        assert first.uid == second.uid
        assert await Source.find({"user_id": who[1], "client_ref": r}).count() == 1

    async def test_new_source_lands_in_main_library_as_local_only(
        self, db: None, who: tuple[str, str]
    ):
        main = await services.ensure_default_library(*who)
        source, _ = await services.upsert_by_ref(*who, ref(2), SourceUpsert())
        assert source.library_id == main.uid
        assert source.state == "local_only"
        assert source.kind == "recording"
        assert source.origin == "app"

    async def test_update_changes_only_what_is_sent(
        self, db: None, who: tuple[str, str]
    ):
        r = ref(3)
        await services.upsert_by_ref(
            *who, r, SourceUpsert(title="اول", duration_ms=9000, language="fa")
        )
        changed, _ = await services.upsert_by_ref(
            *who, r, SourceUpsert(state="text_ready")
        )
        assert changed.title == "اول"
        assert changed.duration_ms == 9000
        assert changed.state == "text_ready"

    async def test_created_event_is_recorded_with_the_trace(
        self, db: None, who: tuple[str, str]
    ):
        trace = str(uuid.uuid4())
        source, _ = await services.upsert_by_ref(
            *who, ref(4), SourceUpsert(), trace_id=trace
        )
        events = await services.list_events(*who, source.uid)
        assert [e.type for e in events] == ["created"]
        assert events[0].trace_id == trace

    async def test_moving_to_another_library_is_an_event(
        self, db: None, who: tuple[str, str]
    ):
        r = ref(5)
        target = await services.create_library(*who, "پروژه")
        source, _ = await services.upsert_by_ref(*who, r, SourceUpsert())
        moved, _ = await services.upsert_by_ref(
            *who, r, SourceUpsert(library_id=target.uid)
        )
        assert moved.library_id == target.uid
        types = [e.type for e in await services.list_events(*who, source.uid)]
        assert types == ["created", "moved"]

    async def test_archived_or_foreign_library_is_refused(
        self, db: None, who: tuple[str, str]
    ):
        old = await services.create_library(*who, "قدیمی")
        await services.patch_library(*who, old.uid, name=None, archived=True)
        with pytest.raises(BaseHTTPException) as archived:
            await services.upsert_by_ref(*who, ref(6), SourceUpsert(library_id=old.uid))
        assert archived.value.status_code == 409
        with pytest.raises(BaseHTTPException) as foreign:
            await services.upsert_by_ref(
                *who, ref(7), SourceUpsert(library_id="not-mine")
            )
        assert foreign.value.status_code == 404

    async def test_nothing_is_saved_when_the_library_is_refused(
        self, db: None, who: tuple[str, str]
    ):
        r = ref(8)
        with pytest.raises(BaseHTTPException):
            await services.upsert_by_ref(*who, r, SourceUpsert(library_id="x"))
        assert await Source.find({"user_id": who[1], "client_ref": r}).count() == 0


class TestLinkUrlAndOrigin:
    async def test_a_link_keeps_its_url_and_origin(
        self, db: None, who: tuple[str, str]
    ):
        source, _ = await services.upsert_by_ref(
            *who,
            ref(60),
            SourceUpsert(
                kind="link", url="https://example.com/a?b=1", origin="metafeed"
            ),
        )
        view = services.source_view(source)
        assert view.url == "https://example.com/a?b=1"
        assert view.origin == "metafeed"

    async def test_update_without_url_keeps_the_url(
        self, db: None, who: tuple[str, str]
    ):
        r = ref(61)
        await services.upsert_by_ref(
            *who, r, SourceUpsert(kind="link", url="http://example.com/x")
        )
        changed, _ = await services.upsert_by_ref(*who, r, SourceUpsert(title="نو"))
        assert changed.url == "http://example.com/x"
        assert changed.title == "نو"

    async def test_update_can_change_the_url(self, db: None, who: tuple[str, str]):
        r = ref(62)
        await services.upsert_by_ref(*who, r, SourceUpsert(url="https://a.example/"))
        changed, _ = await services.upsert_by_ref(
            *who, r, SourceUpsert(url="https://b.example/")
        )
        assert changed.url == "https://b.example/"

    async def test_update_never_changes_the_origin(
        self, db: None, who: tuple[str, str]
    ):
        r = ref(63)
        await services.upsert_by_ref(*who, r, SourceUpsert(origin="metafeed"))
        changed, _ = await services.upsert_by_ref(*who, r, SourceUpsert(origin="web"))
        assert changed.origin == "metafeed"

    async def test_origin_stays_app_when_not_sent(self, db: None, who: tuple[str, str]):
        source, _ = await services.upsert_by_ref(*who, ref(64), SourceUpsert())
        assert source.origin == "app"
        assert source.url is None

    @pytest.mark.parametrize(
        "bad",
        [
            "ftp://example.com/f",
            "javascript:alert(1)",
            "file:///etc/passwd",
            "example.com",
            "https://",
            "https://example.com/" + "a" * 2000,
        ],
    )
    def test_bad_urls_are_refused(self, bad: str):
        with pytest.raises(ValidationError):
            SourceUpsert(url=bad)

    @pytest.mark.parametrize("bad", ["backfill", "telegram", "bale"])
    def test_server_only_origins_are_refused(self, bad: str):
        with pytest.raises(ValidationError):
            SourceUpsert(origin=bad)  # type: ignore[arg-type]

    async def test_backfill_origin_is_422_over_http(self, client: httpx.AsyncClient):
        fastapi_app.dependency_overrides[routes.auth] = lambda: UserData(
            sub="u-o422", tenant_id="t-o422"
        )
        try:
            response = await client.put(
                f"/library/sources/by-ref/{ref(66)}", json={"origin": "backfill"}
            )
        finally:
            fastapi_app.dependency_overrides.pop(routes.auth, None)
        assert response.status_code == 422

    def test_a_url_of_2000_characters_is_fine(self):
        url = "https://example.com/" + "a" * (2000 - len("https://example.com/"))
        assert SourceUpsert(url=url).url == url

    async def test_a_bad_url_is_422_over_http(self, client: httpx.AsyncClient):
        fastapi_app.dependency_overrides[routes.auth] = lambda: UserData(
            sub="u-422", tenant_id="t-422"
        )
        try:
            response = await client.put(
                f"/library/sources/by-ref/{ref(65)}", json={"url": "ftp://x.example/"}
            )
        finally:
            fastapi_app.dependency_overrides.pop(routes.auth, None)
        assert response.status_code == 422


class TestChanges:
    async def _five(self, who: tuple[str, str]) -> list[str]:
        refs = []
        for n in range(5):
            r = ref(100 + n)
            refs.append(r)
            await services.upsert_by_ref(*who, r, SourceUpsert(title=f"s{n}"))
        return refs

    async def test_pages_walk_every_change_once(self, db: None, who: tuple[str, str]):
        await self._five(who)
        seen: list[str] = []
        cursor = None
        for _ in range(10):
            page = await services.changes(*who, since=cursor, limit=2)
            seen += [item.title for item in page.items]
            cursor = page.next_cursor
            if not page.has_more:
                break
        assert seen == [f"s{n}" for n in range(5)]

    async def test_reading_from_the_end_gives_nothing_new(
        self, db: None, who: tuple[str, str]
    ):
        await self._five(who)
        page = await services.changes(*who, limit=500)
        again = await services.changes(*who, since=page.next_cursor)
        assert again.items == []
        assert again.has_more is False

    async def test_a_later_change_shows_up_after_the_cursor(
        self, db: None, who: tuple[str, str]
    ):
        refs = await self._five(who)
        page = await services.changes(*who, limit=500)
        await services.upsert_by_ref(*who, refs[2], SourceUpsert(title="تازه"))
        news = await services.changes(*who, since=page.next_cursor)
        assert [i.title for i in news.items] == ["تازه"]

    async def test_deleted_sources_are_in_the_feed(
        self, db: None, who: tuple[str, str]
    ):
        refs = await self._five(who)
        page = await services.changes(*who, limit=500)
        victim = next(i for i in page.items if i.client_ref == refs[0])
        await services.delete_source(*who, victim.id)
        news = await services.changes(*who, since=page.next_cursor)
        assert [(i.id, i.deleted) for i in news.items] == [(victim.id, True)]

    async def test_filter_by_library(self, db: None, who: tuple[str, str]):
        other = await services.create_library(*who, "ب")
        await services.upsert_by_ref(*who, ref(1), SourceUpsert(title="main"))
        await services.upsert_by_ref(
            *who, ref(2), SourceUpsert(title="other", library_id=other.uid)
        )
        page = await services.changes(*who, library_id=other.uid)
        assert [i.title for i in page.items] == ["other"]

    async def test_users_do_not_see_each_others_changes(
        self, db: None, who: tuple[str, str]
    ):
        await self._five(who)
        stranger = (who[0], who[1] + "-other")
        assert (await services.changes(*stranger)).items == []

    async def test_a_broken_cursor_is_a_clear_error(
        self, db: None, who: tuple[str, str]
    ):
        with pytest.raises(BaseHTTPException) as caught:
            await services.changes(*who, since="not-a-cursor!")
        assert caught.value.status_code == 422


class TestDeleteAndEvents:
    async def test_delete_keeps_the_row_and_says_so(
        self, db: None, who: tuple[str, str]
    ):
        source, _ = await services.upsert_by_ref(*who, ref(9), SourceUpsert())
        await services.delete_source(*who, source.uid)
        await services.delete_source(*who, source.uid)  # twice is fine
        row = await Source.find_one({"uid": source.uid})
        assert row is not None
        assert row.is_deleted
        assert row.deleted_at is not None
        types = [e.type for e in await services.list_events(*who, source.uid)]
        assert types == ["created", "deleted"]

    async def test_rename_keeps_a_story_and_refuses_a_removed_one(
        self, db: None, who: tuple[str, str]
    ):
        source, _ = await services.upsert_by_ref(*who, ref(9), SourceUpsert())
        renamed = await services.rename_source(*who, source.uid, "نام تازه")
        assert renamed.title == "نام تازه"
        types = [e.type for e in await services.list_events(*who, source.uid)]
        assert types == ["created", "edited"]
        await services.delete_source(*who, source.uid)
        with pytest.raises(BaseHTTPException) as caught:
            await services.rename_source(*who, source.uid, "دیگر")
        assert caught.value.status_code == 404

    async def test_the_app_still_having_it_brings_it_back(
        self, db: None, who: tuple[str, str]
    ):
        r = ref(10)
        source, _ = await services.upsert_by_ref(*who, r, SourceUpsert())
        await services.delete_source(*who, source.uid)
        back, created = await services.upsert_by_ref(*who, r, SourceUpsert())
        assert created is False
        assert back.is_deleted is False
        types = [e.type for e in await services.list_events(*who, source.uid)]
        assert types == ["created", "deleted", "recovered"]

    async def test_client_events_are_appended_in_order(
        self, db: None, who: tuple[str, str]
    ):
        source, _ = await services.upsert_by_ref(*who, ref(11), SourceUpsert())
        await services.add_event(*who, source.uid, EventCreate(type="uploaded"))
        await services.add_event(
            *who,
            source.uid,
            EventCreate(type="text_failed", result="fail", reason="timeout"),
        )
        events = await services.list_events(*who, source.uid)
        assert [e.type for e in events] == ["created", "uploaded", "text_failed"]
        assert events[-1].reason == "timeout"

    async def test_nobody_adds_events_to_another_users_source(
        self, db: None, who: tuple[str, str]
    ):
        source, _ = await services.upsert_by_ref(*who, ref(12), SourceUpsert())
        stranger = (who[0], who[1] + "-other")
        with pytest.raises(BaseHTTPException) as caught:
            await services.add_event(*stranger, source.uid, EventCreate(type="opened"))
        assert caught.value.status_code == 404
        assert await SourceEvent.find({"source_id": source.uid}).count() == 1

    async def test_a_source_holds_addresses_not_content(
        self, db: None, who: tuple[str, str]
    ):
        source, _ = await services.upsert_by_ref(
            *who, ref(13), SourceUpsert(media_ref="media://f/abc")
        )
        view = services.source_view(source)
        assert view.media_ref == "media://f/abc"
        assert "text" not in view.model_dump()


class TestRoutes:
    @pytest.fixture
    def as_user(self, who: tuple[str, str]):
        fastapi_app.dependency_overrides[routes.auth] = lambda: UserData(
            sub=who[1], tenant_id=who[0]
        )
        yield
        fastapi_app.dependency_overrides.pop(routes.auth, None)

    async def test_put_get_changes_delete(
        self, client: httpx.AsyncClient, as_user: None
    ):
        r = ref(20)
        created = await client.put(
            f"/library/sources/by-ref/{r}", json={"title": "جلسه", "kind": "recording"}
        )
        again = await client.put(f"/library/sources/by-ref/{r}", json={})
        assert (created.status_code, again.status_code) == (201, 200)
        assert created.json()["id"] == again.json()["id"]

        feed = await client.get("/library/sources/changes")
        assert [i["title"] for i in feed.json()["items"]] == ["جلسه"]

        one = await client.get(f"/library/sources/{created.json()['id']}")
        assert one.json()["client_ref"] == r

        gone = await client.delete(f"/library/sources/{created.json()['id']}")
        assert gone.status_code == 204
        after = await client.get(
            "/library/sources/changes", params={"since": feed.json()["next_cursor"]}
        )
        assert [i["deleted"] for i in after.json()["items"]] == [True]

    async def test_changes_is_not_taken_for_a_source_id(
        self, client: httpx.AsyncClient, as_user: None
    ):
        response = await client.get("/library/sources/changes")
        assert response.status_code == 200

    async def test_bad_client_ref_is_refused(
        self, client: httpx.AsyncClient, as_user: None
    ):
        response = await client.put("/library/sources/by-ref/x", json={})
        assert response.status_code == 422

    async def test_libraries_list_and_create(
        self, client: httpx.AsyncClient, as_user: None
    ):
        made = await client.post("/library/libraries", json={"name": "دوره"})
        assert made.status_code == 201
        listing = await client.get("/library/libraries")
        assert [x["is_default"] for x in listing.json()] == [True, False]

    async def test_without_login_nothing_opens(self, client: httpx.AsyncClient):
        response = await client.get("/library/sources/changes")
        assert response.status_code in (401, 403)


class TestRaces:
    async def test_two_first_requests_at_once_make_one_source(
        self, db: None, who: tuple[str, str], monkeypatch: pytest.MonkeyPatch
    ):
        r = ref(30)
        real_insert = Source.insert
        calls = {"n": 0}

        async def losing_insert(self: Source, *args: object, **kwargs: object):
            """Let a rival win the race: it inserts first, then ours collides."""
            calls["n"] += 1
            if calls["n"] == 1:
                rival = Source(
                    tenant_id=self.tenant_id,
                    user_id=self.user_id,
                    library_id=self.library_id,
                    kind="recording",
                    origin="app",
                    client_ref=self.client_ref,
                    title="rival",
                )
                await real_insert(rival)
                raise DuplicateKeyError("duplicate")
            return await real_insert(self, *args, **kwargs)

        monkeypatch.setattr(Source, "insert", losing_insert)
        source, created = await services.upsert_by_ref(
            *who, r, SourceUpsert(title="ours")
        )
        assert created is False
        assert source.title == "ours"
        assert await Source.find({"user_id": who[1], "client_ref": r}).count() == 1

    async def test_two_first_uses_leave_one_main_library(
        self, db: None, who: tuple[str, str], monkeypatch: pytest.MonkeyPatch
    ):
        first = await services.ensure_default_library(*who)
        real_find_one = Library.find_one
        calls = {"n": 0}

        async def nothing() -> None:
            """Look like a first look that found nothing (the rival's insert is not seen yet)."""
            return None

        def blind_once(*args: object, **kwargs: object) -> object:
            calls["n"] += 1
            return nothing() if calls["n"] == 1 else real_find_one(*args, **kwargs)

        monkeypatch.setattr(Library, "find_one", staticmethod(blind_once))
        again = await services.ensure_default_library(*who)
        mains = await Library.find({
            "tenant_id": who[0],
            "user_id": who[1],
            "is_default": True,
        }).to_list()
        assert [m.uid for m in mains] == [first.uid] == [again.uid]


class TestMoreRoutes:
    @pytest.fixture
    def as_user(self, who: tuple[str, str]):
        fastapi_app.dependency_overrides[routes.auth] = lambda: UserData(
            sub=who[1], tenant_id=who[0]
        )
        yield
        fastapi_app.dependency_overrides.pop(routes.auth, None)

    async def test_events_can_be_added_and_read(
        self, client: httpx.AsyncClient, as_user: None
    ):
        made = await client.put(f"/library/sources/by-ref/{ref(40)}", json={})
        sid = made.json()["id"]
        added = await client.post(
            f"/library/sources/{sid}/events", json={"type": "uploaded"}
        )
        assert added.status_code == 201
        story = await client.get(f"/library/sources/{sid}/events")
        assert [e["type"] for e in story.json()] == ["created", "uploaded"]

    async def test_a_library_can_be_renamed_and_archived_over_http(
        self, client: httpx.AsyncClient, as_user: None
    ):
        made = await client.post("/library/libraries", json={"name": "قدیم"})
        lid = made.json()["id"]
        patched = await client.patch(
            f"/library/libraries/{lid}", json={"name": "جدید", "archived": True}
        )
        assert patched.json()["name"] == "جدید"
        assert patched.json()["archived"] is True

    async def test_a_given_creation_time_is_kept(self, db: None, who: tuple[str, str]):
        when = datetime(2026, 5, 1, 8, 30, tzinfo=UTC)
        source, _ = await services.upsert_by_ref(
            *who, ref(41), SourceUpsert(created_at=when)
        )
        assert source.created_at == when

    async def test_a_client_event_keeps_its_own_time(
        self, db: None, who: tuple[str, str]
    ):
        source, _ = await services.upsert_by_ref(*who, ref(42), SourceUpsert())
        when = datetime(2026, 5, 1, 9, 0, tzinfo=UTC)
        event = await services.add_event(
            *who, source.uid, EventCreate(type="opened", at=when)
        )
        assert event.at == when

    async def test_task_refs_are_kept(self, db: None, who: tuple[str, str]):
        from apps.library.schemas import TaskRef

        r = ref(43)
        await services.upsert_by_ref(*who, r, SourceUpsert())
        changed, _ = await services.upsert_by_ref(
            *who, r, SourceUpsert(task_refs=[TaskRef(kind="transcribe", uid="t-1")])
        )
        assert [t.uid for t in changed.task_refs] == ["t-1"]
