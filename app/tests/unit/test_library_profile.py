"""Interest profile built from the library: origins, counts, topics, privacy, cost caps."""

import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from apps.library import profile
from apps.library.models import LibraryProfile, ProfileLlmCall, Source
from apps.library.schemas import ForwardFrom, TaskRef
from apps.transcribe.models import TranscribeTask
from apps.webpage.models import WebpageTask

pytestmark = pytest.mark.unit

T0 = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)
SECRET = "راز-خصوصی-متن-کامل-که-نباید-ذخیره-شود"


@pytest.fixture(autouse=True)
async def _no_client_ref_index(db: None) -> None:
    """Drop the client_ref unique index: mongomock ignores its partial filter."""
    collection = Source.get_pymongo_collection()
    for name, spec in (await collection.index_information()).items():
        if any(key == "client_ref" for key, _ in spec["key"]):
            await collection.drop_index(name)


@pytest.fixture
def who() -> tuple[str, str]:
    """Give a user nobody else shares."""
    suffix = uuid.uuid4().hex[:12]
    return f"tenant-{suffix}", f"user-{suffix}"


async def add(who: tuple[str, str], *, day: int = 0, **fields: Any) -> Source:
    """Insert a source created ``day`` days after T0."""
    when = T0 + timedelta(days=day)
    source = Source(
        tenant_id=who[0],
        user_id=who[1],
        library_id="lib",
        kind=fields.pop("kind", "link"),
        origin=fields.pop("origin", "telegram"),
        **fields,
    )
    await source.insert()
    await Source.get_pymongo_collection().update_one(
        {"uid": source.uid}, {"$set": {"created_at": when, "updated_at": when}}
    )
    return (await Source.find_one({"uid": source.uid})) or source


class FakeLlm:
    """Answer with fixed topics; count calls and remember prompts."""

    def __init__(self, *, fail: bool = False, cost: float = 0.001) -> None:
        self.fail = fail
        self.cost = cost
        self.calls = 0
        self.prompts: list[str] = []

    async def complete(self, system: str, user: str) -> profile.LlmReply:
        self.calls += 1
        self.prompts.append(user)
        if self.fail:
            raise ConnectionError
        text = json.dumps({
            "topics": [
                {"label": "ایجنت‌ها", "weight": 0.9, "items": [1, 2, 99]},
                {"label": "استارتاپ", "weight": 0.4, "items": [3]},
            ]
        })
        return profile.LlmReply(text, "fake-model", 1000, 100, self.cost)


async def three_links(who: tuple[str, str]) -> list[Source]:
    return [
        await add(who, day=0, url="https://youtube.com/watch?v=abcdefghijk", title="a"),
        await add(who, day=1, url="https://x.com/Karpathy/status/1", title="b"),
        await add(who, day=1, url="https://blog.acme.org/post", title="c"),
    ]


class TestOrigins:
    def test_x_status_gives_an_account(self):
        origin = profile.origin_of_url("https://x.com/Karpathy/status/123")
        assert origin == profile.Origin("x_account", "karpathy")

    def test_x_reserved_path_gives_nothing(self):
        assert profile.origin_of_url("https://x.com/i/status/1") is None

    def test_telegram_link_gives_a_channel(self):
        origin = profile.origin_of_url("https://t.me/somechannel/55")
        assert origin == profile.Origin("telegram_channel", "somechannel")

    def test_bale_link_gives_a_channel(self):
        assert profile.origin_of_url("https://ble.ir/chan/3").type == "bale_channel"

    def test_example_com_is_ignored(self):
        assert profile.origin_of_url("https://example.com/a") is None
        assert profile.is_ignored_url("https://sub.example.com/a")

    def test_plain_domain_drops_www(self):
        origin = profile.origin_of_url("https://www.anthropic.com/news/x")
        assert origin == profile.Origin("domain", "anthropic.com")

    def test_video_platforms_are_not_domains(self):
        assert profile.origin_of_url("https://youtube.com/watch?v=abcdefghijk") is None
        assert profile.origin_of_url("https://instagram.com/p/1") is None

    def test_youtube_channel_link_gives_a_channel(self):
        origin = profile.origin_of_url("https://www.youtube.com/@SomeOne/videos")
        assert origin == profile.Origin("youtube_channel", "@someone")

    def test_youtube_video_id(self):
        assert profile.youtube_video_id("https://youtu.be/abcdefghijk") == "abcdefghijk"
        assert profile.youtube_video_id("https://x.com/a/status/1") is None

    async def test_forward_from_channel(self, who):
        source = await add(
            who,
            kind="text",
            origin="telegram",
            forward_from=ForwardFrom(kind="channel", username="@NewsCh", title="اخبار"),
        )
        assert profile.origins_of(source) == [
            profile.Origin("telegram_channel", "newsch", "اخبار")
        ]

    async def test_forward_from_person_gives_nothing(self, who):
        source = await add(
            who, kind="text", forward_from=ForwardFrom(kind="user", id="5")
        )
        assert profile.origins_of(source) == []


class TestCounting:
    async def test_content_inputs_and_distinct_days(self, who):
        await three_links(who)
        await add(who, kind="voice", duration_ms=30_000)  # short voice: not content
        await add(who, kind="recording", duration_ms=180_000, day=2)
        await add(who, url="https://example.com/x")  # test data
        await add(who, day=5, url="https://github.com/a/b", is_deleted=True)
        await add(who, kind="link", origin="metafeed", url="https://github.com/c")
        facts = profile.collect_facts(await Source.find({"user_id": who[1]}).to_list())
        assert len(facts.inputs) == 4
        assert facts.distinct_days == 3
        assert facts.last_input_at == T0 + timedelta(days=2)
        assert facts.youtube_video_ids == ["abcdefghijk"]
        by_type = {(s.type, s.handle) for s in facts.sources}
        assert by_type == {("x_account", "karpathy"), ("domain", "blog.acme.org")}

    async def test_sources_are_ranked_with_evidence(self, who):
        for day in range(3):
            await add(who, day=day, url=f"https://x.com/a/status/{day}")
        await add(who, url="https://x.com/b/status/1")
        facts = profile.collect_facts(await Source.find({"user_id": who[1]}).to_list())
        assert [(s.handle, s.count) for s in facts.sources] == [("a", 3), ("b", 1)]
        assert len(facts.sources[0].evidence) == 3


class TestBuild:
    async def test_below_threshold_builds_without_a_model_call(self, who):
        await add(who, url="https://github.com/a/b")
        llm = FakeLlm()
        report = await profile.run(mode="run", user_id=who[1], llm=llm)
        stored = await LibraryProfile.find_one({"user_id": who[1]})
        assert llm.calls == 0
        assert report.users_built == 1 and report.users_eligible == 0
        assert stored.topics == [] and stored.llm is None
        assert stored.content_inputs == 1

    async def test_topics_from_one_call_with_evidence_uids(self, who):
        sources = await three_links(who)
        llm = FakeLlm()
        report = await profile.run(mode="run", user_id=who[1], llm=llm)
        stored = await LibraryProfile.find_one({"user_id": who[1]})
        assert llm.calls == 1 and report.llm_calls == 1
        assert [t.label for t in stored.topics] == ["ایجنت‌ها", "استارتاپ"]
        # item 1 is the newest; 99 does not exist and is dropped
        assert stored.topics[0].evidence == [sources[2].uid, sources[1].uid]
        assert (
            stored.llm.model == "fake-model"
            and stored.llm.cost_usd == pytest.approx(0.001)
        )
        assert await ProfileLlmCall.find({"user_id": who[1]}).count() == 1

    async def test_no_raw_text_is_stored(self, who):
        task = TranscribeTask.get_pymongo_collection()
        await task.insert_one({
            "uid": "job1", "tenant_id": who[0], "user_id": who[1],
            "task_status": "completed", "result": SECRET, "is_deleted": False,
            "created_at": T0,
        })  # fmt: skip
        await add(
            who,
            url="https://x.com/a/status/1",
            task_refs=[TaskRef(kind="transcribe", uid="job1")],
        )
        await add(who, day=1, url="https://x.com/a/status/2")
        await add(who, day=2, url="https://github.com/a")
        llm = FakeLlm()
        await profile.run(mode="run", user_id=who[1], llm=llm)
        assert any(SECRET[:20] in p for p in llm.prompts), "the model must see it"
        raw = await LibraryProfile.get_pymongo_collection().find_one({
            "user_id": who[1]
        })
        assert SECRET[:20] not in json.dumps(raw, default=str, ensure_ascii=False)
        log = await ProfileLlmCall.get_pymongo_collection().find_one({
            "user_id": who[1]
        })
        assert SECRET[:20] not in json.dumps(log, default=str, ensure_ascii=False)

    async def test_excerpt_is_cut(self, who):
        await WebpageTask.get_pymongo_collection().insert_one({
            "uid": "w1", "tenant_id": who[0], "user_id": who[1],
            "task_status": "completed", "result": "ا" * 5000, "is_deleted": False,
        })  # fmt: skip
        source = await add(
            who, url="https://a.org/x", task_refs=[TaskRef(kind="webpage", uid="w1")]
        )
        facts = profile.Facts([source], 1, None, [], [], None)
        items = await profile.load_items(facts)
        assert len(items[0].excerpt) == profile.EXCERPT_CHARS

    async def test_prompt_is_capped(self):
        items = [profile.Item(f"u{i}", "t", "", "x" * 600) for i in range(40)]
        assert len(profile.build_prompt(items)) <= profile.MAX_PROMPT_CHARS


class TestIncremental:
    async def test_unchanged_user_is_skipped_and_new_source_rebuilds(self, who):
        await three_links(who)
        llm = FakeLlm()
        await profile.run(mode="run", user_id=who[1], llm=llm)
        again = await profile.run(mode="run", user_id=who[1], llm=llm)
        assert again.users_skipped_unchanged == 1 and llm.calls == 1
        await Source.get_pymongo_collection().update_one(
            {"user_id": who[1]},
            {"$set": {"updated_at": datetime.now(UTC) + timedelta(seconds=5)}},
        )
        third = await profile.run(mode="run", user_id=who[1], llm=llm)
        assert third.users_built == 1 and llm.calls == 2
        assert await LibraryProfile.find({"user_id": who[1]}).count() == 1


class TestCostAndFailure:
    async def test_run_cap_stops_before_the_call(self, who):
        await three_links(who)
        llm = FakeLlm()
        report = await profile.run(
            mode="run", user_id=who[1], llm=llm, max_cost_usd=0.0
        )
        assert llm.calls == 0 and report.stopped_by_cap
        assert await LibraryProfile.find({"user_id": who[1]}).count() == 0

    async def test_user_cap_skips_that_user(self, who):
        await three_links(who)
        llm = FakeLlm()
        report = await profile.run(
            mode="run", user_id=who[1], llm=llm, user_cap_usd=0.0
        )
        assert llm.calls == 0 and report.users_skipped_cap == 1

    async def test_run_stops_once_spent(self):
        a = (f"tenant-{uuid.uuid4().hex[:8]}", f"user-a-{uuid.uuid4().hex[:8]}")
        b = (a[0], f"user-b-{uuid.uuid4().hex[:8]}")
        await three_links(a)
        await three_links(b)
        llm = FakeLlm(cost=0.5)
        report = await profile.run(mode="run", llm=llm, max_cost_usd=0.5 + 0.0099)
        assert report.stopped_by_cap and llm.calls <= 2

    async def test_model_failure_keeps_the_old_profile(self, who):
        await three_links(who)
        await profile.run(mode="run", user_id=who[1], llm=FakeLlm())
        before = await LibraryProfile.get_pymongo_collection().find_one({
            "user_id": who[1]
        })
        new = await add(who, day=9, url="https://github.com/new")
        await Source.get_pymongo_collection().update_one(
            {"uid": new.uid},
            {"$set": {"updated_at": datetime.now(UTC) + timedelta(seconds=5)}},
        )
        report = await profile.run(mode="run", user_id=who[1], llm=FakeLlm(fail=True))
        after = await LibraryProfile.get_pymongo_collection().find_one({
            "user_id": who[1]
        })
        assert report.llm_failed == 1 and report.users_built == 0
        assert after == before
        failed = await ProfileLlmCall.find({"user_id": who[1], "ok": False}).count()
        assert failed == 1


class TestModes:
    async def test_dry_run_writes_nothing_and_never_calls_the_model(self, who):
        await three_links(who)
        llm = FakeLlm()
        report = await profile.run(mode="dry-run", user_id=who[1], llm=llm)
        assert llm.calls == 0
        assert report.users_eligible == 1 and report.users_to_build == 1
        assert report.prompt_chars and report.prompt_chars[0] > 0
        assert await LibraryProfile.find({"user_id": who[1]}).count() == 0
        assert await ProfileLlmCall.find({"user_id": who[1]}).count() == 0

    async def test_print_calls_the_model_but_writes_nothing(self, who):
        await three_links(who)
        report = await profile.run(mode="print", user_id=who[1], llm=FakeLlm())
        assert report.profiles[0]["topics"][0]["label"] == "ایجنت‌ها"
        assert await LibraryProfile.find({"user_id": who[1]}).count() == 0
        assert await ProfileLlmCall.find({"user_id": who[1]}).count() == 0

    async def test_user_without_inputs_gets_no_profile(self, who):
        await add(who, kind="voice", duration_ms=1000)
        report = await profile.run(mode="run", user_id=who[1], llm=FakeLlm())
        assert report.users_skipped_no_inputs == 1
        assert await LibraryProfile.find({"user_id": who[1]}).count() == 0
