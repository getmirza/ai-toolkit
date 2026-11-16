"""Asking a question of one file or the whole library (stage C, definition rows 5 and 6)."""

import uuid
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.library import ask, services
from apps.library.schemas import AskRequest, AskSentence, AskTurn, SourceUpsert, TaskRef
from apps.transcribe.models import TranscribeTask

WHEN = datetime(2026, 11, 1, 8, 30, tzinfo=UTC)

BUDGET_MEETING = [
    (0.0, "سلام، جلسهٔ امروز دربارهٔ بودجهٔ سال آینده است."),
    (12.0, "علی گفت بودجهٔ تبلیغات باید نصف شود."),
    (30.0, "سارا مخالفت کرد و گفت فروش پاییز به تبلیغات وابسته است."),
    (55.0, "در پایان تصمیم گرفتیم بودجهٔ تبلیغات بیست درصد کم شود."),
]
TRIP_NOTES = [
    (None, "برای سفر مشهد بلیت قطار پنجشنبه گرفته شد."),
    (None, "هتل نزدیک حرم رزرو شد."),
]


def file(title: str, sentences, source_id: str | None = None) -> ask.FileText:
    return ask.FileText(title=title, source_id=source_id, sentences=list(sentences))


# ---------------------------------------------------------------- words and pieces


@pytest.mark.unit
class TestWords:
    def test_arabic_letters_digits_and_half_space_read_as_persian(self) -> None:
        assert ask.words("كتاب‌هاي ۲۰ درصد") == ask.words("کتاب های 20 درصد")

    def test_plural_and_stop_words(self) -> None:
        assert ask.words("بودجه‌ها را از کجا") == ["بودجه"]


@pytest.mark.unit
class TestPassages:
    def test_pieces_keep_file_and_moment_and_stay_short(self) -> None:
        pieces = ask.passages([file("بودجه", BUDGET_MEETING, "s1")], size=90)
        assert len(pieces) >= 2
        assert pieces[0].start == pytest.approx(0.0)
        assert all(p.file.source_id == "s1" for p in pieces)
        assert any("بیست درصد" in p.text for p in pieces)
        assert all(len(p.text) <= 140 for p in pieces)

    def test_plain_text_has_no_moment(self) -> None:
        pieces = ask.passages([file("یادداشت", ask.plain_sentences("اول. دوم؟ سوم"))])
        assert pieces[0].start is None
        assert "دوم؟" in pieces[0].text


@pytest.mark.unit
class TestRank:
    def test_finds_the_piece_about_the_question(self) -> None:
        pieces = ask.passages(
            [file("جلسه", BUDGET_MEETING), file("سفر", TRIP_NOTES)], size=60
        )
        best = ask.rank("هتل کجا رزرو شد؟", pieces)
        assert best and "هتل" in best[0].text

    def test_nothing_in_common_chooses_nothing(self) -> None:
        pieces = ask.passages([file("سفر", TRIP_NOTES)])
        assert ask.rank("قیمت طلا", pieces) == []

    def test_title_words_count_for_the_whole_file(self) -> None:
        pieces = ask.passages([
            file("جلسهٔ بودجه", [(0.0, "سلام به همه")]),
            file("سفر", TRIP_NOTES),
        ])
        best = ask.rank("جلسه بودجه", pieces)
        assert best[0].file.title == "جلسهٔ بودجه"

    def test_stays_within_the_budget(self) -> None:
        many = [(float(i), f"بودجه بخش {i} " + "متن " * 40) for i in range(60)]
        chosen = ask.rank("بودجه", ask.passages([file("جلسه", many)]), budget=2_000)
        assert sum(len(p.text) for p in chosen) <= 2_000

    def test_one_short_file_goes_whole_in_order(self) -> None:
        pieces = ask.passages([file("جلسه", BUDGET_MEETING)], size=60)
        assert ask.whole_or_ranked("چه تصمیمی گرفتیم؟", pieces) == pieces


@pytest.mark.unit
class TestCitations:
    def test_numbers_map_to_file_and_moment(self) -> None:
        pieces = ask.passages([file("جلسه", BUDGET_MEETING, "s1")], size=60)
        text, cited = ask.citations("بودجه بیست درصد کم شد [۲][9].", pieces)
        assert cited[0].n == 2 and cited[0].source_id == "s1"
        assert cited[0].start_ms == int(pieces[1].start * 1000)
        assert "[9]" not in text and "[2]" in text

    def test_not_found_marker(self) -> None:
        assert ask.split_not_found("[[NOT_FOUND]]\nدر پرونده‌ها نیست.") == (
            False,
            "در پرونده‌ها نیست.",
        )
        assert ask.split_not_found("پاسخ [1]") == (True, "پاسخ [1]")

    def test_conversation_keeps_the_last_turns(self) -> None:
        turns = [AskTurn(role="user", text=f"پرسش {i}") for i in range(10)]
        block = ask.conversation_block(turns)
        assert "پرسش 9" in block and "پرسش 3" not in block


# ---------------------------------------------------------------- the whole question


@pytest.fixture
def who() -> tuple[str, str]:
    suffix = uuid.uuid4().hex[:12]
    return f"tenant-{suffix}", f"user-{suffix}"


async def recording(
    who: tuple[str, str], title: str, status: str = "completed", segs=BUDGET_MEETING
) -> str:
    uid = str(uuid.uuid4())
    await TranscribeTask.get_pymongo_collection().insert_one({
        "uid": uid,
        "tenant_id": who[0],
        "user_id": who[1],
        "file_url": f"media:{uid}",
        "task_status": status,
        "segments": [
            {"start": s, "end": s + 5, "speaker": 1, "text": t} for s, t in segs
        ]
        if status == "completed"
        else [],
        "created_at": WHEN,
        "updated_at": WHEN,
        "is_deleted": False,
    })
    made, _ = await services.upsert_by_ref(
        *who,
        f"rec-{uuid.uuid4().hex[:12]}",
        SourceUpsert(
            kind="recording",
            title=title,
            task_refs=[TaskRef(kind="transcribe", uid=uid)],
            state="text_ready" if status == "completed" else "text_pending",
        ),
    )
    return made.uid


def answered(result: str):
    """Stand in for process_promptic: the task, finished, with the model's text."""

    async def run(task):
        return SimpleNamespace(
            task_status=TaskStatusEnum.completed, result=result, error=None, uid="t1"
        )

    return run


async def asked(
    data: AskRequest, who: tuple[str, str], result: str = "پاسخ [1]"
) -> tuple[Any, AsyncMock, AsyncMock]:
    create = AsyncMock(side_effect=lambda fields: fields)
    run = AsyncMock(side_effect=answered(result))
    with (
        patch.object(ask.PrompticTask, "create_item", create),
        patch.object(ask, "process_promptic", run),
    ):
        out = await ask.run(data, tenant_id=who[0], user_id=who[1], workspace_id=None)
    return out, create, run


@pytest.mark.unit
@pytest.mark.asyncio
class TestAsk:
    async def test_whole_library_uses_ready_files_and_names_the_rest(
        self, db: None, who
    ) -> None:
        await recording(who, "جلسهٔ بودجه")
        await recording(who, "جلسهٔ نیمه‌کاره", status="processing")
        out, create, _ = await asked(
            AskRequest(question="دربارهٔ بودجهٔ تبلیغات چه تصمیمی شد؟"),
            who,
            "بیست درصد کم شد [1].",
        )
        assert out.found and out.files_used == 1
        assert out.citations[0].title == "جلسهٔ بودجه"
        assert [s.reason for s in out.skipped] == ["pending"] and out.skipped_count == 1
        fields = create.await_args.args[0]
        assert fields["prompt_name"] == "library_ask"
        assert "[1] «جلسهٔ بودجه»" in fields["input_variables"]["passages"]

    async def test_another_users_files_are_never_read(self, db: None, who) -> None:
        other = (who[0], who[1] + "-other")
        await recording(other, "جلسهٔ بودجه")
        out, create, _ = await asked(AskRequest(question="بودجه"), who)
        assert not out.found and out.files_used == 0
        create.assert_not_awaited()

    async def test_no_matching_words_is_free(self, db: None, who) -> None:
        await recording(who, "جلسهٔ بودجه")
        out, create, run = await asked(AskRequest(question="قیمت طلا"), who)
        assert not out.found
        create.assert_not_awaited()
        run.assert_not_awaited()

    async def test_one_file_in_the_account(self, db: None, who) -> None:
        sid = await recording(who, "جلسهٔ بودجه")
        out, create, _ = await asked(
            AskRequest(question="سارا چه گفت؟", source_id=sid), who, "مخالفت کرد [1]."
        )
        assert out.citations[0].source_id == sid and out.citations[0].start_ms == 0
        assert (
            "سارا مخالفت کرد"
            in create.await_args.args[0]["input_variables"]["passages"]
        )

    async def test_one_file_still_pending_says_so_for_free(self, db: None, who) -> None:
        sid = await recording(who, "جلسه", status="processing")
        out, create, _ = await asked(AskRequest(question="چه شد؟", source_id=sid), who)
        assert not out.found and "آماده نیست" in out.answer
        create.assert_not_awaited()

    async def test_a_file_only_on_the_phone(self, db: None, who) -> None:
        data = AskRequest(
            question="هتل کجاست؟",
            title="سفر",
            sentences=[
                AskSentence(start_ms=None, text="هتل نزدیک حرم رزرو شد."),
                AskSentence(start_ms=None, text="بلیت قطار گرفته شد."),
            ],
        )
        out, _, _ = await asked(data, who, "نزدیک حرم [1].")
        assert (
            out.found
            and out.citations[0].source_id is None
            and out.citations[0].title == "سفر"
        )

    async def test_not_in_the_files(self, db: None, who) -> None:
        await recording(who, "جلسهٔ بودجه")
        out, _, _ = await asked(
            AskRequest(question="بودجهٔ سال بعد چقدر است؟"),
            who,
            "[[NOT_FOUND]]\nعدد دقیق در پرونده‌ها نیست.",
        )
        assert not out.found and out.answer == "عدد دقیق در پرونده‌ها نیست."

    async def test_no_credit_is_402(self, db: None, who) -> None:
        await recording(who, "جلسهٔ بودجه")

        async def broke(task):
            return SimpleNamespace(
                task_status=TaskStatusEnum.error,
                result=None,
                error="insufficient_quota",
                uid="t1",
            )

        with (
            patch.object(
                ask.PrompticTask, "create_item", AsyncMock(side_effect=lambda f: f)
            ),
            patch.object(ask, "process_promptic", AsyncMock(side_effect=broke)),
            pytest.raises(BaseHTTPException) as err,
        ):
            await ask.run(
                AskRequest(question="بودجه"),
                tenant_id=who[0],
                user_id=who[1],
                workspace_id=None,
            )
        assert err.value.status_code == 402
