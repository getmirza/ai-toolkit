"""Saved library ask threads and their offline-first sync API."""

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, Literal
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from fastapi_mongo_base.tasks import TaskStatusEnum
from pydantic import ValidationError
from usso import UserData

from apps.library import ask, routes, services
from apps.library.models import AskClaim, AskThread, AskThreadMessage
from apps.library.schemas import (
    AskRequest,
    AskSentence,
    MessageUpsert,
    ThreadUpsert,
)
from server.server import app as fastapi_app

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]
WHEN = datetime(2026, 11, 20, 8, 30, tzinfo=UTC)


def ref(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:16]}"


@pytest.fixture
def who() -> tuple[str, str]:
    suffix = uuid.uuid4().hex[:12]
    return f"tenant-{suffix}", f"user-{suffix}"


@pytest.fixture
def as_user(who: tuple[str, str]):
    fastapi_app.dependency_overrides[routes.auth] = lambda: UserData(
        sub=who[1], tenant_id=who[0]
    )
    yield
    fastapi_app.dependency_overrides.pop(routes.auth, None)


def completed(result: str):
    async def run(task):
        return SimpleNamespace(
            task_status=TaskStatusEnum.completed,
            result=result,
            error=None,
            uid="task-answer",
        )

    return run


def phone_question(**fields: Any) -> AskRequest:
    return AskRequest(
        question="هتل کجاست؟",
        title="سفر",
        sentences=[AskSentence(text="هتل نزدیک حرم رزرو شد.")],
        **fields,
    )


class TestThreadSync:
    async def test_put_is_idempotent_over_http(
        self, client: httpx.AsyncClient, as_user: None, who: tuple[str, str]
    ) -> None:
        thread_ref = ref("thread")

        first = await client.put(
            f"/library/ask/threads/{thread_ref}", json={"title": "سفر"}
        )
        second = await client.put(f"/library/ask/threads/{thread_ref}", json={})

        assert (first.status_code, second.status_code) == (201, 200)
        assert first.json()["client_ref"] == second.json()["client_ref"]
        assert await AskThread.find({"user_id": who[1]}).count() == 1

    async def test_changes_page_includes_deleted(
        self, db: None, who: tuple[str, str]
    ) -> None:
        refs = [ref("thread") for _ in range(3)]
        rows = []
        for index, thread_ref in enumerate(refs):
            row, _ = await services.upsert_thread(
                *who, thread_ref, ThreadUpsert(title=f"t{index}")
            )
            rows.append(row)
            await AskThread.get_pymongo_collection().update_one(
                {"uid": row.uid}, {"$set": {"updated_at": WHEN + timedelta(index)}}
            )

        first = await services.thread_changes(*who, limit=2)
        second = await services.thread_changes(*who, since=first.next_cursor, limit=2)
        assert [item.title for item in first.items] == ["t0", "t1"]
        assert [item.title for item in second.items] == ["t2"]
        assert first.has_more is True and second.has_more is False

        await services.upsert_thread(*who, refs[0], ThreadUpsert(deleted=True))
        await AskThread.get_pymongo_collection().update_one(
            {"uid": rows[0].uid},
            {"$set": {"updated_at": WHEN + timedelta(days=10)}},
        )
        deleted = await services.thread_changes(*who, since=second.next_cursor)
        assert [(item.client_ref, item.deleted) for item in deleted.items] == [
            (refs[0], True)
        ]


class TestMessages:
    async def test_pages_walk_newest_to_oldest(
        self, db: None, who: tuple[str, str]
    ) -> None:
        thread_ref = ref("thread")
        message_refs = [ref(f"m{index}") for index in range(1, 6)]
        for index, message_ref in enumerate(message_refs):
            await services.upsert_thread_message(
                *who,
                thread_ref,
                message_ref,
                MessageUpsert(
                    role="user", text=message_ref, at=WHEN + timedelta(index)
                ),
            )

        first = await services.thread_messages(*who, thread_ref, limit=2)
        second = await services.thread_messages(
            *who, thread_ref, before=first.next_cursor, limit=2
        )
        third = await services.thread_messages(
            *who, thread_ref, before=second.next_cursor, limit=2
        )

        assert [
            [item.client_ref for item in page.items] for page in (first, second, third)
        ] == [
            message_refs[3:5],
            message_refs[1:3],
            message_refs[0:1],
        ]
        assert [first.has_more, second.has_more, third.has_more] == [True, True, False]

    async def test_put_creates_thread_and_counts_once(
        self, client: httpx.AsyncClient, as_user: None, who: tuple[str, str]
    ) -> None:
        thread_ref = ref("thread")
        message_ref = ref("message")
        payload = {
            "role": "user",
            "text": "  برنامه\n سفر   تابستان  ",
            "at": WHEN.isoformat(),
        }

        first = await client.put(
            f"/library/ask/threads/{thread_ref}/messages/{message_ref}", json=payload
        )
        second = await client.put(
            f"/library/ask/threads/{thread_ref}/messages/{message_ref}", json=payload
        )

        thread = await AskThread.find_one({"user_id": who[1], "client_ref": thread_ref})
        assert (first.status_code, second.status_code) == (201, 200)
        assert thread is not None
        assert (thread.title, thread.message_count) == ("برنامه سفر تابستان", 1)
        assert await AskThreadMessage.find({"user_id": who[1]}).count() == 1

    async def test_other_user_and_deleted_thread_get_404(
        self, client: httpx.AsyncClient, as_user: None, who: tuple[str, str]
    ) -> None:
        thread_ref = ref("thread")
        await services.upsert_thread(*who, thread_ref, ThreadUpsert())

        fastapi_app.dependency_overrides[routes.auth] = lambda: UserData(
            sub=who[1] + "-other", tenant_id=who[0]
        )
        foreign = await client.get(f"/library/ask/threads/{thread_ref}/messages")
        fastapi_app.dependency_overrides[routes.auth] = lambda: UserData(
            sub=who[1], tenant_id=who[0]
        )
        await services.upsert_thread(*who, thread_ref, ThreadUpsert(deleted=True))
        deleted = await client.get(f"/library/ask/threads/{thread_ref}/messages")

        assert foreign.status_code == 404
        assert deleted.status_code == 404


class TestAskThreads:
    async def test_success_is_saved_and_repeated_answer_is_free(
        self, db: None, who: tuple[str, str]
    ) -> None:
        thread_ref = ref("thread")
        question_ref = ref("question")
        answer_ref = ref("answer")
        data = phone_question(
            thread_ref=thread_ref,
            question_ref=question_ref,
            answer_ref=answer_ref,
        )
        create = AsyncMock(side_effect=lambda fields: fields)
        process = AsyncMock(side_effect=completed("نزدیک حرم [1]."))
        with (
            patch.object(ask.PrompticTask, "create_item", create),
            patch.object(ask, "process_promptic", process),
        ):
            first = await ask.run(
                data, tenant_id=who[0], user_id=who[1], workspace_id=None
            )

        cached_create = AsyncMock()
        cached_process = AsyncMock()
        with (
            patch.object(ask.PrompticTask, "create_item", cached_create),
            patch.object(ask, "process_promptic", cached_process),
        ):
            second = await ask.run(
                data, tenant_id=who[0], user_id=who[1], workspace_id=None
            )

        messages = await AskThreadMessage.find({"user_id": who[1]}).sort("at").to_list()
        assert [message.client_ref for message in messages] == [
            question_ref,
            answer_ref,
        ]
        assert (first.answer, second.answer, second.uid) == (
            "نزدیک حرم [1].",
            "نزدیک حرم [1].",
            None,
        )
        cached_create.assert_not_awaited()
        cached_process.assert_not_awaited()

    async def test_empty_history_is_built_from_thread(
        self, db: None, who: tuple[str, str]
    ) -> None:
        thread_ref = ref("thread")
        turns: tuple[tuple[Literal["user", "assistant"], str], ...] = (
            ("user", "پرسش قبلی"),
            ("assistant", "پاسخ قبلی"),
        )
        for index, (role, text) in enumerate(turns):
            await services.upsert_thread_message(
                *who,
                thread_ref,
                ref("old"),
                MessageUpsert(role=role, text=text, at=WHEN + timedelta(index)),
            )
        create = AsyncMock(side_effect=lambda fields: fields)
        with (
            patch.object(ask.PrompticTask, "create_item", create),
            patch.object(
                ask, "process_promptic", AsyncMock(side_effect=completed("پاسخ [1]"))
            ),
        ):
            await ask.run(
                phone_question(
                    thread_ref=thread_ref,
                    question_ref=ref("question"),
                    answer_ref=ref("answer"),
                ),
                tenant_id=who[0],
                user_id=who[1],
                workspace_id=None,
            )

        assert create.await_args is not None
        conversation = create.await_args.args[0]["input_variables"]["conversation"]
        assert "Person: پرسش قبلی" in conversation
        assert "Assistant: پاسخ قبلی" in conversation

    async def test_without_thread_keeps_old_behavior_and_stores_nothing(
        self, db: None, who: tuple[str, str]
    ) -> None:
        with (
            patch.object(
                ask.PrompticTask,
                "create_item",
                AsyncMock(side_effect=lambda fields: fields),
            ),
            patch.object(
                ask, "process_promptic", AsyncMock(side_effect=completed("پاسخ [1]"))
            ),
        ):
            result = await ask.run(
                phone_question(), tenant_id=who[0], user_id=who[1], workspace_id=None
            )

        assert result.answer == "پاسخ [1]"
        assert await AskThread.find({"user_id": who[1]}).count() == 0
        assert await AskThreadMessage.find({"user_id": who[1]}).count() == 0

    async def test_refs_are_required_with_thread(self) -> None:
        with pytest.raises(ValidationError):
            AskRequest(question="پرسش", thread_ref=ref("thread"))

    async def test_missing_refs_are_422_over_http(
        self, client: httpx.AsyncClient, as_user: None
    ) -> None:
        response = await client.post(
            "/library/ask",
            json={"question": "پرسش", "thread_ref": ref("thread")},
        )
        assert response.status_code == 422


class TestFreeAnswerInThread:
    async def test_free_answer_is_kept_in_the_thread_too(
        self, db: None, who: tuple[str, str]
    ) -> None:
        thread_ref = ref("thread")
        process = AsyncMock()
        with patch.object(ask, "process_promptic", process):
            result = await ask.run(
                AskRequest(
                    question="بودجه چه شد؟",
                    thread_ref=thread_ref,
                    question_ref=ref("question"),
                    answer_ref=ref("answer"),
                ),
                tenant_id=who[0],
                user_id=who[1],
                workspace_id=None,
            )

        messages = await AskThreadMessage.find({"thread_ref": thread_ref}).to_list()
        assert process.await_count == 0
        assert result.found is False
        assert sorted(message.role for message in messages) == ["assistant", "user"]


class TestPhoneContract:
    """The exact bodies Mirza Qalam sends (library/AskThreads.kt, AskJson)."""

    async def test_phone_bodies_round_trip(
        self, client: httpx.AsyncClient, as_user: None
    ) -> None:
        thread_ref = f"t-{uuid.uuid4()}"
        message_ref = f"m-{uuid.uuid4()}"
        made = await client.put(
            f"/library/ask/threads/{thread_ref}",
            json={"title": "بودجه چه شد؟", "deleted": False},
        )
        saved = await client.put(
            f"/library/ask/threads/{thread_ref}/messages/{message_ref}.a",
            json={
                "role": "assistant",
                "text": "در جلسهٔ دوم [1].",
                "found": True,
                "failed": False,
                "skipped_count": 1,
                "skipped": [{"source_id": "", "title": "یادداشت", "reason": "pending"}],
                "citations": [
                    {
                        "n": 1,
                        "source_id": None,
                        "title": "جلسه",
                        "start_ms": None,
                        "quote": "بودجه",
                    }
                ],
                "at": "2026-11-27T03:41:43.015Z",
            },
        )
        changes = await client.get("/library/ask/threads/changes?limit=100")
        page = await client.get(f"/library/ask/threads/{thread_ref}/messages?limit=30")
        deleted = await client.put(
            f"/library/ask/threads/{thread_ref}",
            json={"title": "بودجه چه شد؟", "deleted": True},
        )

        assert (made.status_code, saved.status_code) == (201, 201)
        item = changes.json()["items"][-1]
        assert item["client_ref"] == thread_ref
        assert (item["message_count"], item["deleted"]) == (1, False)
        assert item["last_message_at"].startswith("2026-11-27T03:41:43")
        message = page.json()["items"][0]
        assert message["client_ref"] == f"{message_ref}.a"
        assert message["citations"][0]["source_id"] is None
        assert deleted.json()["deleted"] is True


class TestOneAskerAtATime:
    """A retry while the first request is still answering is never charged."""

    def _question(self, thread_ref: str, answer_ref: str) -> AskRequest:
        return phone_question(
            thread_ref=thread_ref, question_ref=ref("question"), answer_ref=answer_ref
        )

    async def test_retry_during_the_first_answer_is_told_to_wait(
        self, db: None, who: tuple[str, str]
    ) -> None:
        answer_ref = ref("answer")
        await services.claim_answer(*who, answer_ref)
        process = AsyncMock(side_effect=completed("پاسخ"))
        with (
            patch.object(
                ask.PrompticTask, "create_item", AsyncMock(side_effect=lambda f: f)
            ),
            patch.object(ask, "process_promptic", process),
            pytest.raises(BaseHTTPException) as waited,
        ):
            await ask.run(
                self._question(ref("thread"), answer_ref),
                tenant_id=who[0],
                user_id=who[1],
                workspace_id=None,
            )
        assert waited.value.status_code == 409
        assert process.await_count == 0

    async def test_a_dead_request_is_taken_over(
        self, db: None, who: tuple[str, str]
    ) -> None:
        answer_ref = ref("answer")
        await services.claim_answer(*who, answer_ref)
        await AskClaim.get_pymongo_collection().update_many(
            {"answer_ref": answer_ref},
            {"$set": {"claimed_at": WHEN - timedelta(days=1)}},
        )
        with (
            patch.object(
                ask.PrompticTask, "create_item", AsyncMock(side_effect=lambda f: f)
            ),
            patch.object(
                ask, "process_promptic", AsyncMock(side_effect=completed("پاسخ"))
            ),
        ):
            result = await ask.run(
                self._question(ref("thread"), answer_ref),
                tenant_id=who[0],
                user_id=who[1],
                workspace_id=None,
            )
        assert result.answer == "پاسخ"
        assert await AskClaim.find({"answer_ref": answer_ref}).count() == 0

    async def test_a_failed_answer_lets_the_retry_ask(
        self, db: None, who: tuple[str, str]
    ) -> None:
        answer_ref = ref("answer")
        thread_ref = ref("thread")
        with (
            patch.object(
                ask.PrompticTask, "create_item", AsyncMock(side_effect=lambda f: f)
            ),
            patch.object(
                ask,
                "process_promptic",
                AsyncMock(side_effect=RuntimeError("model down")),
            ),
            pytest.raises(RuntimeError),
        ):
            await ask.run(
                self._question(thread_ref, answer_ref),
                tenant_id=who[0],
                user_id=who[1],
                workspace_id=None,
            )
        assert await AskClaim.find({"answer_ref": answer_ref}).count() == 0
        assert await AskThreadMessage.find({"thread_ref": thread_ref}).count() == 0


class TestClaimOwner:
    async def test_a_request_releases_only_its_own_claim(
        self, db: None, who: tuple[str, str]
    ) -> None:
        answer_ref = ref("answer")
        first = await services.claim_answer(*who, answer_ref)
        await AskClaim.get_pymongo_collection().update_many(
            {"answer_ref": answer_ref},
            {"$set": {"claimed_at": WHEN - timedelta(days=1)}},
        )
        # A claim is identified by its millisecond: two inside one would be one.
        await asyncio.sleep(0.005)
        second = await services.claim_answer(*who, answer_ref)
        assert second != first
        await services.release_answer(*who, answer_ref, first)
        assert await AskClaim.find({"answer_ref": answer_ref}).count() == 1
        await services.release_answer(*who, answer_ref, second)
        assert await AskClaim.find({"answer_ref": answer_ref}).count() == 0
        assert second.microsecond % 1000 == 0
