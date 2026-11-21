"""Back-office problems page: gathered from judging, blind until a case is finished."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from apps.backoffice import problems
from apps.backoffice.prejudgment import AssistantProposal, Proposal
from apps.gistjudge.models import GistBatch, GistJudgment, GistPair, GistRanking
from apps.gistjudge.ranking import candidate_set
from server.config import Settings
from tests.unit.backoffice_support import (
    READ_SCOPE,
    UPDATE_SCOPE,
    api_key,
    as_caller,
    db,
    human,
)

pytestmark = pytest.mark.unit

RUN = "pb-run"
BATCH = "pb-ocr"
FORM = (
    "sample_id,reference_text,naturalness_1_to_5,intelligibility_1_to_5,notes\n"
    "S001,قیمت ۱۲۵ هزار تومان است.,,,\n"
    "S002,قیمت ۱۲۵ هزار تومان است.,,,\n"
    "S003,قیمت ۱۲۵ هزار تومان است.,,,\n"
)
KEY = {f"S00{i}": {"engine": f"engine-{i}", "item": "t01"} for i in (1, 2, 3)}


@pytest.fixture
async def seeded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncGenerator[None]:
    audio = tmp_path / "audio" / RUN
    audio.mkdir(parents=True)
    (audio / "listening_form.csv").write_text(FORM, encoding="utf-8")
    for sid in ("S001", "S002", "S003"):
        (audio / f"{sid}.mp3").write_bytes(b"ID3")
    keys = tmp_path / "keys" / RUN
    keys.mkdir(parents=True)
    (keys / "key.json").write_text(json.dumps(KEY), encoding="utf-8")
    monkeypatch.setattr(Settings, "backoffice_listening_dir", str(tmp_path / "audio"))
    monkeypatch.setattr(
        Settings, "backoffice_listening_key_dir", str(tmp_path / "keys")
    )
    yield
    for collection, field in (
        ("gist_batches", "batch"),
        ("gist_pairs", "batch"),
        ("gist_rankings", "batch"),
        ("gist_judgments", "batch"),
        ("backoffice_assistant_proposals", "case_id"),
    ):
        await db()[collection].delete_many({field: {"$regex": "^pb-"}})
    await db()["backoffice_problem_states"].delete_many({"key": {"$regex": "pb-"}})
    await db()["backoffice_audit"].delete_many({"admin_user_id": {"$regex": "^bo-"}})
    await db()["backoffice_listening_ratings"].delete_many({
        "admin_user_id": {"$regex": "^bo-"}
    })


def _rate(client: httpx.AsyncClient, sid: str, **body: object):
    return client.put(f"/backoffice/listening/{RUN}/ratings/{sid}", json=body)


async def _seed_ocr(judge: str) -> dict[str, str]:
    """One OCR sample, three systems; returns blind id → system."""
    await GistBatch(
        batch=BATCH, kind="ocr", systems={"S1": "page@x", "S2": "native@y"}
    ).insert()
    pairs = [
        GistPair(
            batch=BATCH, pair=p, sid="p1", a_system=a, b_system=b, a_text="", b_text=""
        )
        for p, a, b in (("P1", "S1", "S2"), ("P2", "S1", "S3"), ("P3", "S2", "S3"))
    ]
    for pair in pairs:
        await pair.insert()
    blind = {
        f"{pairs[0].id}-a": "S1",
        f"{pairs[0].id}-b": "S2",
        f"{pairs[1].id}-b": "S3",
    }
    await GistRanking(
        batch=BATCH,
        sid="p1",
        judge_user_id=judge,
        candidate_set=candidate_set(pairs),
        ranks={},
        none_acceptable=True,
    ).insert()
    await GistJudgment(
        batch=BATCH,
        pair="P1",
        sid="p1",
        judge_user_id=judge,
        a_system="S1",
        b_system="S2",
        verdict="A",
        reason="شماره صفحه اشتباه خوانده شده",
    ).insert()
    by_system = {v: k for k, v in blind.items()}
    await AssistantProposal(
        kind="ocr",
        case_id=BATCH,
        sample_id="p1",
        version="1-abc",
        proposal=Proposal.model_validate({
            "summary": "خلاصه",
            "findings": [
                {
                    "id": by_system["S1"],
                    "verdict": "acceptable",
                    "evidence": "خوب",
                    "improvement": "-",
                },
                {
                    "id": by_system["S2"],
                    "verdict": "reject",
                    "evidence": "جدول خراب است",
                    "improvement": "جدول را بازسازی کن",
                },
                {
                    "id": by_system["S3"],
                    "verdict": "uncertain",
                    "evidence": "عدد مبهم",
                    "improvement": "بررسی شود",
                },
            ],
        }),
    ).insert()
    return blind


@pytest.mark.usefixtures("cleanup", "seeded")
class TestProblems:
    async def test_listening_problems_stay_blind_until_the_run_is_finished(
        self, client: httpx.AsyncClient
    ) -> None:
        with as_caller(human(UPDATE_SCOPE, READ_SCOPE)):
            await _rate(
                client, "S001", naturalness=4, intelligibility=1, note="عدد را نخواند"
            )
            await _rate(client, "S002", verdict="reject")
            body = (await client.get("/backoffice/problems/listening")).json()
            assert body["categories"] == problems.CATEGORIES["listening"]
            items = {i["sample"]: i for i in body["items"]}
            assert set(items) == {"S001", "S002"}
            assert items["S001"]["text"] == "عدد را نخواند (نمرهٔ پایین: واضح بودن 1)"
            assert items["S002"]["text"] == "مردود"
            assert items["S001"]["context"] == "قیمت ۱۲۵ هزار تومان است."
            assert all(i["hidden"] and i["system"] is None for i in items.values())
            assert all(
                i["status"] == "open" and i["origin"] == "judge" for i in items.values()
            )

            await _rate(client, "S003", verdict="good")
            after = (await client.get("/backoffice/problems/listening")).json()["items"]
        assert {i["sample"]: i["system"] for i in after} == {
            "S001": "engine-1",
            "S002": "engine-2",
        }
        assert not any(i["hidden"] for i in after)

    async def test_ocr_problems_from_judge_and_assistant_show_systems_after_reveal(
        self, client: httpx.AsyncClient
    ) -> None:
        user = human(UPDATE_SCOPE, READ_SCOPE)
        await _seed_ocr(user.sub)
        with as_caller(user):
            items = (await client.get("/backoffice/problems/ocr")).json()["items"]
            by_text = {i["text"]: i for i in items}
            assert set(by_text) == {
                "هیچ نسخه‌ای قابل قبول نبود («همه مردودند»).",
                "شماره صفحه اشتباه خوانده شده",
                "جدول خراب است",
                "عدد مبهم",
            }
            assert by_text["جدول خراب است"]["origin"] == "assistant"
            assert by_text["جدول خراب است"]["fix"] == "جدول را بازسازی کن"
            assert by_text["جدول خراب است"]["hidden"] is True
            assert all(i["system"] is None for i in items)

            await db()["gist_batches"].update_one(
                {"batch": BATCH}, {"$set": {"revealed_at": datetime.now(UTC)}}
            )
            items = (await client.get("/backoffice/problems/ocr")).json()["items"]
        by_text = {i["text"]: i for i in items}
        assert (
            by_text["جدول خراب است"]["system"],
            by_text["جدول خراب است"]["system_label"],
        ) == ("S2", "native@y")
        assert by_text["عدد مبهم"]["system"] == "S3"
        # The pair reason belongs to the version that lost the pair.
        assert by_text["شماره صفحه اشتباه خوانده شده"]["system"] == "S2"
        assert by_text["هیچ نسخه‌ای قابل قبول نبود («همه مردودند»)."]["system"] is None

    async def test_status_and_type_are_saved_and_checked(
        self, client: httpx.AsyncClient
    ) -> None:
        with as_caller(human(UPDATE_SCOPE, READ_SCOPE)):
            await _rate(client, "S002", verdict="reject")
            key = (await client.get("/backoffice/problems/listening")).json()["items"][
                0
            ]["key"]
            url = "/backoffice/problems/listening/state"
            assert (
                await client.put(url, json={"key": key, "status": "resolved"})
            ).status_code == 200
            typed = await client.put(
                url, json={"key": key, "category": "تلفظ عدد و تاریخ"}
            )
            assert typed.status_code == 200
            bad_type = await client.put(url, json={"key": key, "category": "جدول"})
            unknown = await client.put(
                url, json={"key": "listening:pb-run:S009:judge", "status": "open"}
            )
            empty = await client.put(url, json={"key": key})
            item = (await client.get("/backoffice/problems/listening")).json()["items"][
                0
            ]
        assert (bad_type.status_code, unknown.status_code, empty.status_code) == (
            422,
            404,
            422,
        )
        assert (item["status"], item["category"], item["category_by"]) == (
            "resolved",
            "تلفظ عدد و تاریخ",
            "judge",
        )

    async def test_a_key_or_read_only_admin_cannot_change_problems(
        self, client: httpx.AsyncClient
    ) -> None:
        url = "/backoffice/problems/listening/state"
        body = {"key": "listening:pb-run:S001:judge", "status": "resolved"}
        with as_caller(api_key(UPDATE_SCOPE, READ_SCOPE)):
            by_key = await client.get("/backoffice/problems/listening")
        with as_caller(human(READ_SCOPE)):
            read_only = await client.put(url, json=body)
        assert (by_key.status_code, read_only.status_code) == (403, 403)

    async def test_assistant_sets_missing_types_and_ignores_invented_ones(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        asked: list[dict] = []

        async def answer(body: dict, **_: object) -> dict:
            rows = json.loads(body["messages"][1]["content"])
            asked.append(body)
            picks = ["تلفظ عدد و تاریخ", "نوع ساختگی"]
            content = {
                "items": [
                    {"key": r["key"], "category": c}
                    for r, c in zip(rows, picks, strict=False)
                ]
            }
            return {
                "choices": [
                    {"message": {"content": json.dumps(content, ensure_ascii=False)}}
                ]
            }

        monkeypatch.setattr(problems, "complete_chat_json", answer)
        monkeypatch.setattr(Settings, "ocr_page_models", ["model-a"])
        with as_caller(human(UPDATE_SCOPE, READ_SCOPE)):
            await _rate(client, "S001", note="عدد را نخواند")
            await _rate(client, "S002", verdict="reject")
            done = await client.post("/backoffice/problems/listening/categorize")
            items = (await client.get("/backoffice/problems/listening")).json()["items"]
            again = await client.post("/backoffice/problems/listening/categorize")
        assert done.json() == {"categorized": 1}
        assert sorted((i["category"] or "", i["category_by"] or "") for i in items) == [
            ("", ""),
            ("تلفظ عدد و تاریخ", "assistant"),
        ]
        # The second run asks only about the one still without a type.
        assert again.json() == {"categorized": 1}
        assert len(json.loads(asked[1]["messages"][1]["content"])) == 1

    async def test_categorize_reports_a_failed_model(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def broken(*_: object, **__: object) -> dict:
            raise RuntimeError("provider down")

        monkeypatch.setattr(problems, "complete_chat_json", broken)
        monkeypatch.setattr(Settings, "ocr_page_models", ["model-a"])
        with as_caller(human(UPDATE_SCOPE, READ_SCOPE)):
            await _rate(client, "S002", verdict="reject")
            response = await client.post("/backoffice/problems/listening/categorize")
        assert response.status_code == 503
