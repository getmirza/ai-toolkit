"""Blind gist judging back-office: blinding, judging, scoring and export."""

import itertools
import random
from collections import Counter, defaultdict
from types import SimpleNamespace

import pytest
from usso import UserData

from apps.gistjudge import routes, services
from apps.gistjudge.ranking import pair_verdicts
from apps.gistjudge.schemas import BatchBundle
from server.config import Settings
from server.server import app as fastapi_app

JUDGE = "judge-user-1"
OTHER = "someone-else"
BASE = "/backoffice/compare"

SIDS = ["arg_1", "meet_1", "narr_1", "fa_news_1"]
FAMILIES = {
    "arg_1": "argumentative",
    "meet_1": "meeting",
    "narr_1": "narrative",
    "fa_news_1": "persian_news",
}
SYSTEMS = {"prod": "prod_lang", "loop": "glm_loop_v3", "hier": "hier_tree"}


def make_bundle(batch: str = "batch1") -> dict:
    rng = random.Random(7)  # ruff: ignore[suspicious-non-cryptographic-random-usage]
    pairs = []
    for sid in SIDS:
        for a, b in itertools.combinations(SYSTEMS, 2):
            order = [a, b]
            rng.shuffle(order)
            pairs.append({"sid": sid, "A": order[0], "B": order[1]})
    rng.shuffle(pairs)
    for i, p in enumerate(pairs, 1):
        p["pair"] = f"P{i:02d}"
    return {
        "batch": batch,
        "created": "2026-10-23",
        "systems": SYSTEMS,
        "sources": [
            {
                "id": sid,
                "family": FAMILIES[sid],
                "lang": "fa" if sid.startswith("fa") else "en",
                "text": f"source text of {sid} " * 20,
                "reference_summaries": [f"ref {sid}"],
            }
            for sid in SIDS
        ],
        "candidates": {
            s: {
                sid: f"**Gist:** {s} says {sid} is decisive.\n- a point" for sid in SIDS
            }
            for s in SYSTEMS
        },
        "pairs": pairs,
    }


def reference_score(key_pairs, human, systems, family_of):
    """Literal re-implementation of score_pairs.py (the lab script)."""
    rec, fam, h2h, dims = (
        defaultdict(Counter),
        defaultdict(Counter),
        defaultdict(Counter),
        defaultdict(Counter),
    )
    unscored = []
    for p in key_pairs:
        h = human.get(p["pair"], {})
        v = h.get("verdict")
        if not v:
            unscored.append(p["pair"])
            continue
        a, b, f = p["A"], p["B"], family_of.get(p["sid"], "?")
        if v in ("A", "B"):
            w, lo = (a, b) if v == "A" else (b, a)
            rec[w]["win"] += 1
            rec[lo]["loss"] += 1
            fam[w, f]["win"] += 1
            fam[lo, f]["loss"] += 1
            h2h[w][lo] += 1
            if h["dimension"]:
                dims[w][h["dimension"]] += 1
        else:
            for s in (a, b):
                rec[s][v] += 1
                fam[s, f][v] += 1
    return rec, fam, h2h, dims, unscored


@pytest.fixture
def as_judge():
    Settings.gist_judge_user_ids.append(JUDGE)
    fastapi_app.dependency_overrides[routes.auth] = lambda: UserData(
        sub=JUDGE, tenant_id="t1"
    )
    yield
    fastapi_app.dependency_overrides.pop(routes.auth, None)
    Settings.gist_judge_user_ids.remove(JUDGE)


@pytest.fixture
def as_other():
    fastapi_app.dependency_overrides[routes.auth] = lambda: UserData(
        sub=OTHER, tenant_id="t1"
    )
    yield
    fastapi_app.dependency_overrides.pop(routes.auth, None)


@pytest.mark.unit
class TestClean:
    def test_strips_bold_and_labels(self):
        assert services.clean("**Gist:** the point\nلب مطلب: نکته") == "the point\nنکته"

    def test_keeps_plain_text(self):
        assert services.clean("  plain - bullet\n") == "plain - bullet"


@pytest.mark.unit
class TestAccess:
    async def test_non_judge_gets_403_and_me_says_so(self, client, as_other):
        r = await client.get(f"{BASE}/me")
        assert r.status_code == 200
        assert r.json() == {"user_id": OTHER, "allowed": False}
        assert (await client.get(f"{BASE}/batches")).status_code == 403

    async def test_admin_scope_is_allowed(self):
        user = UserData(sub="svc", tenant_id="t1", scopes=["admin:ai/*"])
        assert services.is_judge(user)

    def test_bad_bundle_is_rejected(self):
        bundle = make_bundle()
        bundle["pairs"][0]["A"] = "ghost"
        with pytest.raises(Exception, match="unknown system"):
            services.validate_bundle(BatchBundle(**bundle))


@pytest.mark.unit
class TestJudgingFlow:
    async def test_full_flow_stays_blind_until_reveal(self, client, as_judge):
        bundle = make_bundle("flow1")
        r = await client.post(f"{BASE}/batches/import", json=bundle)
        assert r.status_code == 200, r.text
        assert r.json() == {
            "batch": "flow1",
            "n_sources": 4,
            "n_pairs": 12,
            "replaced": False,
        }

        # importing again without replace is refused; with replace keeps judgments
        assert (
            await client.post(f"{BASE}/batches/import", json=bundle)
        ).status_code == 409

        lst = (await client.get(f"{BASE}/batches")).json()
        row = next(b for b in lst if b["batch"] == "flow1")
        assert row["n_pairs"] == 12 and row["judged"] == 0 and not row["revealed"]

        detail = (await client.get(f"{BASE}/batches/flow1")).json()
        assert [t["sid"] for t in detail["texts"]] == sorted(SIDS)
        assert all(len(t["pairs"]) == 3 for t in detail["texts"])
        for forbidden in ("prod", "loop", "hier", "a_system", "b_system"):
            assert forbidden not in str(detail)

        src = (await client.get(f"{BASE}/batches/flow1/sources/arg_1")).json()
        assert src["family"] == "argumentative" and src["reference_summaries"] == [
            "ref arg_1"
        ]
        assert src["words"] == 80

        key = {p["pair"]: p for p in bundle["pairs"]}
        pv = (await client.get(f"{BASE}/batches/flow1/pairs/P01")).json()
        assert set(pv) == {
            "pair",
            "sid",
            "kind",
            "A",
            "B",
            "A_images",
            "B_images",
            "judgment",
        }
        assert pv["kind"] == "gist" and pv["A_images"] == [] and pv["B_images"] == []
        assert pv["judgment"] is None
        assert "**" not in pv["A"] and "Gist:" not in pv["A"]
        for name in SYSTEMS:
            assert (
                f"{name} says" in pv["A"]
                or f"{name} says" in pv["B"]
                or name not in (key["P01"]["A"], key["P01"]["B"])
            )

        # results are refused while blind and incomplete
        assert (await client.get(f"{BASE}/batches/flow1/results")).status_code == 409
        assert (await client.get(f"{BASE}/batches/flow1/export")).status_code == 409

        # judge every pair; the verdict is derived from the key so we can check the scoreboard
        verdict_of = {}
        for i, p in enumerate(bundle["pairs"]):
            verdict = ["A", "B", "tie", "both_bad", "insufficient", "A"][i % 6]
            verdict_of[p["pair"]] = verdict
            body = {
                "verdict": verdict,
                "dimension": "faithfulness" if i % 2 else "coverage",
                "reason": f"why {p['pair']}",
                "scores": {"A": {"faithfulness": 4}, "B": {"concision": 2}},
            }
            r = await client.put(
                f"{BASE}/batches/flow1/pairs/{p['pair']}/judgment", json=body
            )
            assert r.status_code == 200, r.text
            j = r.json()
            assert j["verdict"] == verdict and j["scores"]["A"]["faithfulness"] == 4
            assert "a_system" not in j and "prod" not in str(j)

        # change one judgment
        r = await client.put(
            f"{BASE}/batches/flow1/pairs/P01/judgment",
            json={"verdict": "B", "dimension": "concision", "reason": "changed"},
        )
        assert r.status_code == 200
        verdict_of["P01"] = "B"
        pv = (await client.get(f"{BASE}/batches/flow1/pairs/P01")).json()
        assert (
            pv["judgment"]["verdict"] == "B" and pv["judgment"]["reason"] == "changed"
        )

        row = next(
            b
            for b in (await client.get(f"{BASE}/batches")).json()
            if b["batch"] == "flow1"
        )
        assert row["judged"] == 12 and row["complete"]

        # Completion and submission are separate actions.
        assert (await client.get(f"{BASE}/batches/flow1/results")).status_code == 409
        assert (await client.post(f"{BASE}/batches/flow1/reveal")).status_code == 200
        # Compare with the lab algorithm.
        res = (await client.get(f"{BASE}/batches/flow1/results")).json()
        human = {
            pid: {
                "verdict": v,
                "dimension": next(
                    r["dimension"] for r in res["rows"] if r["pair"] == pid
                ),
            }
            for pid, v in verdict_of.items()
        }
        rec, fam, h2h, dims, unscored = reference_score(
            bundle["pairs"], human, list(SYSTEMS), FAMILIES
        )
        assert unscored == [] and res["unscored"] == []
        for s in SYSTEMS:
            c = rec[s]
            assert (
                res["record"][s]["win"] == c["win"]
                and res["record"][s]["loss"] == c["loss"]
            )
            assert (
                res["record"][s]["tie"] == c["tie"]
                and res["record"][s]["both_bad"] == c["both_bad"]
            )
            assert res["record"][s]["insufficient"] == c["insufficient"]
            for t in SYSTEMS:
                if t != s:
                    assert res["h2h"][s][t] == h2h[s][t]
            for f in res["families"]:
                assert res["by_family"][s][f] == {
                    "win": fam[s, f]["win"],
                    "loss": fam[s, f]["loss"],
                }
            assert res["dimensions"][s] == dict(dims[s])
        assert sum(r["win"] for r in res["record"].values()) == sum(
            1 for v in verdict_of.values() if v in "AB"
        )

        # reveal, then export matches the key
        assert (await client.post(f"{BASE}/batches/flow1/reveal")).json()[
            "revealed"
        ] is True
        exp = (await client.get(f"{BASE}/batches/flow1/export")).json()
        assert exp["systems"] == SYSTEMS and len(exp["rows"]) == 12
        for r in exp["rows"]:
            k = key[r["pair"]]
            assert (r["sid"], r["A"], r["B"]) == (k["sid"], k["A"], k["B"])
            assert r["verdict"] == verdict_of[r["pair"]]
            assert set(r) == {
                "pair",
                "sid",
                "A",
                "B",
                "verdict",
                "dimension",
                "reason",
                "scores",
            }

        # replace keeps judgments
        r = await client.post(f"{BASE}/batches/import?replace=true", json=bundle)
        assert r.json()["replaced"] is True
        row = next(
            b
            for b in (await client.get(f"{BASE}/batches")).json()
            if b["batch"] == "flow1"
        )
        assert row["judged"] == 12 and row["revealed"]

    async def test_partial_batch_cannot_be_submitted(self, client, as_judge):
        bundle = make_bundle("flow2")
        assert (
            await client.post(f"{BASE}/batches/import", json=bundle)
        ).status_code == 200
        await client.put(
            f"{BASE}/batches/flow2/pairs/P02/judgment", json={"verdict": "tie"}
        )
        assert (await client.post(f"{BASE}/batches/flow2/reveal")).status_code == 409
        assert (await client.get(f"{BASE}/batches/flow2/results")).status_code == 409

    async def test_assistant_review_does_not_change_votes(
        self, client, as_judge, monkeypatch
    ):
        from apps.backoffice import prejudgment

        async def provider(body, **kwargs):
            import json

            ids = json.loads(body["messages"][0]["content"].split("Exact IDs: ")[1])
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps({
                                "summary": "پیشنهاد",
                                "findings": [
                                    {
                                        "id": key,
                                        "verdict": "reject",
                                        "evidence": "شاهد",
                                        "improvement": "اصلاح",
                                    }
                                    for key in ids
                                ],
                            })
                        }
                    }
                ]
            }

        monkeypatch.setattr(prejudgment, "complete_chat_json", provider)
        assert (
            await client.post(f"{BASE}/batches/import", json=make_bundle("assistant"))
        ).status_code == 200
        batch = f"{BASE}/batches/assistant"
        path = f"{batch}/sources/{SIDS[0]}/prejudgment"
        assert (await client.get(path)).json() is None
        generated = await client.post(path)
        assert generated.status_code == 200, generated.text
        draft = generated.json()
        assert len(draft["proposal"]["findings"]) == 3
        review_path = f"{path}/{draft['version']}"
        assert (
            await client.put(f"{path}/stale", json={"decision": "confirmed"})
        ).status_code == 409
        assert (
            await client.put(review_path, json={"decision": "confirmed"})
        ).status_code == 200
        revision = {"decision": "revised", "note": "شاهد تکمیلی"}
        assert (await client.put(review_path, json=revision)).status_code == 200
        assert (await client.get(path)).json()["review"] == revision
        assert not (await client.get(batch)).json()["complete"]

    async def test_sample_ranking_updates_progress_and_score(self, client, as_judge):
        base = f"{BASE}/batches/ranked"
        bundle = make_bundle("ranked")
        assert (
            await client.post(f"{BASE}/batches/import", json=bundle)
        ).status_code == 200

        for sid in SIDS:
            url = f"{base}/sources/{sid}/ranking"
            response = await client.get(url)
            assert response.status_code == 200, response.text
            sample = response.json()
            assert len(sample["candidates"]) == 3 and sample["ranks"] == {}
            assert all(set(c) == {"id", "text", "images"} for c in sample["candidates"])
            candidate_ids = [c["id"] for c in sample["candidates"]]
            assert all(system not in candidate_ids for system in SYSTEMS)
            payload = {
                "candidate_set": sample["candidate_set"],
                "ranks": dict(zip(candidate_ids, [1, 2, 2], strict=True)),
            }
            incomplete = {**payload, "ranks": {candidate_ids[0]: 1}}
            assert (await client.put(url, json=incomplete)).status_code == 422
            stale = {**payload, "candidate_set": "stale"}
            assert (await client.put(url, json=stale)).status_code == 409
            for _ in range(2):
                saved = await client.put(url, json=payload)
                assert saved.status_code == 200, saved.text
            assert (await client.get(url)).json()["ranks"] == payload["ranks"]

        detail = (await client.get(base)).json()
        assert detail["complete"]
        assert all(t["judged"] == t["pairs"] for t in detail["texts"])
        assert (await client.get(f"{base}/results")).status_code == 409
        assert (await client.post(f"{base}/reveal")).status_code == 200
        result = (await client.get(f"{base}/results")).json()
        assert result["n_scored"] == 12
        assert sum(row["verdict"] == "tie" for row in result["rows"]) == 4

    async def test_sample_with_no_acceptable_output(self, client, as_judge):
        base = f"{BASE}/batches/rejected"
        bundle = make_bundle("rejected")
        assert (
            await client.post(f"{BASE}/batches/import", json=bundle)
        ).status_code == 200
        first, second = SIDS[:2]
        url = f"{base}/sources/{first}/ranking"
        sample = (await client.get(url)).json()
        assert sample["none_acceptable"] is False
        rejected = {
            "candidate_set": sample["candidate_set"],
            "ranks": {},
            "none_acceptable": True,
        }
        assert (await client.put(url, json=rejected)).status_code == 200
        assert (await client.get(url)).json() | {"candidates": []} == {
            **rejected,
            "candidates": [],
        }
        unranked = {**rejected, "none_acceptable": False}
        assert (await client.put(url, json=unranked)).status_code == 422
        partial = {**rejected, "ranks": {sample["candidates"][0]["id"]: 1}}
        assert (await client.put(url, json=partial)).status_code == 422

        other = f"{base}/sources/{second}/ranking"
        view = (await client.get(other)).json()
        ids = [c["id"] for c in view["candidates"]]
        ranked = {
            "candidate_set": view["candidate_set"],
            "ranks": dict(zip(ids, [1, 2, 3], strict=True)),
            "none_acceptable": True,
        }
        assert (await client.put(other, json=ranked)).status_code == 200
        assert (await client.get(other)).json()["ranks"] == ranked["ranks"]

        texts = {t["sid"]: t for t in (await client.get(base)).json()["texts"]}
        assert all(texts[sid]["judged"] == texts[sid]["pairs"] for sid in SIDS[:2])
        for sid in SIDS[2:]:
            rest = f"{base}/sources/{sid}/ranking"
            view = (await client.get(rest)).json()
            ids = [c["id"] for c in view["candidates"]]
            ranks = dict(zip(ids, [1, 2, 3], strict=True))
            body = {"candidate_set": view["candidate_set"], "ranks": ranks}
            assert (await client.put(rest, json=body)).status_code == 200
        assert (await client.post(f"{base}/reveal")).status_code == 200
        rows = (await client.get(f"{base}/results")).json()["rows"]
        assert {r["verdict"] for r in rows if r["sid"] in SIDS[:2]} == {"both_bad"}
        assert "both_bad" not in {r["verdict"] for r in rows if r["sid"] in SIDS[2:]}
        assert len(rows) == 12

    async def test_missing_things_are_404(self, client, as_judge):
        assert (await client.get(f"{BASE}/batches/nope")).status_code == 404
        bundle = make_bundle("flow3")
        await client.post(f"{BASE}/batches/import", json=bundle)
        assert (
            await client.get(f"{BASE}/batches/flow3/sources/nope")
        ).status_code == 404
        assert (await client.get(f"{BASE}/batches/flow3/pairs/P99")).status_code == 404
        r = await client.put(
            f"{BASE}/batches/flow3/pairs/P99/judgment", json={"verdict": "A"}
        )
        assert r.status_code == 404
        r = await client.put(
            f"{BASE}/batches/flow3/pairs/P01/judgment", json={"verdict": "maybe"}
        )
        assert r.status_code == 422


# ----------------------------------------------------------------------------
# kind "ocr": page images, Markdown text, its own axes

PIXEL = "data:image/jpeg;base64,/9j/4AAQSkZJRg=="
OCR_SYSTEMS = {"el_prod": "element@production", "pg_gem": "page@gemini"}
OCR_MD = {
    "el_prod": "# نتیجه: جدول\n\n**خلاصه:** نمونه\n\n| a | b |\n|---|---|\n| 1 | 2 |",
    "pg_gem": "# عنوان\n\nمتن دیگر",
}


def make_ocr_bundle(batch: str = "ocr1") -> dict:
    return {
        "batch": batch,
        "kind": "ocr",
        "created": "2026-11-14",
        "systems": OCR_SYSTEMS,
        "sources": [
            {"id": "page_a", "family": "table", "lang": "fa", "images": [PIXEL, PIXEL]},
            {"id": "page_b", "family": "scan", "lang": "en", "images": [PIXEL]},
        ],
        "candidates": {
            "el_prod": {
                "page_a": {"text": OCR_MD["el_prod"], "images": [PIXEL]},
                "page_b": {"text": OCR_MD["el_prod"]},
            },
            "pg_gem": {
                "page_a": {"text": OCR_MD["pg_gem"], "images": [PIXEL, PIXEL]},
                "page_b": OCR_MD["pg_gem"],  # a bare string is fine too
            },
        },
        "pairs": [
            {"pair": "P01", "sid": "page_a", "A": "el_prod", "B": "pg_gem"},
            {"pair": "P02", "sid": "page_b", "A": "pg_gem", "B": "el_prod"},
        ],
    }


@pytest.mark.unit
class TestOcrBatch:
    async def test_import_keeps_markdown_and_images_and_stays_blind(
        self, client, as_judge
    ):
        r = await client.post(f"{BASE}/batches/import", json=make_ocr_bundle())
        assert r.status_code == 200, r.text
        assert r.json()["n_pairs"] == 2

        row = next(
            b
            for b in (await client.get(f"{BASE}/batches")).json()
            if b["batch"] == "ocr1"
        )
        assert row["kind"] == "ocr"
        detail = (await client.get(f"{BASE}/batches/ocr1")).json()
        assert detail["kind"] == "ocr"
        assert {t["sid"]: t["n_images"] for t in detail["texts"]} == {
            "page_a": 2,
            "page_b": 1,
        }

        src = (await client.get(f"{BASE}/batches/ocr1/sources/page_a")).json()
        assert src["kind"] == "ocr" and src["images"] == [PIXEL, PIXEL]
        assert src["text"] == "" and src["words"] == 0

        # clean() must not touch OCR text: labels and bold stay
        pv = (await client.get(f"{BASE}/batches/ocr1/pairs/P01")).json()
        assert pv["kind"] == "ocr"
        assert pv["A"] == OCR_MD["el_prod"]
        assert pv["B"] == OCR_MD["pg_gem"]
        assert pv["A_images"] == [PIXEL] and pv["B_images"] == [PIXEL, PIXEL]
        pv2 = (await client.get(f"{BASE}/batches/ocr1/pairs/P02")).json()
        assert pv2["A"] == OCR_MD["pg_gem"] and pv2["B_images"] == []

        # nothing before reveal names a system
        seen = str(detail) + str(src) + str(pv) + str(pv2) + str(row)
        for forbidden in (*OCR_SYSTEMS, *OCR_SYSTEMS.values(), "a_system", "b_system"):
            assert forbidden not in seen
        assert (await client.get(f"{BASE}/batches/ocr1/results")).status_code == 409

    async def test_pictures_can_come_one_by_one_for_the_browser_to_keep(
        self, client, as_judge
    ):
        import base64

        assert (
            await client.post(
                f"{BASE}/batches/import", json=make_ocr_bundle("ocrfiles")
            )
        ).status_code == 200
        base = f"{BASE}/batches/ocrfiles/sources/page_a"

        # Default answer is unchanged: pictures inside the JSON.
        assert (await client.get(base)).json()["images"] == [PIXEL, PIXEL]
        inline = (await client.get(f"{base}/ranking")).json()["candidates"]
        assert sorted(len(c["images"]) for c in inline) == [1, 2]
        assert all(i == PIXEL for c in inline for i in c["images"])

        src = (await client.get(base, params={"inline_images": "false"})).json()
        ranked = (
            await client.get(f"{base}/ranking", params={"inline_images": "false"})
        ).json()
        addresses = src["images"] + [
            i for c in ranked["candidates"] for i in c["images"]
        ]
        assert len(addresses) == 5
        assert src["images"][0].startswith(f"{base}/images/0?v=")
        for address in addresses:
            picture = await client.get(address)
            assert picture.status_code == 200, address
            assert picture.headers["content-type"] == "image/jpeg"
            assert "immutable" in picture.headers["cache-control"]
            assert picture.content == base64.b64decode(PIXEL.split(",", 1)[1])

        # Addresses stay blind, and wrong addresses are not found.
        for forbidden in (*OCR_SYSTEMS, *OCR_SYSTEMS.values()):
            assert forbidden not in str(addresses)
        candidate = ranked["candidates"][0]["id"]
        for missing in (
            f"{base}/images/2",
            f"{base}/images/-1",
            f"{base}/candidates/{candidate}/images/9",
            f"{base}/candidates/not-an-id-a/images/0",
            f"{base}/candidates/{candidate[:-1]}c/images/0",
            f"{BASE}/batches/ocrfiles/sources/page_b/candidates/{candidate}/images/0",
        ):
            assert (await client.get(missing)).status_code == 404, missing

    async def test_pictures_need_a_judge(self, client, as_judge):
        assert (
            await client.post(
                f"{BASE}/batches/import", json=make_ocr_bundle("ocrclosed")
            )
        ).status_code == 200
        url = f"{BASE}/batches/ocrclosed/sources/page_a/images/0"
        assert (await client.get(url)).status_code == 200
        fastapi_app.dependency_overrides[routes.auth] = lambda: UserData(
            sub=OTHER, tenant_id="t1"
        )
        assert (await client.get(url)).status_code == 403

    async def test_ocr_prejudgment_needs_the_original_page(
        self, client, as_judge, monkeypatch
    ):
        from apps.backoffice import prejudgment

        async def provider(body, **kwargs):
            pytest.fail("no model call without the original page")

        monkeypatch.setattr(prejudgment, "complete_chat_json", provider)
        bundle = make_ocr_bundle("ocrnopage")
        bundle["sources"][0].update(images=[], text="متن بدون تصویر")
        assert (
            await client.post(f"{BASE}/batches/import", json=bundle)
        ).status_code == 200
        path = f"{BASE}/batches/ocrnopage/sources/page_a/prejudgment"
        assert (await client.post(path)).status_code == 422
        assert (await client.get(path)).status_code == 422

    async def test_prejudgment_survives_a_busy_model(
        self, client, as_judge, monkeypatch
    ):
        import json

        from apps.backoffice import prejudgment
        from utils.integrations.openrouter import OpenRouterRetryableError

        calls = []

        async def provider(body, **kwargs):
            calls.append(kwargs["fallback_models"])
            if len(calls) == 1:
                raise OpenRouterRetryableError(503, "high demand")
            ids = json.loads(body["messages"][0]["content"].split("Exact IDs: ")[1])
            findings = [
                {"id": i, "verdict": "uncertain", "evidence": "ش", "improvement": "ا"}
                for i in ids
            ]
            content = json.dumps({"summary": "خلاصه", "findings": findings})
            return {"choices": [{"message": {"content": content}}]}

        monkeypatch.setattr(prejudgment, "complete_chat_json", provider)
        monkeypatch.setattr(prejudgment, "RETRY_DELAY", 0)
        assert (
            await client.post(f"{BASE}/batches/import", json=make_ocr_bundle("ocrbusy"))
        ).status_code == 200
        path = f"{BASE}/batches/ocrbusy/sources/page_a/prejudgment"
        r = await client.post(path)
        assert r.status_code == 200, r.text
        assert len(calls) == 2
        # images and text can be judged by any OCR page model, not only the first
        assert len(calls[0]) > 1

    async def test_ocr_axes_only_on_ocr_batches(self, client, as_judge):
        await client.post(f"{BASE}/batches/import", json=make_ocr_bundle("ocr2"))
        await client.post(f"{BASE}/batches/import", json=make_bundle("gist2"))
        url = f"{BASE}/batches/ocr2/pairs/P01/judgment"
        ok = await client.put(
            url,
            json={
                "verdict": "A",
                "dimension": "tables",
                "scores": {
                    "A": {"text_accuracy": 5, "tables": 4},
                    "B": {"structure": 2, "completeness": 3},
                },
            },
        )
        assert ok.status_code == 200, ok.text
        assert ok.json()["scores"]["A"]["tables"] == 4
        # gist axes are refused on an OCR batch, in the verdict and in the scores
        bad = await client.put(url, json={"verdict": "A", "dimension": "faithfulness"})
        assert bad.status_code == 422
        bad = await client.put(
            url, json={"verdict": "tie", "scores": {"A": {"faithfulness": 3}}}
        )
        assert bad.status_code == 422
        # and OCR axes are refused on a gist batch
        gurl = f"{BASE}/batches/gist2/pairs/P01/judgment"
        assert (
            await client.put(gurl, json={"verdict": "A", "dimension": "tables"})
        ).status_code == 422
        assert (
            await client.put(
                gurl, json={"verdict": "tie", "scores": {"B": {"structure": 3}}}
            )
        ).status_code == 422
        # gist axes still work on gist (including coherence as a dimension)
        assert (
            await client.put(
                gurl,
                json={
                    "verdict": "B",
                    "dimension": "coherence",
                    "scores": {"A": {"faithfulness": 4}},
                },
            )
        ).status_code == 200

    async def test_results_count_ocr_dimensions(self, client, as_judge):
        await client.post(f"{BASE}/batches/import", json=make_ocr_bundle("ocr3"))
        for pid, dim in (("P01", "structure"), ("P02", "completeness")):
            r = await client.put(
                f"{BASE}/batches/ocr3/pairs/{pid}/judgment",
                json={"verdict": "A", "dimension": dim},
            )
            assert r.status_code == 200
        assert (await client.post(f"{BASE}/batches/ocr3/reveal")).status_code == 200
        res = (await client.get(f"{BASE}/batches/ocr3/results")).json()
        assert res["kind"] == "ocr"
        assert res["dimensions"]["el_prod"] == {"structure": 1}
        assert res["dimensions"]["pg_gem"] == {"completeness": 1}

    async def test_old_gist_batch_without_kind_is_gist(self, client, as_judge):
        bundle = make_bundle("old1")  # no "kind" key: the old format
        assert "kind" not in bundle
        assert (
            await client.post(f"{BASE}/batches/import", json=bundle)
        ).status_code == 200
        src = (await client.get(f"{BASE}/batches/old1/sources/arg_1")).json()
        assert src["kind"] == "gist" and src["images"] == []
        pv = (await client.get(f"{BASE}/batches/old1/pairs/P01")).json()
        assert "**" not in pv["A"]  # clean() still runs for gist
        # an old stored judgment shape (3 gist score keys) stays valid
        r = await client.put(
            f"{BASE}/batches/old1/pairs/P01/judgment",
            json={
                "verdict": "A",
                "dimension": "coverage",
                "scores": {"A": {"faithfulness": 4, "coverage": 3, "concision": 2}},
            },
        )
        assert r.status_code == 200

    async def test_replace_with_other_kind_is_refused_once_judged(
        self, client, as_judge
    ):
        await client.post(f"{BASE}/batches/import", json=make_ocr_bundle("ocr4"))
        await client.put(
            f"{BASE}/batches/ocr4/pairs/P01/judgment", json={"verdict": "tie"}
        )
        other = make_bundle("ocr4")
        r = await client.post(f"{BASE}/batches/import?replace=true", json=other)
        assert r.status_code == 409
        # same kind is fine
        r = await client.post(
            f"{BASE}/batches/import?replace=true", json=make_ocr_bundle("ocr4")
        )
        assert r.status_code == 200 and r.json()["replaced"] is True

    @pytest.mark.parametrize(
        "mutate",
        [
            lambda b: b["sources"][0]["images"].append("https://example.com/x.jpg"),
            lambda b: b["sources"][0]["images"].append("javascript:alert(1)"),
            lambda b: b["sources"][0]["images"].append("data:text/html;base64,AAAA"),
            lambda b: b["sources"][0].update(images=[PIXEL] * 13),
            lambda b: b["sources"][0].update(
                images=[], text=""
            ),  # ocr: nothing to show
            lambda b: b.update(kind="video"),
        ],
    )
    async def test_bad_ocr_bundles_are_rejected(self, client, as_judge, mutate):
        bundle = make_ocr_bundle("ocrbad")
        mutate(bundle)
        r = await client.post(f"{BASE}/batches/import", json=bundle)
        assert r.status_code == 422, r.text

    async def test_gist_source_still_needs_text(self, client, as_judge):
        bundle = make_bundle("gistbad")
        bundle["sources"][0]["text"] = ""
        r = await client.post(f"{BASE}/batches/import", json=bundle)
        assert r.status_code == 422


def test_ranking_converts_order_and_ties_to_pair_verdicts():
    pairs = [
        SimpleNamespace(pair="1", a_system="alpha", b_system="beta"),
        SimpleNamespace(pair="2", a_system="gamma", b_system="alpha"),
        SimpleNamespace(pair="3", a_system="beta", b_system="delta"),
    ]
    assert pair_verdicts(pairs, {"alpha": 1, "beta": 2, "gamma": 2, "delta": 2}) == {
        "1": {"verdict": "A"},
        "2": {"verdict": "B"},
        "3": {"verdict": "tie"},
    }


@pytest.mark.unit
class TestShowcase:
    """Named results, machine scores and edits open per text once it is ranked."""

    async def test_text_opens_after_ranking_with_scores_and_feedback(
        self, client, as_judge
    ):
        base = f"{BASE}/batches/show"
        bundle = make_bundle("show")
        bundle["system_info"] = {
            "prod": {"model": "codex/gpt-6.1-sol", "public": "Vectara 6.5%"}
        }
        bundle["machine_judge"] = "cx/gpt-6.2-astra"
        bundle["machine_scores"] = {
            "arg_1": {
                "prod": {"coverage": 8, "faithfulness": 9, "clarity": 7, "overall": 8},
                "loop": {"overall": 6, "note": "نکتهٔ اصلی جا افتاده"},
            }
        }
        assert (
            await client.post(f"{BASE}/batches/import", json=bundle)
        ).status_code == 200

        # Blind until the caller ranks the text: no names, no scores, no edits.
        text_url = f"{base}/sources/arg_1/showcase"
        assert (await client.get(text_url)).status_code == 409
        feedback_url = f"{base}/sources/arg_1/feedback/prod"
        assert (await client.put(feedback_url, json={"note": "x"})).status_code == 409
        board = (await client.get(f"{base}/showcase")).json()
        assert board["systems"] == [] and not any(t["open"] for t in board["texts"])
        assert "prod" not in str(board) and "gpt-6.1" not in str(board)

        sample = (await client.get(f"{base}/sources/arg_1/ranking")).json()
        ids = [c["id"] for c in sample["candidates"]]
        ranks = dict(zip(ids, [1, 2, 3], strict=True))
        await client.put(
            f"{base}/sources/arg_1/ranking",
            json={"candidate_set": sample["candidate_set"], "ranks": ranks},
        )
        side_of = {c["text"]: c["id"] for c in sample["candidates"]}

        view = (await client.get(text_url)).json()
        assert view["machine_judge"] == "cx/gpt-6.2-astra"
        rows = {row["system"]: row for row in view["rows"]}
        assert set(rows) == set(SYSTEMS)
        prod = rows["prod"]
        assert prod["label"] == "prod_lang" and prod["model"] == "codex/gpt-6.1-sol"
        assert prod["public"] == "Vectara 6.5%" and prod["machine"]["overall"] == 8
        assert rows["hier"]["machine"] is None
        assert prod["my_rank"] == ranks[side_of[prod["text"]]]
        assert [r["my_rank"] for r in view["rows"]] == [1, 2, 3]

        saved = await client.put(
            feedback_url, json={"edited_text": "خلاصهٔ اصلاح‌شده", "note": "عدد غلط"}
        )
        assert saved.status_code == 200, saved.text
        again = (await client.get(text_url)).json()
        prod = next(r for r in again["rows"] if r["system"] == "prod")
        assert prod["feedback"]["edited_text"] == "خلاصهٔ اصلاح‌شده"
        assert prod["feedback"]["note"] == "عدد غلط"
        assert "**" not in prod["text"]  # the original stays as served
        assert (
            await client.put(f"{base}/sources/arg_1/feedback/ghost", json={"note": "x"})
        ).status_code == 404

        board = (await client.get(f"{base}/showcase")).json()
        assert [t["sid"] for t in board["texts"] if t["open"]] == ["arg_1"]
        by_system = {row["system"]: row for row in board["systems"]}
        assert by_system["prod"]["n_texts"] == 1
        assert by_system["prod"]["machine_overall"] == 8
        assert by_system["hier"]["machine_overall"] is None
        assert by_system["prod"]["avg_rank"] == prod["my_rank"]
        assert sum(row["wins"] for row in board["systems"]) == 1

    def test_machine_score_out_of_range_is_rejected(self):
        bundle = make_bundle()
        bundle["machine_scores"] = {"arg_1": {"prod": {"overall": 11}}}
        with pytest.raises(Exception, match="less than or equal"):
            BatchBundle(**bundle)

    def test_machine_score_can_be_a_mean_of_judges(self):
        bundle = make_bundle()
        bundle["machine_scores"] = {
            "arg_1": {"prod": {"overall": 8.5, "coverage": 9.0}}
        }
        parsed = BatchBundle(**bundle)
        assert parsed.machine_scores["arg_1"]["prod"].overall == pytest.approx(8.5)
