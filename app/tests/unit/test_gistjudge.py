"""Blind gist judging back-office: blinding, judging, scoring and export."""

import itertools
import random
from collections import Counter, defaultdict

import pytest
from usso import UserData

from apps.gistjudge import routes, services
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
        assert src["words"] == 100

        key = {p["pair"]: p for p in bundle["pairs"]}
        pv = (await client.get(f"{BASE}/batches/flow1/pairs/P01")).json()
        assert set(pv) == {"pair", "sid", "A", "B", "judgment"}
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

        # complete -> results available even before reveal; compare with the lab algorithm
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

    async def test_partial_batch_reveal_lists_unscored(self, client, as_judge):
        bundle = make_bundle("flow2")
        assert (
            await client.post(f"{BASE}/batches/import", json=bundle)
        ).status_code == 200
        await client.put(
            f"{BASE}/batches/flow2/pairs/P02/judgment", json={"verdict": "tie"}
        )
        assert (await client.get(f"{BASE}/batches/flow2/results")).status_code == 409
        await client.post(f"{BASE}/batches/flow2/reveal")
        res = (await client.get(f"{BASE}/batches/flow2/results")).json()
        assert (
            res["n_scored"] == 1
            and len(res["unscored"]) == 11
            and "P02" not in res["unscored"]
        )
        assert all(res["record"][s]["win_rate"] is None for s in SYSTEMS)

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
