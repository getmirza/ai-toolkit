"""
Back-office API for blind judging of gist (لب مطلب) and OCR candidates.

Mounted at ``/backoffice/compare``. Every route needs a judge (see
``services.is_judge``). Until a batch is revealed, no response carries a
system name; ``/results`` and ``/export`` answer 409 before that.
"""

from collections import defaultdict
from datetime import datetime
from typing import Any, cast

from beanie import PydanticObjectId
from beanie.odm.utils.dump import get_dict
from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException, Query, Response
from fastapi_mongo_base.utils import timezone
from usso import UserData

from apps.backoffice import prejudgment as assistant
from utils.auth import require_user_id
from utils.usso import get_usso

from . import images, prejudgment, ranking, services
from .models import (
    GistBatch,
    GistFeedback,
    GistJudgment,
    GistPair,
    GistRanking,
    GistSource,
)
from .schemas import (
    BatchBundle,
    BatchDetail,
    BatchKind,
    BatchSummary,
    Dimension,
    FeedbackIn,
    ImportResult,
    JudgmentIn,
    JudgmentView,
    MeView,
    PairView,
    RankingIn,
    RankingView,
    SourceView,
    TextProgress,
    Verdict,
)

router = APIRouter(prefix="/backoffice/compare", tags=["Back-office: gist judging"])
auth = get_usso(raise_exception=True)


def judge_id(user: UserData = Depends(auth)) -> str:
    """Return the authenticated judge's user id (403 for everyone else)."""
    return services.require_judge(user)


async def _batch(batch: str) -> GistBatch:
    found = await GistBatch.find_one(GistBatch.batch == batch)
    if found is None:
        services.raise_not_found(f"batch {batch}")
    return found


def _judgment_view(j: GistJudgment) -> JudgmentView:
    return JudgmentView(
        pair=j.pair,
        sid=j.sid,
        verdict=cast("Verdict", j.verdict),
        dimension=cast("Dimension | None", j.dimension),
        reason=j.reason,
        scores=j.scores,
        updated_at=j.updated_at.isoformat(),
    )


@router.get("/me", response_model=MeView)
async def me(user: UserData = Depends(auth)) -> MeView:
    """Tell the browser whether this user may judge (and their id, for setup)."""
    return MeView(user_id=require_user_id(user), allowed=services.is_judge(user))


async def _progress(
    batch: str,
    uid: str,
    pairs: list[GistPair],
    rankings: list[GistRanking] | None = None,
) -> dict[str, dict[str, Any]]:
    legacy = await services.judgments_for(batch, uid)
    rows = services.judgment_rows({
        p.pair: legacy[p.pair]
        for p in pairs
        if p.pair in legacy
        and (legacy[p.pair].sid, legacy[p.pair].a_system, legacy[p.pair].b_system)
        == (p.sid, p.a_system, p.b_system)
    })
    if rankings is None:
        rankings = await GistRanking.find(
            GistRanking.batch == batch, GistRanking.judge_user_id == uid
        ).to_list()
    return {**rows, **ranking.ranked_rows(pairs, rankings)}


@router.get("/batches", response_model=list[BatchSummary])
async def list_batches(uid: str = Depends(judge_id)) -> list[BatchSummary]:
    """All batches with this judge's progress."""
    out: list[BatchSummary] = []
    rankings_by_batch: dict[str, list[GistRanking]] = defaultdict(list)
    for saved in await GistRanking.find(GistRanking.judge_user_id == uid).to_list():
        rankings_by_batch[saved.batch].append(saved)
    for b in await GistBatch.find_all().sort("-created_at").to_list():
        pairs = await GistPair.find(GistPair.batch == b.batch).to_list()
        judged = await _progress(b.batch, uid, pairs, rankings_by_batch[b.batch])
        n_pairs = len(pairs)
        samples = {p.sid for p in pairs}
        pending = {p.sid for p in pairs if p.pair not in judged}
        out.append(
            BatchSummary(
                batch=b.batch,
                kind=cast("BatchKind", b.kind),
                created=b.created,
                n_texts=len(samples),
                n_judged_texts=len(samples - pending),
                n_pairs=n_pairs,
                judged=len(judged),
                revealed=services.is_revealed(b),
                complete=n_pairs > 0 and len(judged) >= n_pairs,
            )
        )
    return out


@router.post("/batches/import", response_model=ImportResult)
async def import_batch(
    bundle: BatchBundle,
    replace: bool = Query(default=False),
    uid: str = Depends(judge_id),
) -> ImportResult:
    """Load a batch from the lab bundle (sources + candidates + key)."""
    batch, replaced = await services.import_bundle(bundle, user_id=uid, replace=replace)
    return ImportResult(
        batch=batch.batch,
        n_sources=len(bundle.sources),
        n_pairs=len(bundle.pairs),
        replaced=replaced,
    )


@router.get("/batches/{batch}", response_model=BatchDetail)
async def batch_detail(batch: str, uid: str = Depends(judge_id)) -> BatchDetail:
    """Per-text progress of a batch; pair ids only, no systems."""
    b = await _batch(batch)
    sources = await GistSource.find(GistSource.batch == batch).sort("sid").to_list()
    pairs = await GistPair.find(GistPair.batch == batch).sort("pair").to_list()
    judged = await _progress(batch, uid, pairs)
    by_sample: dict[str, list[str]] = {}
    for p in pairs:
        by_sample.setdefault(p.sid, []).append(p.pair)
    texts = [
        TextProgress(
            sid=s.sid,
            family=s.family,
            lang=s.lang,
            words=s.words,
            n_images=len(s.images),
            pairs=by_sample[s.sid],
            judged=[pair for pair in by_sample[s.sid] if pair in judged],
        )
        for s in sources
        if s.sid in by_sample
    ]
    return BatchDetail(
        batch=b.batch,
        kind=cast("BatchKind", b.kind),
        created=b.created,
        revealed=services.is_revealed(b),
        complete=len(pairs) > 0 and len(judged) >= len(pairs),
        texts=texts,
    )


async def _source(batch: str, sid: str) -> GistSource:
    s = await GistSource.find_one(GistSource.batch == batch, GistSource.sid == sid)
    if s is None:
        services.raise_not_found(f"text {sid}")
    return s


@router.get("/batches/{batch}/sources/{sid}", response_model=SourceView)
async def source(
    batch: str,
    sid: str,
    inline_images: bool = True,
    uid: str = Depends(judge_id),
) -> SourceView:
    """
    Return the full source text plus reference summaries.

    ``inline_images=false`` gives picture addresses instead of the pictures.
    """
    b = await _batch(batch)
    s = await _source(batch, sid)
    return SourceView(
        sid=s.sid,
        kind=cast("BatchKind", b.kind),
        family=s.family,
        lang=s.lang,
        words=s.words,
        text=s.text,
        images=s.images
        if inline_images
        else images.addresses(images.source_base(batch, sid), s.images),
        reference_summaries=s.reference_summaries,
    )


@router.get("/batches/{batch}/sources/{sid}/images/{n}")
async def source_image(
    batch: str, sid: str, n: int, uid: str = Depends(judge_id)
) -> Response:
    """Return one page picture of the original."""
    await _batch(batch)
    return images.picture((await _source(batch, sid)).images, n)


@router.get("/batches/{batch}/sources/{sid}/candidates/{candidate}/images/{n}")
async def candidate_image(
    batch: str, sid: str, candidate: str, n: int, uid: str = Depends(judge_id)
) -> Response:
    """Return one rebuilt page picture of a blind candidate (``<pair id>-a|b``)."""
    pair_id, _, side = candidate.rpartition("-")
    if side not in {"a", "b"} or not ObjectId.is_valid(pair_id):
        services.raise_not_found(f"candidate {candidate}")
    p = await GistPair.find_one(
        GistPair.id == PydanticObjectId(pair_id),
        GistPair.batch == batch,
        GistPair.sid == sid,
    )
    if p is None:
        services.raise_not_found(f"candidate {candidate}")
    return images.picture(p.a_images if side == "a" else p.b_images, n)


@router.get("/batches/{batch}/pairs/{pair}", response_model=PairView)
async def pair_view(batch: str, pair: str, uid: str = Depends(judge_id)) -> PairView:
    """One blinded pair with this judge's judgment, if any."""
    b = await _batch(batch)
    p = await GistPair.find_one(GistPair.batch == batch, GistPair.pair == pair)
    if p is None:
        services.raise_not_found(f"pair {pair}")
    j = await GistJudgment.find_one(
        GistJudgment.batch == batch,
        GistJudgment.pair == pair,
        GistJudgment.judge_user_id == uid,
    )
    return PairView(
        pair=p.pair,
        sid=p.sid,
        kind=cast("BatchKind", b.kind),
        A=p.a_text,
        B=p.b_text,
        A_images=p.a_images,
        B_images=p.b_images,
        judgment=_judgment_view(j) if j else None,
    )


@router.put("/batches/{batch}/pairs/{pair}/judgment", response_model=JudgmentView)
async def put_judgment(
    batch: str, pair: str, data: JudgmentIn, uid: str = Depends(judge_id)
) -> JudgmentView:
    """Save or change this judge's verdict on a pair."""
    b = await _batch(batch)
    p = await GistPair.find_one(GistPair.batch == batch, GistPair.pair == pair)
    if p is None:
        services.raise_not_found(f"pair {pair}")
    services.check_judgment_axes(b.kind, data)
    return _judgment_view(await services.save_judgment(p, data, judge_user_id=uid))


async def _sample_pairs(batch: str, sid: str) -> list[GistPair]:
    pairs = await GistPair.find(GistPair.batch == batch, GistPair.sid == sid).to_list()
    if not pairs:
        services.raise_not_found(f"sample {sid}")
    return pairs


async def _assistant_evidence(batch: str, sid: str) -> assistant.Evidence:
    entry = await _batch(batch)
    source_row = await GistSource.find_one(
        GistSource.batch == batch, GistSource.sid == sid
    )
    if source_row is None:
        services.raise_not_found(f"text {sid}")
    return prejudgment.build(
        cast("BatchKind", entry.kind),
        batch,
        source_row,
        await _sample_pairs(batch, sid),
    )


@router.get("/batches/{batch}/sources/{sid}/prejudgment")
async def read_prejudgment(
    batch: str, sid: str, uid: str = Depends(judge_id)
) -> assistant.PrejudgmentView | None:
    """Read the current proposal without starting model work."""
    return await assistant.get_proposal(
        await _assistant_evidence(batch, sid), uid, False
    )


@router.post("/batches/{batch}/sources/{sid}/prejudgment")
async def generate_prejudgment(
    batch: str, sid: str, uid: str = Depends(judge_id)
) -> assistant.PrejudgmentView | None:
    """Generate or reuse the assistant proposal for this sample."""
    return await assistant.get_proposal(
        await _assistant_evidence(batch, sid), uid, True
    )


@router.put("/batches/{batch}/sources/{sid}/prejudgment/{version}")
async def save_prejudgment_review(
    batch: str,
    sid: str,
    version: str,
    data: assistant.ReviewIn,
    uid: str = Depends(judge_id),
) -> assistant.ReviewIn:
    """Confirm or correct the proposal without changing any vote."""
    return await assistant.review_proposal(
        await _assistant_evidence(batch, sid), uid, version, data
    )


@router.get("/batches/{batch}/sources/{sid}/ranking", response_model=RankingView)
async def get_ranking(
    batch: str,
    sid: str,
    inline_images: bool = True,
    uid: str = Depends(judge_id),
) -> RankingView:
    """
    Return blinded candidates and the judge's current ranks.

    ``inline_images=false`` gives picture addresses instead of the pictures.
    """
    await _batch(batch)
    pairs = await _sample_pairs(batch, sid)
    version = ranking.candidate_set(pairs)
    saved = await GistRanking.find_one(
        GistRanking.batch == batch,
        GistRanking.sid == sid,
        GistRanking.judge_user_id == uid,
    )
    current = saved if saved and saved.candidate_set == version else None
    ranks = current.ranks if current else {}
    return RankingView(
        candidate_set=version,
        candidates=ranking.candidates(pairs)
        if inline_images
        else [
            c.model_copy(
                update={
                    "images": images.addresses(
                        images.candidate_base(batch, sid, c.id), c.images
                    )
                }
            )
            for c in ranking.candidates(pairs)
        ],
        ranks={
            blind_id: ranks[system]
            for system, (blind_id, _, _) in ranking.candidate_sides(pairs).items()
            if system in ranks
        },
        none_acceptable=bool(current and current.none_acceptable),
    )


@router.put("/batches/{batch}/sources/{sid}/ranking", response_model=RankingIn)
async def put_ranking(
    batch: str, sid: str, data: RankingIn, uid: str = Depends(judge_id)
) -> RankingIn:
    """Atomically replace the judge's ranking for a current sample."""
    await _batch(batch)
    pairs = await _sample_pairs(batch, sid)
    if data.candidate_set != ranking.candidate_set(pairs):
        raise HTTPException(409, "The sample changed. Reload the ranking.")
    sides = ranking.candidate_sides(pairs)
    rejected_unranked = data.none_acceptable and not data.ranks
    if not rejected_unranked and (
        data.ranks.keys() != {side[0] for side in sides.values()}
        or any(not 1 <= rank <= len(sides) for rank in data.ranks.values())
    ):
        raise HTTPException(422, "Provide a valid rank for every candidate.")
    key = {"batch": batch, "sid": sid, "judge_user_id": uid}
    payload = GistRanking(
        **key,
        candidate_set=data.candidate_set,
        ranks={
            system: data.ranks[side[0]]
            for system, side in sides.items()
            if side[0] in data.ranks
        },
        none_acceptable=data.none_acceptable,
    )
    saved = {"ranks", "candidate_set", "none_acceptable"}
    await GistRanking.get_pymongo_collection().update_one(
        key,
        {
            "$set": {field: getattr(payload, field) for field in saved},
            "$setOnInsert": get_dict(
                payload, to_db=True, exclude={*saved, "revision_id"}
            ),
        },
        upsert=True,
    )
    return data


@router.post("/batches/{batch}/reveal")
async def reveal(batch: str, uid: str = Depends(judge_id)) -> dict[str, Any]:
    """Unblind a batch: from now on results and export name the systems."""
    b = await _batch(batch)
    if not services.is_revealed(b):
        pairs = await GistPair.find(GistPair.batch == batch).to_list()
        if not pairs or len(await _progress(batch, uid, pairs)) != len(pairs):
            services.raise_still_blind()
        b.revealed_at = datetime.now(timezone.tz)
        b.revealed_by = uid
        await b.save()
    return {"batch": b.batch, "revealed": True}


async def _unblinded(batch: str, uid: str) -> tuple[GistBatch, dict[str, Any]]:
    b = await _batch(batch)
    pairs = await GistPair.find(GistPair.batch == batch).to_list()
    judged = await _progress(batch, uid, pairs)
    if not services.is_revealed(b):
        services.raise_still_blind()
    sources = await GistSource.find(GistSource.batch == batch).to_list()
    result = services.score(
        services.key_rows(pairs),
        judged,
        list(b.systems),
        {s.sid: s.family for s in sources},
    )
    return b, result


@router.get("/batches/{batch}/results")
async def results(batch: str, uid: str = Depends(judge_id)) -> dict[str, Any]:
    """Unblinded scoreboard, same numbers as ``score_pairs.py``."""
    b, result = await _unblinded(batch, uid)
    return {
        "batch": b.batch,
        "kind": b.kind,
        "created": b.created,
        "system_labels": b.systems,
        "revealed_at": b.revealed_at.isoformat() if b.revealed_at else None,
        **result,
    }


@router.get("/batches/{batch}/export")
async def export(batch: str, uid: str = Depends(judge_id)) -> dict[str, Any]:
    """Judgments as JSON for ``score_pairs.py --judgments``."""
    b, result = await _unblinded(batch, uid)
    return {
        "batch": b.batch,
        "kind": b.kind,
        "created": b.created,
        "systems": b.systems,
        "judge_user_id": uid,
        "exported_at": datetime.now(timezone.tz).isoformat(),
        "rows": [
            {
                k: r[k]
                for k in (
                    "pair",
                    "sid",
                    "A",
                    "B",
                    "verdict",
                    "dimension",
                    "reason",
                    "scores",
                )
            }
            for r in result["rows"]
        ],
        "unscored": result["unscored"],
    }


# ----------------------------------------------------------------------------
# showcase: a text opens (names, machine scores, edits) once the caller ranked it


async def _my_rankings(batch: str, uid: str) -> dict[str, GistRanking]:
    """Return the caller's current rankings of a batch, keyed by text."""
    pairs = await GistPair.find(GistPair.batch == batch).to_list()
    by_sid: dict[str, list[GistPair]] = defaultdict(list)
    for pair in pairs:
        by_sid[pair.sid].append(pair)
    rows = await GistRanking.find(
        GistRanking.batch == batch, GistRanking.judge_user_id == uid
    ).to_list()
    return {
        r.sid: r
        for r in rows
        if r.sid in by_sid and r.candidate_set == ranking.candidate_set(by_sid[r.sid])
    }


async def _open_text(
    batch: str, sid: str, uid: str
) -> tuple[GistBatch, GistRanking | None]:
    """Refuse (409) a text the caller has not ranked, unless the batch is revealed."""
    b = await _batch(batch)
    mine = (await _my_rankings(batch, uid)).get(sid)
    if mine is None and not services.is_revealed(b):
        services.raise_still_blind()
    return b, mine


@router.get("/batches/{batch}/sources/{sid}/showcase")
async def text_showcase(
    batch: str, sid: str, uid: str = Depends(judge_id)
) -> dict[str, Any]:
    """One text: every system's output, named and scored, with the caller's edits."""
    b, mine = await _open_text(batch, sid, uid)
    source = await GistSource.find_one(GistSource.batch == batch, GistSource.sid == sid)
    if source is None:
        services.raise_not_found(f"text {sid}")
    sides = ranking.candidate_sides(await _sample_pairs(batch, sid))
    feedback = {
        f.system: f
        for f in await GistFeedback.find(
            GistFeedback.batch == batch,
            GistFeedback.sid == sid,
            GistFeedback.judge_user_id == uid,
        ).to_list()
    }
    rows = []
    for system, (_, text, pictures) in sides.items():
        info = b.system_info.get(system, {})
        note = feedback.get(system)
        rows.append({
            "system": system,
            "label": b.systems.get(system, system),
            "model": info.get("model", ""),
            "public": info.get("public", ""),
            "text": text,
            "images": pictures,
            "machine": source.machine_scores.get(system),
            "my_rank": mine.ranks.get(system) if mine else None,
            "feedback": {
                "edited_text": note.edited_text,
                "note": note.note,
                "updated_at": note.updated_at.isoformat(),
            }
            if note
            else None,
        })
    rows.sort(
        key=lambda r: (
            r["my_rank"] or 99,
            -((r["machine"] or {}).get("overall") or 0),
        )
    )
    return {
        "batch": batch,
        "sid": sid,
        "family": source.family,
        "words": source.words,
        "text": source.text,
        "reference_summaries": source.reference_summaries,
        "machine_judge": b.machine_judge,
        "none_acceptable": bool(mine and mine.none_acceptable),
        "rows": rows,
    }


@router.put("/batches/{batch}/sources/{sid}/feedback/{system}")
async def put_feedback(
    batch: str, sid: str, system: str, data: FeedbackIn, uid: str = Depends(judge_id)
) -> FeedbackIn:
    """Save the caller's edited summary and note for one output of an open text."""
    b, _ = await _open_text(batch, sid, uid)
    if system not in b.systems:
        services.raise_not_found(f"system {system}")
    key = {"batch": batch, "sid": sid, "system": system, "judge_user_id": uid}
    payload = GistFeedback(**key, **data.model_dump())
    saved = {"edited_text", "note"}
    await GistFeedback.get_pymongo_collection().update_one(
        key,
        {
            "$set": {**data.model_dump(), "updated_at": datetime.now(timezone.tz)},
            "$setOnInsert": get_dict(
                payload, to_db=True, exclude={*saved, "updated_at", "revision_id"}
            ),
        },
        upsert=True,
    )
    return data


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 2) if values else None


@router.get("/batches/{batch}/showcase")
async def batch_showcase(batch: str, uid: str = Depends(judge_id)) -> dict[str, Any]:
    """Scoreboard over the texts open to the caller; closed texts add nothing."""
    b = await _batch(batch)
    mine = await _my_rankings(batch, uid)
    revealed = services.is_revealed(b)
    sources = await GistSource.find(GistSource.batch == batch).to_list()
    texts = sorted(
        (
            {
                "sid": s.sid,
                "family": s.family,
                "words": s.words,
                "open": revealed or s.sid in mine,
            }
            for s in sources
        ),
        key=lambda t: t["sid"],
    )
    open_sources = [s for s in sources if revealed or s.sid in mine]
    systems = []
    if open_sources:
        for system, label in b.systems.items():
            info = b.system_info.get(system, {})
            scores = [
                s.machine_scores[system]
                for s in open_sources
                if system in s.machine_scores
            ]
            ranks = [
                mine[s.sid].ranks[system]
                for s in open_sources
                if s.sid in mine and system in mine[s.sid].ranks
            ]
            systems.append({
                "system": system,
                "label": label,
                "model": info.get("model", ""),
                "public": info.get("public", ""),
                "n_texts": len(open_sources),
                "machine_overall": _mean([
                    x["overall"] for x in scores if x.get("overall")
                ]),
                "machine_coverage": _mean([
                    x["coverage"] for x in scores if x.get("coverage")
                ]),
                "machine_faithfulness": _mean([
                    x["faithfulness"] for x in scores if x.get("faithfulness")
                ]),
                "avg_rank": _mean(ranks),
                "wins": sum(rank == 1 for rank in ranks),
            })
        systems.sort(key=lambda r: (r["avg_rank"] or 99, -(r["machine_overall"] or 0)))
    return {
        "batch": batch,
        "created": b.created,
        "machine_judge": b.machine_judge,
        "revealed": revealed,
        "texts": texts,
        "systems": systems,
    }
