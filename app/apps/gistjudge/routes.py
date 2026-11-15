"""
Back-office API for blind judging of gist (لب مطلب) and OCR candidates.

Mounted at ``/backoffice/compare``. Every route needs a judge (see
``services.is_judge``). Until a batch is revealed, no response carries a
system name; ``/results`` and ``/export`` answer 409 before that.
"""

from datetime import datetime
from typing import Any, cast

from fastapi import APIRouter, Depends, Query
from fastapi_mongo_base.utils import timezone
from usso import UserData

from utils.auth import require_user_id
from utils.usso import get_usso

from . import services
from .models import GistBatch, GistJudgment, GistPair, GistSource
from .schemas import (
    BatchBundle,
    BatchDetail,
    BatchKind,
    BatchSummary,
    Dimension,
    ImportResult,
    JudgmentIn,
    JudgmentView,
    MeView,
    PairView,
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


@router.get("/batches", response_model=list[BatchSummary])
async def list_batches(uid: str = Depends(judge_id)) -> list[BatchSummary]:
    """All batches with this judge's progress."""
    out: list[BatchSummary] = []
    for b in await GistBatch.find_all().sort("-created_at").to_list():
        pairs = await GistPair.find(GistPair.batch == b.batch).to_list()
        judged = await services.judgments_for(b.batch, uid)
        n_pairs = len(pairs)
        out.append(
            BatchSummary(
                batch=b.batch,
                kind=cast("BatchKind", b.kind),
                created=b.created,
                n_texts=len({p.sid for p in pairs}),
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
    judged = await services.judgments_for(batch, uid)
    texts = [
        TextProgress(
            sid=s.sid,
            family=s.family,
            lang=s.lang,
            words=s.words,
            n_images=len(s.images),
            pairs=[p.pair for p in pairs if p.sid == s.sid],
            judged=[p.pair for p in pairs if p.sid == s.sid and p.pair in judged],
        )
        for s in sources
    ]
    return BatchDetail(
        batch=b.batch,
        kind=cast("BatchKind", b.kind),
        created=b.created,
        revealed=services.is_revealed(b),
        complete=len(pairs) > 0 and len(judged) >= len(pairs),
        texts=texts,
    )


@router.get("/batches/{batch}/sources/{sid}", response_model=SourceView)
async def source(batch: str, sid: str, uid: str = Depends(judge_id)) -> SourceView:
    """Full source text plus reference summaries."""
    b = await _batch(batch)
    s = await GistSource.find_one(GistSource.batch == batch, GistSource.sid == sid)
    if s is None:
        services.raise_not_found(f"text {sid}")
    return SourceView(
        sid=s.sid,
        kind=cast("BatchKind", b.kind),
        family=s.family,
        lang=s.lang,
        words=s.words,
        text=s.text,
        images=s.images,
        reference_summaries=s.reference_summaries,
    )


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


@router.post("/batches/{batch}/reveal")
async def reveal(batch: str, uid: str = Depends(judge_id)) -> dict[str, Any]:
    """Unblind a batch: from now on results and export name the systems."""
    b = await _batch(batch)
    if not services.is_revealed(b):
        b.revealed_at = datetime.now(timezone.tz)
        b.revealed_by = uid
        await b.save()
    return {"batch": b.batch, "revealed": True}


async def _unblinded(batch: str, uid: str) -> tuple[GistBatch, dict[str, Any]]:
    b = await _batch(batch)
    pairs = await GistPair.find(GistPair.batch == batch).to_list()
    judged = await services.judgments_for(batch, uid)
    complete = len(pairs) > 0 and len(judged) >= len(pairs)
    if not services.is_revealed(b) and not complete:
        services.raise_still_blind()
    sources = await GistSource.find(GistSource.batch == batch).to_list()
    result = services.score(
        services.key_rows(pairs),
        services.judgment_rows(judged),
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
