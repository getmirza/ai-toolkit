"""
Import, blinding and scoring for the gist judging back-office.

``score`` is a port of ``lab/summarization/src/lab/score_pairs.py`` and must
give the same numbers; ``clean`` mirrors ``blind_pairs.clean``.
"""

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from datetime import datetime
from typing import Any, NoReturn

from fastapi_mongo_base.core.exceptions import BaseHTTPException
from fastapi_mongo_base.utils import timezone

from server.config import Settings
from utils.auth import can_act_on_behalf, require_user_id

from .models import GistBatch, GistJudgment, GistPair, GistSource
from .schemas import (
    DIMENSIONS_BY_KIND,
    SCORE_AXES_BY_KIND,
    BatchBundle,
    BundleCandidate,
    BundleSource,
    JudgmentIn,
    PairScores,
)

_LABELS = (
    r"(?:The )?[Gg]ist|Bottom line|Reasoning(?: and key links)?|Key (?:points|links)"
    r"|Limits|Conclusion|لب مطلب|خلاصه(?: \(لب مطلب\))?|مراحل استدلال|محدودیت‌ها|نتیجه"  # ruff: ignore[ambiguous-unicode-character-string]
)
_LABEL_RE = re.compile(rf"^\s*(?:{_LABELS})\s*:\s*", re.M)


def clean(text: str) -> str:
    """Strip bold markers and leading section labels that could reveal a system."""
    return _LABEL_RE.sub("", text.replace("**", "")).strip()


def word_count(text: str) -> int:
    """Whitespace word count, as the lab manifest counts it."""
    return len(text.split())


def is_judge(user: object) -> bool:
    """
    Return True when the caller may use the judging back-office.

    Allowed: admin on the AI service (``admin:ai/*``) or a user id listed in
    ``GIST_JUDGE_USER_IDS``.
    """
    if can_act_on_behalf(user):
        return True
    uid = getattr(user, "uid", None) or getattr(user, "user_id", None)
    return isinstance(uid, str) and uid in Settings.gist_judge_user_ids


def require_judge(user: object) -> str:
    """Return the judge's user id or raise 403."""
    uid = require_user_id(user)
    if not is_judge(user):
        raise BaseHTTPException(
            status_code=403,
            error_code="gist_judge_forbidden",
            detail=f"User {uid} is not allowed to judge gist batches",
            message={
                "en": "You are not allowed to use the judging back-office.",
                "fa": "شما به بک‌آفیس داوری دسترسی ندارید.",
            },
        )
    return uid


def raise_not_found(what: str) -> NoReturn:
    """Raise 404 for a missing batch, text or pair."""
    raise BaseHTTPException(
        status_code=404,
        error_code="gist_not_found",
        detail=f"{what} not found",
        message={"en": f"{what} not found", "fa": "موردی پیدا نشد."},
    )


def raise_still_blind() -> NoReturn:
    """Raise 409 when results are requested before unblinding."""
    raise BaseHTTPException(
        status_code=409,
        error_code="gist_still_blind",
        detail="Batch is not unblinded yet",
        message={
            "en": "Finish judging and reveal the batch first.",
            "fa": "اول داوری را تمام کن و «پایان داوری و نمایش نتایج» را بزن.",
        },
    )


# ----------------------------------------------------------------------------
# import


def candidate_parts(value: str | BundleCandidate) -> tuple[str, list[str]]:
    """Return a candidate's text and pictures (old bundles hold a bare string)."""
    if isinstance(value, str):
        return value, []
    return value.text, list(value.images)


def prepare_text(kind: str, text: str) -> str:
    """
    Return the candidate text as it is shown to the judge.

    Gist text is cleaned of labels and bold that could reveal a system. OCR text
    is Markdown the judge must see as the engine wrote it: ``clean`` would eat
    words such as «نتیجه» or «خلاصه» from real page content, so it never runs.
    """
    return clean(text) if kind == "gist" else text


def _check_source_content(kind: str, source: BundleSource) -> None:
    """Gist sources need text; OCR sources need page images or text."""
    if kind == "gist" and not source.text.strip():
        _fail_bundle(f"source {source.id}: text is empty")
    if kind == "ocr" and not (source.text.strip() or source.images):
        _fail_bundle(f"source {source.id}: needs page images or text")


def validate_bundle(bundle: BatchBundle) -> None:
    """Reject a bundle whose key points at systems or texts it does not carry."""
    for s in bundle.sources:
        _check_source_content(bundle.kind, s)
    sids = {s.id for s in bundle.sources}
    for p in bundle.pairs:
        if p.sid not in sids:
            _fail_bundle(f"pair {p.pair}: unknown source {p.sid}")
        for side in (p.A, p.B):
            if side not in bundle.systems:
                _fail_bundle(f"pair {p.pair}: unknown system {side}")
            if p.sid not in bundle.candidates.get(side, {}):
                _fail_bundle(f"pair {p.pair}: no {side} candidate for {p.sid}")
    pair_ids = [p.pair for p in bundle.pairs]
    if len(set(pair_ids)) != len(pair_ids):
        _fail_bundle("duplicate pair ids")
    if len(sids) != len(bundle.sources):
        _fail_bundle("duplicate source ids")


def _fail_bundle(why: str) -> NoReturn:
    raise BaseHTTPException(
        status_code=422,
        error_code="gist_bad_bundle",
        detail=why,
        message={"en": f"Invalid bundle: {why}", "fa": f"فایل دسته معتبر نیست: {why}"},
    )


async def import_bundle(
    bundle: BatchBundle, *, user_id: str, replace: bool
) -> tuple[GistBatch, bool]:
    """
    Store a batch's sources and pairs; return the batch and whether it replaced one.

    Judgments are kept on replace: they carry their own A/B systems.
    """
    validate_bundle(bundle)
    existing = await GistBatch.find_one(GistBatch.batch == bundle.batch)
    if existing and not replace:
        raise BaseHTTPException(
            status_code=409,
            error_code="gist_batch_exists",
            detail=f"Batch {bundle.batch} already exists",
            message={
                "en": "This batch already exists; import again with replace.",
                "fa": "این دسته قبلاً وارد شده است.",
            },
        )
    # Judgments carry axes of their own kind; mixing would leave them dangling.
    if (
        existing
        and existing.kind != bundle.kind
        and await GistJudgment.find(GistJudgment.batch == bundle.batch).count()
    ):
        raise BaseHTTPException(
            status_code=409,
            error_code="gist_batch_kind_changed",
            detail=f"Batch {bundle.batch} is {existing.kind} and has judgments",
            message={
                "en": "Cannot change the kind of a batch that has judgments.",
                "fa": "نوع دسته‌ای که داوری دارد قابل تغییر نیست.",
            },
        )
    if existing:
        await GistSource.find(GistSource.batch == bundle.batch).delete()
        await GistPair.find(GistPair.batch == bundle.batch).delete()
        existing.kind = bundle.kind
        existing.created = bundle.created
        existing.systems = dict(bundle.systems)
        existing.system_info = {
            k: v.model_dump() for k, v in bundle.system_info.items()
        }
        existing.machine_judge = bundle.machine_judge
        existing.imported_by = user_id
        batch = await existing.save()
    else:
        batch = await GistBatch(
            batch=bundle.batch,
            kind=bundle.kind,
            created=bundle.created,
            systems=dict(bundle.systems),
            system_info={k: v.model_dump() for k, v in bundle.system_info.items()},
            machine_judge=bundle.machine_judge,
            imported_by=user_id,
        ).insert()
    for s in bundle.sources:
        await GistSource(
            batch=bundle.batch,
            sid=s.id,
            family=s.family,
            lang=s.lang,
            words=s.words if s.words is not None else word_count(s.text),
            text=s.text,
            images=list(s.images),
            reference_summaries=list(s.reference_summaries),
            machine_scores={
                system: score.model_dump(exclude_none=True)
                for system, score in bundle.machine_scores.get(s.id, {}).items()
            },
        ).insert()
    for p in bundle.pairs:
        a_text, a_images = candidate_parts(bundle.candidates[p.A][p.sid])
        b_text, b_images = candidate_parts(bundle.candidates[p.B][p.sid])
        await GistPair(
            batch=bundle.batch,
            pair=p.pair,
            sid=p.sid,
            a_system=p.A,
            b_system=p.B,
            a_text=prepare_text(bundle.kind, a_text),
            b_text=prepare_text(bundle.kind, b_text),
            a_images=a_images,
            b_images=b_images,
        ).insert()
    return batch, existing is not None


# ----------------------------------------------------------------------------
# judgments


async def judgments_for(batch: str, judge_user_id: str) -> dict[str, GistJudgment]:
    """Return this judge's judgments of a batch, keyed by pair id."""
    rows = await GistJudgment.find(
        GistJudgment.batch == batch, GistJudgment.judge_user_id == judge_user_id
    ).to_list()
    return {j.pair: j for j in rows}


def check_judgment_axes(kind: str, data: JudgmentIn) -> None:
    """Refuse a main-difference axis or score axis that belongs to another kind."""
    if data.dimension and data.dimension not in DIMENSIONS_BY_KIND[kind]:
        _bad_axis(kind, data.dimension)
    if data.scores:
        allowed = SCORE_AXES_BY_KIND[kind]
        for side in (data.scores.A, data.scores.B):
            for axis, value in side.model_dump().items():
                if value is not None and axis not in allowed:
                    _bad_axis(kind, axis)


def _bad_axis(kind: str, axis: str) -> NoReturn:
    raise BaseHTTPException(
        status_code=422,
        error_code="gist_bad_axis",
        detail=f"Axis {axis} does not exist for a {kind} batch",
        message={
            "en": f"Axis {axis} is not used by {kind} batches.",
            "fa": "این معیار برای این نوع دسته وجود ندارد.",
        },
    )


async def save_judgment(
    pair: GistPair, data: JudgmentIn, *, judge_user_id: str
) -> GistJudgment:
    """Create or overwrite this judge's judgment of a pair."""
    current = await GistJudgment.find_one(
        GistJudgment.batch == pair.batch,
        GistJudgment.pair == pair.pair,
        GistJudgment.judge_user_id == judge_user_id,
    )
    scores = data.scores or PairScores()
    if current is None:
        return await GistJudgment(
            batch=pair.batch,
            pair=pair.pair,
            sid=pair.sid,
            judge_user_id=judge_user_id,
            a_system=pair.a_system,
            b_system=pair.b_system,
            verdict=data.verdict,
            dimension=data.dimension,
            reason=data.reason,
            scores=scores,
        ).insert()
    current.a_system = pair.a_system
    current.b_system = pair.b_system
    current.verdict = data.verdict
    current.dimension = data.dimension
    current.reason = data.reason
    current.scores = scores
    current.updated_at = datetime.now(timezone.tz)
    return await current.save()


def is_revealed(batch: GistBatch) -> bool:
    """Return True once a judge has revealed the batch."""
    return batch.revealed_at is not None


# ----------------------------------------------------------------------------
# scoring (port of score_pairs.py)


def score(
    pairs: Iterable[Mapping[str, Any]],
    judgments: Mapping[str, Mapping[str, Any]],
    systems: list[str],
    family_of: Mapping[str, str],
) -> dict[str, Any]:
    """
    Per-system record, head-to-head, per-family record and win dimensions.

    ``pairs`` are key rows ``{pair, sid, A, B}``; ``judgments`` map a pair id to
    ``{verdict, dimension, reason, ...}``. Pairs without a verdict are listed as
    unscored, exactly as ``score_pairs.py`` does.
    """
    rec: dict[str, Counter[str]] = defaultdict(Counter)
    fam: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    h2h: dict[str, Counter[str]] = defaultdict(Counter)
    dims: dict[str, Counter[str]] = defaultdict(Counter)
    rows: list[dict[str, Any]] = []
    unscored: list[str] = []
    for p in pairs:
        h = judgments.get(p["pair"])
        if not h or not h.get("verdict"):
            unscored.append(p["pair"])
            continue
        v = str(h["verdict"])
        a, b, f = p["A"], p["B"], family_of.get(p["sid"], "?")
        if v in ("A", "B"):
            w, lo = (a, b) if v == "A" else (b, a)
            rec[w]["win"] += 1
            rec[lo]["loss"] += 1
            fam[w, f]["win"] += 1
            fam[lo, f]["loss"] += 1
            h2h[w][lo] += 1
            if h.get("dimension"):
                dims[w][str(h["dimension"])] += 1
        else:
            for s in (a, b):
                rec[s][v] += 1
                fam[s, f][v] += 1
        rows.append({
            "pair": p["pair"],
            "sid": p["sid"],
            "family": f,
            "A": a,
            "B": b,
            "verdict": v,
            "dimension": h.get("dimension") or "",
            "reason": h.get("reason") or "",
            "scores": h.get("scores"),
            "winner": a if v == "A" else b if v == "B" else None,
        })
    families = sorted({f for (_, f) in fam})
    record = {}
    for s in systems:
        c = rec[s]
        wl = c["win"] + c["loss"]
        record[s] = {
            "win": c["win"],
            "loss": c["loss"],
            "tie": c["tie"],
            "both_bad": c["both_bad"],
            "insufficient": c["insufficient"],
            "win_rate": round(c["win"] / wl, 2) if wl else None,
        }
    return {
        "systems": systems,
        "record": record,
        "h2h": {s: {t: h2h[s][t] for t in systems if t != s} for s in systems},
        "families": families,
        "by_family": {
            s: {
                f: {"win": fam[s, f]["win"], "loss": fam[s, f]["loss"]}
                for f in families
            }
            for s in systems
        },
        "dimensions": {s: dict(dims[s].most_common()) for s in systems},
        "rows": rows,
        "unscored": unscored,
        "n_scored": len(rows),
        "n_pairs": len(rows) + len(unscored),
    }


def key_rows(pairs: Iterable[GistPair]) -> list[dict[str, str]]:
    """Pairs as key rows, in pair-id order like the lab key."""
    return [
        {"pair": p.pair, "sid": p.sid, "A": p.a_system, "B": p.b_system}
        for p in sorted(pairs, key=lambda x: x.pair)
    ]


def judgment_rows(judgments: Mapping[str, GistJudgment]) -> dict[str, dict[str, Any]]:
    """Judgments in the shape ``score`` consumes."""
    return {
        pid: {
            "verdict": j.verdict,
            "dimension": j.dimension or "",
            "reason": j.reason,
            "scores": j.scores.model_dump() if j.scores else None,
        }
        for pid, j in judgments.items()
    }
