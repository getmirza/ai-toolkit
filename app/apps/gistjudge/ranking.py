"""Blind sample rankings and their projection into the existing scorecard."""

from hashlib import sha256

from .models import GistPair, GistRanking
from .schemas import RankingCandidate


def candidate_sides(pairs: list[GistPair]) -> dict[str, tuple[str, str, list[str]]]:
    """Use the first stored occurrence of each system as its blind identifier."""
    sides: dict[str, tuple[str, str, list[str]]] = {}
    for pair in sorted(pairs, key=lambda p: p.pair):
        sides.setdefault(pair.a_system, (f"{pair.id}-a", pair.a_text, pair.a_images))
        sides.setdefault(pair.b_system, (f"{pair.id}-b", pair.b_text, pair.b_images))
    return sides


def candidate_set(pairs: list[GistPair]) -> str:
    """Fingerprint the imported sample version."""
    ids = sorted(str(pair.id) for pair in pairs)
    return sha256(",".join(ids).encode()).hexdigest()


def candidates(pairs: list[GistPair]) -> list[RankingCandidate]:
    """Expose texts and images without system identities."""
    return [
        RankingCandidate(id=key, text=text, images=images)
        for key, text, images in candidate_sides(pairs).values()
    ]


def pair_verdicts(
    pairs: list[GistPair], ranks: dict[str, int]
) -> dict[str, dict[str, str]]:
    """Map each key pair to its verdict using the sample ranks."""
    result = {}
    for pair in pairs:
        a, b = ranks[pair.a_system], ranks[pair.b_system]
        verdict = "tie" if a == b else "A" if a < b else "B"
        result[pair.pair] = {"verdict": verdict}
    return result


def ranked_rows(
    pairs: list[GistPair], rankings: list[GistRanking]
) -> dict[str, dict[str, str]]:
    """Project current rankings into score rows for this batch."""
    by_sample: dict[str, list[GistPair]] = {}
    for pair in pairs:
        by_sample.setdefault(pair.sid, []).append(pair)
    rows = {}
    for ranking in rankings:
        group = by_sample.get(ranking.sid, [])
        if not group or ranking.candidate_set != candidate_set(group):
            continue
        if ranking.none_acceptable:
            rows.update({pair.pair: {"verdict": "both_bad"} for pair in group})
        else:
            rows.update(pair_verdicts(group, ranking.ranks))
    return rows
