"""
Interest profile: what each user cares about, built from their library.

One ``LibraryProfile`` per user. The parts that need no model are exact: the
count of external-content inputs, the days they came on, and the real origins
(X account, Telegram/Bale channel, site). The topics come from ONE cheap model
call per user, from titles, origins and short excerpts. The profile keeps no
text: only labels, handles, counts and source uids.

Safe to run every day: a user is rebuilt only when a source of theirs is new
or changed since the profile's ``built_at``. If the model call fails, the old
profile is left as it was and the user is tried again next run. Nothing is
sent to anyone.

Run inside the app container, same settings as the service::

    python -m apps.library.profile --dry-run             # report only (default)
    python -m apps.library.profile --print --user ID     # call the model, print only
    python -m apps.library.profile --run [--user ID] [--limit N] [--max-cost-usd X]
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import logging
import re
import uuid
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import unquote, urlsplit

import yaml

from .models import LibraryProfile, ProfileLlmCall, Source
from .schemas import ProfileLlm, ProfileSource, ProfileTopic

logger = logging.getLogger(__name__)

VERSION = 1
MIN_TOPIC_INPUTS = 3
LONG_RECORDING_MS = 120_000
MAX_ITEMS = 40
EXCERPT_CHARS = 600
MAX_PROMPT_CHARS = 30_000
MAX_TOPICS = 12
MAX_EVIDENCE = 5
MAX_SOURCES = 50
MAX_YOUTUBE_IDS = 100
MAX_OUTPUT_TOKENS = 1500
DEFAULT_USER_CAP_USD = 0.05
DEFAULT_RUN_CAP_USD = 1.0
# Upper list price of the cheap tier (tests/unit/test_prompt_model_chains.py):
# a call is refused before it is made when even this price would pass the cap.
CHEAP_IN_PER_MTOK = 1.0
CHEAP_OUT_PER_MTOK = 4.0
_CHARS_PER_TOKEN = 2  # Persian text, worst case
_PROMPT_FILE = Path(__file__).resolve().parents[1] / (
    "language/promptic/prompts/library_profile.yaml"
)
_PRICES_FILE = Path(__file__).resolve().parents[1] / (
    "language/promptic/model_prices.yaml"
)
_FINISHED = {"completed", "done"}
_EPOCH = datetime.min.replace(tzinfo=UTC)

# Hosts that are test data, or platforms rather than origins of their own.
_IGNORED_HOSTS = {"example.com", "example.org", "example.net", "localhost"}
_X_HOSTS = {"x.com", "twitter.com", "mobile.twitter.com"}
_TELEGRAM_HOSTS = {"t.me", "telegram.me", "telegram.dog"}
_BALE_HOSTS = {"ble.ir", "bale.ai"}
_YOUTUBE_HOSTS = {"youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be"}
_PLATFORM_HOSTS = {
    *_X_HOSTS,
    *_TELEGRAM_HOSTS,
    *_BALE_HOSTS,
    *_YOUTUBE_HOSTS,
    "instagram.com",
    "facebook.com",
    "fb.com",
    "tiktok.com",
    "aparat.com",
    "vimeo.com",
    "linkedin.com",
    "reddit.com",
    "whatsapp.com",
    "wa.me",
    "eitaa.com",
    "rubika.ir",
    "google.com",
    "bit.ly",
}
_X_RESERVED = {
    "i", "home", "search", "explore", "intent", "share", "hashtag", "settings",
    "messages", "notifications", "login", "signup", "compose", "tos", "privacy",
}  # fmt: skip
_CHANNEL_RESERVED = {"s", "joinchat", "addstickers", "share", "proxy", "socks", "c"}
_HANDLE = re.compile(r"^[A-Za-z0-9_.\-]{1,100}$")


# ---------------------------------------------------------------- origins


@dataclass(frozen=True, slots=True)
class Origin:
    """A real origin found in one source: what kind, which handle or site."""

    type: str
    handle: str | None
    name: str | None = None


def _host(url: str) -> str | None:
    try:
        host = (urlsplit(url).hostname or "").lower()
    except ValueError:
        return None
    for prefix in ("www.", "m.", "mobile."):
        host = host.removeprefix(prefix) if host.count(".") > 1 else host
    return host or None


def _first_segment(url: str) -> str | None:
    try:
        parts = [p for p in urlsplit(url).path.split("/") if p]
    except ValueError:
        return None
    if not parts:
        return None
    return unquote(parts[0])


def is_ignored_url(url: str | None) -> bool:
    """Tell test data (example.com and its subdomains) from real links."""
    host = _host(url) if url else None
    return bool(host) and any(
        host == h or host.endswith(f".{h}") for h in _IGNORED_HOSTS
    )


def youtube_video_id(url: str) -> str | None:
    """Return the video id of a YouTube link, or None."""
    from apps.youtube.video_id import parse_youtube_video_id

    host = _host(url)
    if host not in _YOUTUBE_HOSTS:
        return None
    try:
        return parse_youtube_video_id(url)
    except ValueError:
        return None


def origin_of_url(url: str | None) -> Origin | None:
    """
    Name the real origin of a link, or None.

    A YouTube *video* link has no channel in it: its id is kept elsewhere
    (``youtube_video_ids``). Only a channel link names a YouTube channel.
    """
    if not url or is_ignored_url(url):
        return None
    host = _host(url)
    if not host:
        return None
    seg = _first_segment(url)
    if host in _X_HOSTS:
        if seg and seg.lower() not in _X_RESERVED and _HANDLE.match(seg):
            return Origin("x_account", seg.lower())
        return None
    if host in _TELEGRAM_HOSTS or host in _BALE_HOSTS:
        kind = "telegram_channel" if host in _TELEGRAM_HOSTS else "bale_channel"
        if seg and seg.lower() not in _CHANNEL_RESERVED and _HANDLE.match(seg):
            return Origin(kind, seg.lower())
        return None
    if host in _YOUTUBE_HOSTS:
        if seg and (seg.startswith("@") or seg in {"channel", "c", "user"}):
            parts = [p for p in urlsplit(url).path.split("/") if p]
            handle = unquote(parts[0] if seg.startswith("@") else [*parts, ""][1])
            return Origin("youtube_channel", handle.lower()) if handle else None
        return None
    if host in _PLATFORM_HOSTS or any(host.endswith(f".{h}") for h in _PLATFORM_HOSTS):
        return None
    return Origin("domain", host)


def origin_of_forward(source: Source) -> Origin | None:
    """Name the channel a message was forwarded from, if it was one."""
    forward = source.forward_from
    if forward is None or forward.kind != "channel":
        return None
    handle = (forward.username or forward.id or "").lstrip("@").lower() or None
    if handle is None and not forward.title:
        return None
    kind = "bale_channel" if source.origin == "bale" else "telegram_channel"
    return Origin(kind, handle, forward.title)


def origins_of(source: Source) -> list[Origin]:
    """Return every real origin of one source (a forward and its link, at most)."""
    found = [origin_of_forward(source), origin_of_url(source.url)]
    return [o for o in found if o is not None]


# ---------------------------------------------------------------- exact parts


def _utc(moment: datetime | None) -> datetime:
    if moment is None:
        return _EPOCH
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def is_content_input(source: Source) -> bool:
    """
    Tell external content from the user's own words.

    Counts: a link, anything forwarded, a recording or document of at least
    two minutes. Not counted: deleted rows, test links, and rows the metafeed
    itself made (they are feed output, not what the user sent).
    """
    if source.is_deleted or source.origin == "metafeed":
        return False
    if is_ignored_url(source.url):
        return False
    if source.kind == "link" or source.forward_from is not None:
        return True
    return (
        source.kind in {"recording", "document"}
        and (source.duration_ms or 0) >= LONG_RECORDING_MS
    )


@dataclass
class Facts:
    """The profile parts that need no model."""

    inputs: list[Source]
    distinct_days: int
    last_input_at: datetime | None
    sources: list[ProfileSource]
    youtube_video_ids: list[str]
    language: str | None


def _script_language(text: str) -> str | None:
    arabic = len(re.findall(r"[؀-ۿ]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    if arabic + latin < 20:
        return None
    return "fa" if arabic >= latin else "en"


def _language(inputs: list[Source], samples: list[str]) -> str | None:
    votes = Counter(s.language.lower().split("-")[0] for s in inputs if s.language)
    if votes:
        return votes.most_common(1)[0][0]
    guessed = Counter(g for t in samples if (g := _script_language(t)))
    return guessed.most_common(1)[0][0] if guessed else None


def collect_facts(sources: Iterable[Source], samples: list[str] | None = None) -> Facts:
    """Count the content inputs and rank their real origins."""
    inputs = sorted(
        (s for s in sources if is_content_input(s)),
        key=lambda s: (_utc(s.created_at), s.uid),
    )
    days = {_utc(s.created_at).date() for s in inputs}
    groups: dict[tuple[str, str | None, str | None], list[Source]] = {}
    names: dict[tuple[str, str | None, str | None], str | None] = {}
    video_ids: list[str] = []
    for source in inputs:
        for origin in origins_of(source):
            key = (origin.type, origin.handle, None if origin.handle else origin.name)
            groups.setdefault(key, []).append(source)
            names.setdefault(key, origin.name)
        video = youtube_video_id(source.url) if source.url else None
        if video and video not in video_ids:
            video_ids.append(video)
    ranked = []
    for key, members in groups.items():
        last = max(_utc(m.created_at) for m in members)
        ranked.append(
            ProfileSource(
                type=key[0],  # ty: ignore[invalid-argument-type]
                handle=key[1],
                name=names[key] or key[2],
                count=len(members),
                last_seen_at=last,
                evidence=[
                    m.uid
                    for m in sorted(members, key=lambda m: _utc(m.created_at))[
                        -MAX_EVIDENCE:
                    ]
                ],
            )
        )
    ranked.sort(key=lambda p: (-p.count, -_utc(p.last_seen_at).timestamp()))
    return Facts(
        inputs=inputs,
        distinct_days=len(days),
        last_input_at=_utc(inputs[-1].created_at) if inputs else None,
        sources=ranked[:MAX_SOURCES],
        youtube_video_ids=video_ids[-MAX_YOUTUBE_IDS:],
        language=_language(inputs, samples or []),
    )


# ---------------------------------------------------------------- text for the prompt


@dataclass
class Item:
    """One input as the model sees it. Never stored."""

    uid: str
    title: str
    origin: str
    excerpt: str


async def _excerpt(source: Source) -> str:
    """Read the first part of the newest finished job's text (read only)."""
    from apps.ocr.models import OcrTask
    from apps.transcribe.models import TranscribeTask
    from apps.webpage.models import WebpageTask
    from apps.youtube.models import YoutubeTranscriptTask

    models: dict[str, Any] = {
        "transcribe": TranscribeTask,
        "ocr": OcrTask,
        "youtube": YoutubeTranscriptTask,
        "webpage": WebpageTask,
    }
    best: tuple[datetime, str] | None = None
    for ref in source.task_refs:
        model = models.get(ref.kind)
        if model is None:
            continue
        row = await model.get_pymongo_collection().find_one(
            {
                "uid": ref.uid,
                "tenant_id": source.tenant_id,
                "user_id": source.user_id,
                "is_deleted": {"$ne": True},
                "task_status": {"$in": list(_FINISHED)},
            },
            {
                "result": 1,
                "segments": {"$slice": 6},
                "updated_at": 1,
                "created_at": 1,
            },
        )
        if row is None:
            continue
        body = str(row.get("result") or "")
        if not body:
            body = " ".join(
                str(s.get("text") or "")
                for s in row.get("segments") or []
                if isinstance(s, dict)
            )
        body = " ".join(body.split())[:EXCERPT_CHARS]
        if body:
            moment = _utc(row.get("updated_at") or row.get("created_at"))
            if best is None or moment > best[0]:
                best = (moment, body)
    return best[1] if best else ""


def _origin_label(source: Source) -> str:
    return ", ".join(f"{o.type}:{o.handle or o.name}" for o in origins_of(source))


async def load_items(facts: Facts) -> list[Item]:
    """Take the newest inputs (at most ``MAX_ITEMS``) with a short excerpt each."""
    return [
        Item(
            uid=source.uid,
            title=(source.title or "")[:200],
            origin=_origin_label(source),
            excerpt=await _excerpt(source),
        )
        for source in facts.inputs[-MAX_ITEMS:]
    ]


def build_prompt(items: list[Item]) -> str:
    """One numbered block per item, cut so the whole prompt stays under the cap."""
    blocks: list[str] = []
    total = 0
    for number, item in enumerate(reversed(items), start=1):  # newest first
        lines = [f"[{number}] title: {item.title}"]
        if item.origin:
            lines.append(f"    source: {item.origin}")
        if item.excerpt:
            lines.append(f"    excerpt: {item.excerpt}")
        block = "\n".join(lines)
        if total + len(block) > MAX_PROMPT_CHARS:
            break
        blocks.append(block)
        total += len(block)
    return "\n".join(blocks)


def numbered_uids(items: list[Item]) -> dict[int, str]:
    """Map the item numbers in the prompt (newest first) back to source uids."""
    return {n: item.uid for n, item in enumerate(reversed(items), start=1)}


# ---------------------------------------------------------------- the model


@dataclass(frozen=True, slots=True)
class LlmReply:
    """What one model call gave back, and what it cost."""

    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float


class LlmClient(Protocol):
    """The one call this module makes to a model."""

    async def complete(self, system: str, user: str) -> LlmReply:
        """Answer the prompt; raise on any failure."""
        ...


def estimate_cost_usd(system: str, user: str) -> float:
    """Upper bound of one call's cost, from the prompt size and the cheap-tier price."""
    prompt_tokens = (len(system) + len(user)) / _CHARS_PER_TOKEN
    return (
        prompt_tokens * CHEAP_IN_PER_MTOK + MAX_OUTPUT_TOKENS * CHEAP_OUT_PER_MTOK
    ) / 1_000_000


def _list_prices() -> dict[str, tuple[float, float]]:
    data = yaml.safe_load(_PRICES_FILE.read_text(encoding="utf-8")) or {}
    return {
        name: (float(v.get("input") or 0), float(v.get("output") or 0))
        for name, v in (data.get("models") or {}).items()
    }


def reply_cost_usd(meta: dict[str, Any], model: str) -> float:
    """Take the provider's own cost in USD, else compute it from the list price."""
    raw = meta.get("raw_cost")
    if isinstance(raw, int | float) and raw >= 0:
        return float(raw)
    usage = meta.get("usage") if isinstance(meta.get("usage"), dict) else {}
    price_in, price_out = _list_prices().get(
        model, (CHEAP_IN_PER_MTOK, CHEAP_OUT_PER_MTOK)
    )
    return (
        int(usage.get("prompt_tokens") or 0) * price_in
        + int(usage.get("completion_tokens") or 0) * price_out
    ) / 1_000_000


class OpenRouterProfileLlm:
    """The platform's own model call, on the prompt's cheap model list."""

    async def complete(self, system: str, user: str) -> LlmReply:
        """Call the chain of ``library_profile.yaml`` and read its usage."""
        from apps.language.promptic.engine import PromptEngine
        from apps.language.promptic.services import call_openrouter
        from server.config import Settings
        from utils.integrations.openrouter import ModelChain, billed_model

        config = PromptEngine().load_model_config(_PROMPT_FILE)
        chain = ModelChain(
            tuple(config["models"]),
            name="library_profile",
            deadline_s=Settings.llm_chain_background_deadline_s,
        )
        text, meta = await call_openrouter(
            system,
            user,
            max_tokens=MAX_OUTPUT_TOKENS,
            temperature=float(config.get("temperature") or 0.2),
            fallback_models=chain,
            return_meta=True,
        )
        usage = meta.get("usage") if isinstance(meta.get("usage"), dict) else {}
        model = billed_model(meta, chain.current)
        return LlmReply(
            text=text,
            model=model,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            cost_usd=reply_cost_usd(meta, model),
        )


def system_prompt() -> str:
    """Read the instructions from the prompt file."""
    return str(yaml.safe_load(_PROMPT_FILE.read_text(encoding="utf-8"))["system"])


def parse_topics(text: str, numbers: dict[int, str]) -> list[ProfileTopic]:
    """Read the model's JSON into topics; ignore what is malformed."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}
    topics: list[ProfileTopic] = []
    for raw in (data.get("topics") if isinstance(data, dict) else None) or []:
        if not isinstance(raw, dict):
            continue
        label = str(raw.get("label") or "").strip()[:80]
        if not label:
            continue
        try:
            weight = min(1.0, max(0.0, float(raw.get("weight") or 0)))
        except (TypeError, ValueError):
            weight = 0.0
        evidence: list[str] = []
        for n in raw.get("items") or []:
            uid = numbers.get(n) if isinstance(n, int) else None
            if uid and uid not in evidence:
                evidence.append(uid)
        topics.append(
            ProfileTopic(label=label, weight=weight, evidence=evidence[:MAX_EVIDENCE])
        )
    topics.sort(key=lambda t: -t.weight)
    return topics[:MAX_TOPICS]


# ---------------------------------------------------------------- the run


@dataclass
class ProfileReport:
    """What a run did, or would do."""

    mode: str
    users_scanned: int = 0
    users_with_inputs: int = 0
    users_eligible: int = 0  # at least MIN_TOPIC_INPUTS content inputs
    users_to_build: int = 0
    users_built: int = 0
    users_skipped_unchanged: int = 0
    users_skipped_no_inputs: int = 0
    users_skipped_cap: int = 0
    llm_calls: int = 0
    llm_failed: int = 0
    cost_usd: float = 0.0
    stopped_by_cap: bool = False
    prompt_chars: list[int] = field(default_factory=list)
    profiles: list[dict[str, Any]] = field(default_factory=list)


async def _users(user_id: str | None) -> list[tuple[str, str, datetime]]:
    """List (tenant, user, newest change) of every user that has sources."""
    match: dict[str, Any] = {}
    if user_id:
        match["user_id"] = user_id
    pipeline = [
        {"$match": match},
        {
            "$group": {
                "_id": {"t": "$tenant_id", "u": "$user_id"},
                "changed": {"$max": {"$ifNull": ["$updated_at", "$created_at"]}},
            }
        },
        {"$sort": {"_id.u": 1}},
    ]
    cursor = Source.get_pymongo_collection().aggregate(pipeline)
    if inspect.isawaitable(cursor):  # PyMongo's async driver; fakes return the cursor
        cursor = await cursor
    rows = await cursor.to_list(None)
    return [(r["_id"]["t"], r["_id"]["u"], _utc(r["changed"])) for r in rows]


async def _sources_of(tenant_id: str, user_id: str) -> list[Source]:
    return await Source.find({"tenant_id": tenant_id, "user_id": user_id}).to_list()


def _profile_json(profile: LibraryProfile) -> dict[str, Any]:
    return json.loads(
        profile.model_dump_json(
            include={
                "tenant_id",
                "user_id",
                "content_inputs",
                "distinct_days",
                "last_input_at",
                "sources",
                "youtube_video_ids",
                "topics",
                "language",
                "built_at",
                "built_from_count",
                "version",
                "llm",
            }
        )
    )


async def _log_call(
    run_id: str,
    tenant_id: str,
    user_id: str,
    reply: LlmReply | None,
    error: str | None,
) -> None:
    await ProfileLlmCall(
        tenant_id=tenant_id,
        user_id=user_id,
        run_id=run_id,
        model=reply.model if reply else "",
        prompt_tokens=reply.prompt_tokens if reply else 0,
        completion_tokens=reply.completion_tokens if reply else 0,
        cost_usd=reply.cost_usd if reply else 0.0,
        ok=error is None,
        error=error,
    ).insert()


async def _save(profile: LibraryProfile) -> None:
    old = await LibraryProfile.find_one({
        "tenant_id": profile.tenant_id,
        "user_id": profile.user_id,
    })
    if old is None:
        await profile.insert()
        return
    profile.id = old.id
    profile.uid = old.uid
    profile.created_at = old.created_at
    await profile.save()


async def run(  # ruff: ignore[complex-structure]
    *,
    mode: str = "dry-run",
    user_id: str | None = None,
    limit: int | None = None,
    max_cost_usd: float = DEFAULT_RUN_CAP_USD,
    user_cap_usd: float = DEFAULT_USER_CAP_USD,
    llm: LlmClient | None = None,
) -> ProfileReport:
    """
    Build or refresh profiles.

    Modes: ``dry-run`` (no model, no write),
    ``print`` (model, no write; the profiles are in ``report.profiles``) and
    ``run`` (model and write).
    """
    report = ProfileReport(mode=mode)
    use_llm = mode in {"run", "print"}
    if use_llm and llm is None:
        llm = OpenRouterProfileLlm()
    run_id = uuid.uuid4().hex[:12]
    system = system_prompt()
    built = 0
    for tenant_id, uid, changed in await _users(user_id):
        report.users_scanned += 1
        if limit is not None and built >= limit:
            break
        old = await LibraryProfile.find_one({"tenant_id": tenant_id, "user_id": uid})
        if old is not None and mode != "print" and _utc(old.built_at) >= changed:
            report.users_skipped_unchanged += 1
            continue
        facts = collect_facts(await _sources_of(tenant_id, uid))
        if not facts.inputs:
            report.users_skipped_no_inputs += 1
            continue
        report.users_with_inputs += 1
        wants_topics = len(facts.inputs) >= MIN_TOPIC_INPUTS
        report.users_eligible += wants_topics
        report.users_to_build += 1
        items = await load_items(facts) if wants_topics else []
        user_prompt = build_prompt(items) if wants_topics else ""
        if wants_topics:
            report.prompt_chars.append(len(user_prompt))
        if not use_llm:
            continue
        topics: list[ProfileTopic] = []
        llm_info: ProfileLlm | None = None
        if wants_topics:
            assert llm is not None  # ruff: ignore[assert]
            estimate = estimate_cost_usd(system, user_prompt)
            if estimate > user_cap_usd:
                report.users_skipped_cap += 1
                continue
            if report.cost_usd + estimate > max_cost_usd:
                report.stopped_by_cap = True
                report.users_skipped_cap += 1
                break
            report.llm_calls += 1
            try:
                reply = await llm.complete(system, user_prompt)
            except Exception as exc:  # the old profile stays as it was
                logger.warning("library_profile.llm_failed user=%s", uid)
                report.llm_failed += 1
                if mode == "run":
                    await _log_call(run_id, tenant_id, uid, None, type(exc).__name__)
                continue
            report.cost_usd += reply.cost_usd
            if mode == "run":
                await _log_call(run_id, tenant_id, uid, reply, None)
            topics = parse_topics(reply.text, numbered_uids(items))
            llm_info = ProfileLlm(
                model=reply.model,
                prompt_tokens=reply.prompt_tokens,
                completion_tokens=reply.completion_tokens,
                cost_usd=reply.cost_usd,
            )
            samples = [i.title + " " + i.excerpt for i in items]
            facts.language = _language(facts.inputs, samples)
        profile = LibraryProfile(
            tenant_id=tenant_id,
            user_id=uid,
            content_inputs=len(facts.inputs),
            distinct_days=facts.distinct_days,
            last_input_at=facts.last_input_at,
            sources=facts.sources,
            youtube_video_ids=facts.youtube_video_ids,
            topics=topics,
            language=facts.language,
            built_at=datetime.now(UTC),
            built_from_count=len(facts.inputs),
            version=VERSION,
            llm=llm_info,
        )
        if mode == "print":
            report.profiles.append(_profile_json(profile))
        else:
            await _save(profile)
            report.users_built += 1
        built += 1
    return report


def render(report: ProfileReport) -> str:
    """Plain-text report."""
    sizes = sorted(report.prompt_chars)
    mid = sizes[len(sizes) // 2] if sizes else 0
    return "\n".join([
        f"MODE {report.mode}"
        + (" (nothing written, no model call)" if report.mode == "dry-run" else ""),
        f"users scanned:             {report.users_scanned}",
        f"with content inputs:       {report.users_with_inputs}",
        f"eligible for topics (>={MIN_TOPIC_INPUTS}):  {report.users_eligible}",
        f"would build / to build:    {report.users_to_build}",
        f"built (written):           {report.users_built}",
        f"skipped unchanged:         {report.users_skipped_unchanged}",
        f"skipped no inputs:         {report.users_skipped_no_inputs}",
        f"skipped by cost cap:       {report.users_skipped_cap}"
        + (" (run cap reached)" if report.stopped_by_cap else ""),
        f"LLM calls / failed:        {report.llm_calls} / {report.llm_failed}",
        f"cost usd:                  {report.cost_usd:.5f}",
        f"prompt chars (n/median/max): {len(sizes)} / {mid} / {max(sizes, default=0)}",
    ])


async def _cli(args: argparse.Namespace) -> None:
    from fastapi_mongo_base.db.mongo import init_mongo_db

    from apps.ocr.models import OcrTask
    from apps.transcribe.models import TranscribeTask
    from apps.webpage.models import WebpageTask
    from apps.youtube.models import YoutubeTranscriptTask
    from server.config import Settings

    from .models import Library, SourceEvent

    await init_mongo_db(
        Settings(),  # ty: ignore[invalid-argument-type]
        document_models=[
            TranscribeTask,
            OcrTask,
            YoutubeTranscriptTask,
            WebpageTask,
            Library,
            Source,
            SourceEvent,
            LibraryProfile,
            ProfileLlmCall,
        ],
    )
    mode = "run" if args.run else "print" if args.print else "dry-run"
    report = await run(
        mode=mode,
        user_id=args.user,
        limit=args.limit,
        max_cost_usd=args.max_cost_usd,
    )
    print(render(report))  # ruff: ignore[print] - the report is this tool's output
    for profile in report.profiles:
        print(json.dumps(profile, ensure_ascii=False, indent=2))  # ruff: ignore[print]


def main(argv: list[str] | None = None) -> None:
    """Command line entry; dry run unless ``--run`` or ``--print`` is given."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="report only (default)")
    mode.add_argument("--run", action="store_true", help="call the model and save")
    mode.add_argument(
        "--print", action="store_true", help="call the model, print, save nothing"
    )
    parser.add_argument("--user", help="only this user id")
    parser.add_argument("--limit", type=int, help="build at most this many profiles")
    parser.add_argument(
        "--max-cost-usd",
        type=float,
        default=DEFAULT_RUN_CAP_USD,
        help="stop the run when the model cost would pass this",
    )
    args = parser.parse_args(argv)
    if args.print and not args.user:
        parser.error("--print needs --user")
    asyncio.run(_cli(args))


if __name__ == "__main__":  # pragma: no cover
    main()
