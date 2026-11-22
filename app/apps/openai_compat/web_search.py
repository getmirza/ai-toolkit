"""
Today's date and a web search tool for chat completions.

How it works, step by step:

1. ``with_search`` adds a note with today's date (Tehran) and the
   ``web_search`` tool to the request.
2. The model answers, or asks for one or more searches.
3. ``answer_search_calls`` runs each search (``run_search``) and adds the
   results to the conversation as tool messages; the model is called again.
4. After ``MAX_SEARCHES`` searches the model gets no tool any more:
   ``final_body`` hands it the results as plain text and asks for the answer.
   (Some models keep calling tools even with ``tool_choice: none``.)

Searches use the model router's search API: Brave first ($0.005, prices in
the snippets), Exa once if Brave fails ($0.007). Each try has a time limit;
when both fail the model is told search is unavailable and answers without it.

Search is free for users for now (owner, 2026-11-01). Its cost goes into a
shared daily total with a hard cap (``search_budget``, owner 2026-11-22); at
the cap the model gets no search tool and says it could not check live data.

Every search is one log line ``web_search outcome=...`` with numbers only
(provider, cost, result count, query length, user and trace id): never the
query or the results, which are the user's text.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx

from apps.openai_compat import search_budget
from server.config import Settings
from utils.integrations.openrouter import build_headers
from utils.prom import REGISTRY, Counter
from utils.tracing import get_trace_id

logger = logging.getLogger(__name__)

# First try, then the one retry on the other provider.
SEARCH_PROVIDERS = ("brave-search", "exa-search")
MAX_SEARCHES = 3  # per user message
RESULTS_PER_SEARCH = 5
SNIPPET_CHARS = 700
SEARCH_TIMEOUT_S = 8.0  # per try; two tries stay under 20 s

SEARCHES = REGISTRY.register(
    Counter(
        "mirza_toolkit_web_searches_total",
        "Chat web searches by provider and outcome.",
        {
            "provider": (*SEARCH_PROVIDERS, "none"),
            "outcome": ("ok", "failed", "capped", "budget_error"),
        },
    )
)

TOOL_NAME = "web_search"
WEB_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Search the web. Use it for anything that may have changed or that "
            "you are not sure about: news, prices, rates, dates, people, recent "
            "releases, opening hours. Do not use it for writing, translation or "
            "general knowledge that does not change."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to search for."}
            },
            "required": ["query"],
        },
    },
}

TEHRAN = ZoneInfo("Asia/Tehran")
_FA_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
_FA_MONTHS = (
    "فروردین", "اردیبهشت", "خرداد", "تیر", "مرداد", "شهریور",
    "مهر", "آبان", "آذر", "دی", "بهمن", "اسفند",
)  # fmt: skip
_FA_WEEKDAYS = ("دوشنبه", "سه‌شنبه", "چهارشنبه", "پنجشنبه", "جمعه", "شنبه", "یکشنبه")


# --- today's date ---------------------------------------------------------------


def tehran_now() -> datetime:
    """Return the current time in Tehran."""
    return datetime.now(TEHRAN)


def to_jalali(year: int, month: int, day: int) -> tuple[int, int, int]:
    """Convert a Gregorian date to the Persian (Jalali) calendar."""
    days_before_month = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334)
    y = year + 1 if month > 2 else year
    days = (
        355666
        + 365 * year
        + (y + 3) // 4
        - (y + 99) // 100
        + (y + 399) // 400
        + day
        + days_before_month[month - 1]
    )
    jy = -1595 + 33 * (days // 12053)
    days %= 12053
    jy += 4 * (days // 1461)
    days %= 1461
    if days > 365:
        jy += (days - 1) // 365
        days = (days - 1) % 365
    if days < 186:
        return jy, 1 + days // 31, 1 + days % 31
    return jy, 7 + (days - 186) // 30, 1 + (days - 186) % 30


NO_SEARCH_NOTE = (
    "Live web search is not available right now. If the question needs fresh "
    "facts (prices, rates, news), say you could not check live data and that "
    "what you know may be out of date. Never claim you searched."
)


def date_note(now: datetime, *, search: bool = True) -> str:
    """Instructions that tell the model today's date and how to use search."""
    jy, jm, jd = to_jalali(now.year, now.month, now.day)
    persian = f"{_FA_WEEKDAYS[now.weekday()]} {jd} {_FA_MONTHS[jm - 1]} {jy}"
    today = (
        f"Today is {now:%A} {now.day} {now:%B %Y} "
        f"({persian.translate(_FA_DIGITS)}), {now:%H:%M} Tehran time. "
        "Use this date; never guess another one.\n"
    )
    if not search:
        return today + NO_SEARCH_NOTE
    return today + (
        f"You can call {TOOL_NAME} to look things up on the internet. "
        "When your answer uses search results, end it with a short list of "
        "the source links you used, in the user's language. If a search was "
        "unavailable, say you could not check it online. Never claim you "
        "searched when you did not."
    )


def with_date_note(
    messages: list[dict], now: datetime, *, search: bool = True
) -> list[dict]:
    """Return a copy of ``messages`` with the date note in the system message."""
    note = date_note(now, search=search)
    first = messages[0] if messages else None
    if (
        first
        and first.get("role") == "system"
        and isinstance(first.get("content"), str)
    ):
        joined = {**first, "content": f"{first['content']}\n\n{note}"}
        return [joined, *messages[1:]]
    return [{"role": "system", "content": note}, *messages]


def with_search(body: dict, *, available: bool = True) -> dict:
    """
    Add the date note and the search tool to a chat request.

    With ``available=False`` (daily cap reached) the request gets the date and
    a note to say live data could not be checked, but no tool.
    """
    messages = with_date_note(
        list(body.get("messages") or []), tehran_now(), search=available
    )
    if not available:
        return {**body, "messages": messages}
    return {**body, "messages": messages, "tools": [WEB_SEARCH_TOOL]}


# --- running a search -------------------------------------------------------------


@dataclass
class SearchRecord:
    """One search: what was asked, where it ran and what came back."""

    query: str
    provider: str | None = None
    results: list[dict] = field(default_factory=list)
    cost_usd: float = 0.0
    error: str | None = None

    def summary(self) -> dict:
        """Short form returned to the caller (no result text)."""
        return {
            "query": self.query,
            "provider": self.provider,
            "results": len(self.results),
        }

    def tool_text(self) -> str:
        """Return the text the model reads as the tool result."""
        if self.error:
            return json.dumps(
                {
                    "status": "unavailable",
                    "note": "Web search is unavailable right now. Tell the user you "
                    "could not check this online.",
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {"query": self.query, "results": self.results}, ensure_ascii=False
        )


def _clean_results(raw: object) -> list[dict]:
    items = raw if isinstance(raw, list) else []
    return [
        {
            "title": str(item.get("title") or ""),
            "url": str(item.get("url") or ""),
            "published": item.get("published_at"),
            "snippet": str(item.get("snippet") or "")[:SNIPPET_CHARS],
        }
        for item in items[:RESULTS_PER_SEARCH]
        if isinstance(item, dict) and item.get("url")
    ]


def _log(
    outcome: str,
    record: SearchRecord,
    *,
    user_id: str | None,
    started: float,
    attempts: int,
) -> None:
    """Write the one ``web_search`` line of a search: numbers, no text."""
    provider = record.provider or "none"
    SEARCHES.inc(provider=provider, outcome=outcome)
    write = logger.info if outcome == "ok" else logger.warning
    write(
        "web_search outcome=%s provider=%s results=%d cost_usd=%.4f"
        " attempts=%d latency_ms=%d query_chars=%d user_id=%s trace_id=%s"
        " error=%s",
        outcome,
        provider,
        len(record.results),
        record.cost_usd,
        attempts,
        (time.monotonic() - started) * 1000,
        len(record.query),
        user_id or "-",
        get_trace_id() or "-",
        record.error or "-",
    )


async def _ask(client: httpx.AsyncClient, provider: str, query: str) -> SearchRecord:
    resp = await client.post(
        f"{Settings.openai_base_url}/search",
        headers=build_headers(),
        json={"query": query, "max_results": RESULTS_PER_SEARCH, "provider": provider},
    )
    resp.raise_for_status()
    data = resp.json()
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    return SearchRecord(
        query=query,
        provider=str(data.get("provider") or provider),
        results=_clean_results(data.get("results")),
        cost_usd=float(usage.get("search_cost_usd") or 0.0),
    )


async def run_search(query: str, *, user_id: str | None = None) -> SearchRecord:
    """
    Search via the router: hold the money, try Brave, retry once on Exa.

    Never raises: a reached cap, a broken counter or two failed tries all
    come back as a ``SearchRecord`` with ``error`` set.
    """
    started = time.monotonic()
    try:
        day = await search_budget.reserve()
    except Exception as exc:
        record = SearchRecord(query=query, error=f"budget: {type(exc).__name__}")
        _log("budget_error", record, user_id=user_id, started=started, attempts=0)
        return record
    if day is None:
        record = SearchRecord(query=query, error=search_budget.CAPPED)
        _log("capped", record, user_id=user_id, started=started, attempts=0)
        return record

    errors: list[str] = []
    record = None
    async with httpx.AsyncClient(timeout=SEARCH_TIMEOUT_S) as client:
        for provider in SEARCH_PROVIDERS:
            try:
                record = await _ask(client, provider, query)
                break
            except (httpx.HTTPError, ValueError) as exc:
                errors.append(f"{provider}:{type(exc).__name__}")
                logger.warning(
                    "web_search provider failed provider=%s error=%s",
                    provider,
                    type(exc).__name__,
                )
    attempts = len(errors) + (record is not None)
    if record is None:
        record = SearchRecord(query=query, error=",".join(errors))
    await search_budget.settle(day, record.cost_usd)
    outcome = "failed" if record.error else "ok"
    _log(outcome, record, user_id=user_id, started=started, attempts=attempts)
    return record


# --- the conversation loop ------------------------------------------------------------


def search_calls(data: dict) -> list[dict]:
    """Return the web_search tool calls in a model reply."""
    choices = data.get("choices") or [{}]
    calls = (choices[0].get("message") or {}).get("tool_calls") or []
    return [c for c in calls if (c.get("function") or {}).get("name") == TOOL_NAME]


def _query(call: dict) -> str:
    try:
        args = json.loads((call.get("function") or {}).get("arguments") or "{}")
    except ValueError:
        return ""
    return str(args.get("query") or "").strip() if isinstance(args, dict) else ""


async def answer_search_calls(
    body: dict,
    data: dict,
    records: list[SearchRecord],
    *,
    user_id: str | None = None,
) -> dict:
    """Run the searches the model asked for and add the results to ``body``."""
    message = (data.get("choices") or [{}])[0].get("message") or {}
    messages = [
        *body["messages"],
        {
            "role": "assistant",
            "content": message.get("content") or "",
            "tool_calls": message["tool_calls"],
        },
    ]
    for call in message["tool_calls"]:
        query = _query(call)
        if (call.get("function") or {}).get("name") != TOOL_NAME or not query:
            text = json.dumps({
                "status": "error",
                "note": "Unknown tool or empty query.",
            })
        elif len(records) >= MAX_SEARCHES:
            text = json.dumps({
                "status": "limit",
                "note": "Search limit reached. Answer now.",
            })
        else:
            record = await run_search(query, user_id=user_id)
            records.append(record)
            text = record.tool_text()
        messages.append({
            "role": "tool",
            "tool_call_id": call.get("id") or "",
            "content": text,
        })
    return {**body, "messages": messages}


def final_body(body: dict, records: list[SearchRecord]) -> dict:
    """Ask for the answer without tools, handing over the results as text."""
    plain = [
        m
        for m in body["messages"]
        if m.get("role") != "tool" and not m.get("tool_calls")
    ]
    found = [json.loads(r.tool_text()) for r in records]
    plain.append({
        "role": "user",
        "content": "Web search results so far:\n"
        + json.dumps(found, ensure_ascii=False)
        + "\n\nAnswer my question now from these results."
        " Do not ask for more searches.",
    })
    return {
        k: v
        for k, v in {**body, "messages": plain}.items()
        if k not in ("tools", "tool_choice")
    }
