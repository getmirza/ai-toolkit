> 2026-11-29: DeepSeek routes (opencode-go, cinf, orcarouter, routeway) and opencode-go/grok-4.7 were removed from every chain and default; the rows below that mention them are historical. Where removal put two same-route entries side by side, the second moved one place down.

# Per-prompt model chains

Each prompt YAML in `app/apps/language/promptic/prompts/` lists its own
models in order, primary first. That list is the single source of truth:
only these models are tried, in this order, and the platform chain
(`DEFAULT_MODEL` → `FREE_CHAT_MODEL` → `PLATFORM_CREDITS_FALLBACK_MODELS`)
is never added to it.

```yaml
cost_tier: cheap        # cheap | quality
models:
  - codex/gpt-6-luna    # primary
  - opencode-go/deepseek-v4.1-flash
  - codex/gpt-5.6-luna
  - agy/gemini-3.8-flash-tiered
  - cinf/deepseek-v4.1-flash
```

The prompt files are mounted read-only into the container, so a change to
a list takes effect on the next call. No rebuild is needed.

## Rules

- **When the next model is tried.** The same failover reasons as the
  platform chain (`classify_upstream_failure`): 402 credits, 408, 429, any
  5xx, a connection error, and a provider account error (401, or 400/403
  that names one). A per-prompt chain also moves on when the router does
  not know the model: a 404, or a 400/422 whose error names an unknown or
  unavailable model (`model_not_found`, "unknown model", "no such model",
  "unsupported model", Omniroute's "is not available in the active live
  catalog", or "model ... not found / does not exist / is not available").
  The generic phrases count only after the word "model", so other bad
  requests (context length, unsupported parameters) never fail over.
- **When it is not.** Any other error on the first model tried (our own
  bad request, such as an oversized context) is raised at once. A later
  model moves on for any request error. When every model fails, the first
  model's error is raised.
- **Streams.** Only a failure before the first reply chunk moves on.
  Router keepalives do not count as reply chunks. A reply that has started
  is never restarted on another model.
- **Stickiness.** One chain object is shared by all calls of one job. Once
  model N serves a call, later calls of that job start at N. A chunked job
  (`translate`, `structure`, `format_notes`; OCR refine) runs its first
  call alone: the glossary pass, or else the first part. The other parts
  then run in parallel from the model that served it, so one document is
  not written by a mix of models. A later part can still move further down
  the list if that model fails too.
- **Combos.** Concrete models are listed, not Omniroute combos, so the file
  shows the real order. If a combo is listed and its first step
  (`LLM_COMBO_FIRST_STEPS`) is the model that just failed, the combo is
  skipped.
- **Kill switches.** A caller-supplied API key, or
  `PLATFORM_CREDITS_FALLBACK_ENABLED=false`, keeps the call on the first
  model, as with the platform chain.
- **`model:` only.** A file that still has only `model: X` keeps the old
  behaviour: X, then the platform chain. All shipped prompts use `models:`,
  and a test enforces this. If both keys are present, `model` must equal
  the first entry of `models`.
- **Who still uses the platform chain.** Callers with no list: chat
  threads, the raw OpenAI-compatible proxy (`/openai/v1`), and the OCR VLM.

## Cost guard

`app/apps/language/promptic/model_prices.yaml` holds the list price (USD
per 1M input/output tokens) of every model a prompt may list. The source
is Omniroute `/v1/models` `pricing`, or OpenRouter's public price for the
same model when the Omniroute route is a subscription with no price.
`tests/unit/test_prompt_model_chains.py` fails when:

- a prompt lists a model that has no price entry;
- a `cost_tier: cheap` prompt lists any model, primary or fallback, whose
  list price is above the cheap-tier cap: **$1.00 input or $4.00 output per
  1M tokens** (`CHEAP_TIER_MAX_INPUT_USD` / `CHEAP_TIER_MAX_OUTPUT_USD` in
  the test; owner decision, 2026-10-24). The cap is fixed rather than tied
  to the primary, so a cheap primary does not forbid every fallback, while
  premium models are still kept out. The quality tier has no cap;
- a list is empty or has a duplicate, or a file still uses a bare `model:`;
- a listed id is in neither `app/tests/fixtures/omniroute_model_ids.txt`
  (a snapshot of Omniroute `/v1/models`, refresh it when you add a model)
  nor `model_prices.yaml` (for ids routed straight to OpenRouter, such as
  `openrouter/free`).

Chain shape checks, enforced for the cost tiers in
`CHAIN_SHAPE_ENFORCED_TIERS` (both `quality` and `cheap`; a tier left out
reports as xfail):

- at least 5 models from at least 4 distinct routes. A route is the
  Omniroute connection, so the aliases `agy`/`antigravity`, `cc`/`claude`,
  `cinf`/`cheaperinference`, `cu`/`cursor`, `cx`/`codex` and `kr`/`kiro`
  count as one route each. The same model through two routes counts as two;
- no two adjacent entries on the same route, so that one provider outage
  costs only one failed attempt.

## Why this order

The source is a blind Persian quality test of 2026-10-24
(`lab/model-choice-2026-10/results.md`: 12 summaries, 8 translations, two
judges), plus 14 days of Omniroute reliability data.

**Quality class** (summarize, minutes, structure, format_notes,
blog_article, chat_with_context):
`codex/gpt-6.1-sol` → `cc/claude-opus-5-5` → `opencode-go/grok-4.7` →
`cc/claude-sonnet-5-5` → `opencode-go/deepseek-v4.1-flash` →
`agy/gemini-3.8-flash-tiered`, then the free tail
`orcarouter/deepseek/deepseek-v4-flash-free` → `auto/best-free` →
`routeway/deepseek-v4-flash:free` (see "Free tail" below).

- `gpt-6.1-sol` won clearly, both overall and on the Persian texts alone
  (mean rank 2.00, 14 of 24 wins, faithfulness 10/10).
- Opus 5.5 came second. Codex quota runs out about 23 % of the time, so
  Opus through `cc` is in practice a co-primary.
- Grok and Sonnet were close behind.
- DeepSeek Flash is the fast, cheap fallback.
- Gemini Flash is the last resort because it adds claims (faithfulness
  6.8 from one judge).
- No two adjacent entries share a route.
- Minutes uses the same order: sol had the best faithfulness and has an
  872k context, and there is no evidence specific to minutes that would
  put Opus first.

**Cheap class** (translate, cleanup, cleanup_accuracy, transcribe_cleanup,
ocr_cleanup, ocr_refine, quiz, chat_session_title, quick_answer):

| # | Model | List price (in/out) | Why here |
|---|---|---|---|
| 1 | `codex/gpt-6-luna` | $0.10/$0.50 | Won translate (mean rank 2.25, 6 of 16 wins) |
| 2 | `opencode-go/deepseek-v4.1-flash` | $0.30/$1.20 | Accurate and keeps Markdown, but its Persian is stiffer; another route after codex |
| 3 | `codex/gpt-5.6-luna` | $0.20/$1.20 | Second in translate |
| 4 | `agy/gemini-3.8-flash-tiered` | $0.75/$3.75 | Adds glosses in parentheses, so it comes late |
| 5 | `cinf/deepseek-v4.1-flash` | $0.30/$1.20 | A 4th route, on paid credits |
| 6–8 | `auto/best-free` → `orcarouter/deepseek/deepseek-v4-flash-free` → `routeway/deepseek-v4-flash:free` | $0 | The free tail; `auto/best-free` first because it is the fastest (2 s) |

- Every entry is under the cheap-tier cap. The highest is Gemini at
  $0.75/$3.75.
- `chat_session_title` needs JSON. Every model's underlying model lists
  structured outputs on OpenRouter, but this is not verified through
  Omniroute. If a model answers anything other than a JSON object, the
  next model in the chain is asked (`evaluate_session_title`, via
  `ModelChain.advance`). After the last model, the title is simply not set
  this time; it is retried on the next message. A call whose reply could
  not be parsed is not metered.

## Free tail

Every chain ends with free models, so a prompt does not fail because
subscription quota or paid credits ran out. The source is the free-model
probe of 2026-10-24 (appendix of `lab/model-choice-2026-10/results.md`).

| Free model | Route | Probe result |
|---|---|---|
| `orcarouter/deepseek/deepseek-v4-flash-free` | orcarouter | Best free scores (summary 8.75, translation 9.5); about 10 s |
| `auto/best-free` | auto | Fastest (2 s; it answered as gpt-oss-120b); translation 9.5 |
| `routeway/deepseek-v4-flash:free` | routeway | Works, but allows only 5 requests per minute, so it is always last |

All three returned valid JSON in a `json_object` test.

- **Order.** Quality chains try orcarouter first (best quality). Cheap
  chains try `auto/best-free` first (fastest).
- **Billing.** These ids have price 0 in `model_prices.yaml`, so
  `estimate_text_cost` bills them 0 (`utils/billing/free_models.py`). This
  is driven by the table, not by id spelling; the legacy `:free` suffix and
  `openrouter/free` stay free. A chain call bills by the chain id that
  served it (`chain_model` in provider_meta), because the router may name
  the upstream model instead: `auto/best-free` answers as
  `openai/gpt-oss-120b`.
- **Deadline.** A non-streamed attempt at a free model, retries included,
  is cut at a deadline that scales with the request. When it runs out, the
  attempt counts as a 408 timeout and the next model is tried. Paid and
  subscription models are not affected. The deadline is
  `clamp(30 s + 20 s × (input tokens + max_tokens) / 1000, 60 s, 600 s)`.
  The constants live in `utils/integrations/openrouter.py`:

  | Constant | Value | Meaning |
  |---|---|---|
  | `FREE_TAIL_BASE_S` | 30 s | Base time |
  | `FREE_TAIL_S_PER_1K_TOKENS` | 20 s | Time per 1,000 tokens |
  | `FREE_TAIL_TIMEOUT_S` | 60 s | Floor |
  | `FREE_TAIL_MAX_TIMEOUT_S` | 600 s | Ceiling |
  | `FREE_TAIL_DEFAULT_MAX_TOKENS` | 4000 | Used when a request has no `max_tokens` |

  - Input tokens are estimated as message characters / 4.
  - 20 s per 1,000 tokens allows about 50 output tokens per second, which
    covers the slowest free route measured.
  - Examples: a chat title gets 60 s; a 12,000-character translation part
    with `max_tokens: 8000` gets 250 s.
  - This deadline replaces the caller's `http_timeout` (120 s) for a free
    attempt, so the 250 s above is real. Only the chain's overall budget
    can cut it shorter (see "Chain deadline").
  - For streams the deadline is only the per-read timeout. A silent free
    stream fails, but one that keeps sending is not cut.
- **Tests** check that:
  - every chain ends with at least 2 free models from at least 2 routes;
  - free models appear only at the end, after every paid or subscription
    model;
  - routeway, if listed, is the last entry;
  - `auto` counts as its own route.
- **Caveats.**
  - `auto/best-free` is an Omniroute combo, so the model behind it can
    change and may share a provider with other entries.
  - The probe was a single snapshot with one judge; re-run it before
    relying on a specific free route.

## Chain deadline and router down

Without a cap, a router that accepts connections but never answers would
make every entry wait its full timeout. Summarize would then take 9 × 120 s,
about 18 minutes, before the user saw an error. A merely slow long answer
would also time out on every paid model in turn and burn their quota. Two
rules bound this.

- **One budget per chain call.** All attempts of one call share a budget,
  `ModelChain.budget_s`:
  - The first attempt always runs.
  - After that, no attempt starts once the budget is spent; the log line
    then ends with `stopped=chain_deadline` and the first model's error is
    raised.
  - Each attempt's deadline is its own timeout capped by what is left of
    the budget: `http_timeout` for paid models, the free-tail deadline for
    free ones. For non-streamed calls `asyncio.wait_for` enforces it; for
    streams it caps the per-read timeout, and a reply that has started is
    not cut.
  - An attempt cut by our own deadline fails as `408/deadline`.

  | Path | Budget | Why |
  |---|---|---|
  | Dictation (sync `process_promptic`), promptic streams, chat titles, other single promptic runs | `LLM_CHAIN_DEADLINE_S`, default 240 s | A user is waiting. 240 s covers a slow first model (grok p90 42 s) plus a few fallbacks, and is far below the old 18 minutes. |
  | Parts of chunked jobs (translate / structure / format_notes long inputs, the glossary pass), translate tasks, OCR refine | `LLM_CHAIN_BACKGROUND_DEADLINE_S`, default 600 s per call | Background tasks with long outputs (up to 8,000 tokens per part). They need room for one slow paid answer plus a free-tail answer (up to 250 s). |

- **Router down: fail fast.** "Silent" means no HTTP answer at all: a
  connection or read timeout from httpx, or our own deadline. Omniroute
  normally answers an upstream failure with its own 4xx/5xx/429, so
  silence means Omniroute itself is unreachable or hung.
  - After `ROUTER_DOWN_AFTER = 2` silent attempts in a row through the
    gateway, the walk stops with `RouterUnavailableError`, a subclass of
    `OpenRouterRetryableError`. The log line ends with
    `stopped=router_unreachable`.
  - Any HTTP answer resets the count.
  - Ids sent straight to OpenRouter do not count.
  - This is where a later direct-provider bypass will hook in.

## Direct providers (Omniroute down)

A chain entry `direct:<provider>/<model>` skips Omniroute: it calls that
provider's OpenAI-compatible endpoint with the provider's own key. The
registry is in `utils/integrations/direct_providers.py`:

| Provider | Endpoint | Key env var | Key on uln (2026-10-24) |
|---|---|---|---|
| `openrouter` | `OPENROUTER_BASE_URL` (default `https://openrouter.ai/api/v1`) | `OPENROUTER_API_KEY` | set; paid credits ($48 of $50 left) and `:free` models |
| `openai` | `https://api.openai.com/v1` | `OPENAI_DIRECT_API_KEY` | set |
| `gemini` | `https://generativelanguage.googleapis.com/v1beta/openai` | `GEMINI_API_KEY` | set |
| `groq` | `https://api.groq.com/openai/v1` | `GROQ_API_KEY` | set |
| `cerebras` | `https://api.cerebras.ai/v1` | `CEREBRAS_API_KEY` | not set (Omniroute has one) |
| `mistral` | `https://api.mistral.ai/v1` | `MISTRAL_API_KEY` | not set (Omniroute has one) |
| `deepseek` | `https://api.deepseek.com/v1` | `DEEPSEEK_API_KEY` | not set (none anywhere) |

- **Keys.** The four set keys answered a read-only `GET /models`. `XAI_API_KEY` returned 403 and is not used.
- **Endpoint override.** `DIRECT_<PROVIDER>_BASE_URL` replaces an endpoint.
- **Missing key.** An entry whose provider has no key is skipped, with `<entry>:no_key` in the `llm.chain` line. One `llm.direct.no_key` warning is logged per provider per process.

**When direct entries run:**

- **In list order, as normal fallbacks.** This happens when Omniroute is up but the entries before them failed.
- **Omniroute unreachable.** After 2 attempts in a row with no HTTP answer (see "Chain deadline and router down"), the chain skips every remaining Omniroute entry (`<entry>:router_down`) and goes straight to the direct entries, logging `bypass=router_unreachable`. With no usable direct entry left, it raises `RouterUnavailableError` as before. Direct entries never count as router silence.
- **Breaker.**
  - Opening the bypass also opens a process-wide breaker for `ROUTER_BREAKER_COOLDOWN_S` (default 60 s).
  - While it is open, new chains with usable direct entries start there directly (`bypass=breaker_open`), so they don't wait for Omniroute again.
  - After the cooldown the next chain probes Omniroute. Any HTTP answer from Omniroute closes the breaker.
  - Chains without usable direct entries keep trying Omniroute.
- **Streams.** The same rules apply; a stream's usage names the direct chain entry for billing.

**Hang, connect timeout, reserve.**

- **Connect timeout.** Every LLM request now has a 5 s connect timeout (`CONNECT_TIMEOUT_S`); the read timeout stays as before. An Omniroute that is down is known in seconds.
- **Hung Omniroute.** If Omniroute accepts connections but never answers, two attempts can use up a 240 s interactive budget (2 × 120 s). Once the walk switches to the direct entries, they still get at least `LLM_CHAIN_DIRECT_RESERVE_S` (default 90 s) from that moment, so a hang still reaches them.
- **Breaker opens on connect failures only.** It opens only when the silent streak included a connect failure (connect refused or connect timeout). Read timeouts and our own deadline (a slow or hung answer) switch only the current chain to its direct entries, so two slow models never send the whole process to paid OpenAI for 60 s.
- **Single probe.** After the cooldown, one chain at a time probes Omniroute (a lease of the same length). The other chains keep bypassing until Omniroute answers.

**Request adapter** (`direct_providers.adapt_request`, checked live against OpenAI on 2026-10-24 by the review):

- **OpenAI reasoning models** (`gpt-5*`, `gpt-6*`, `o*`) reject `max_tokens` and any temperature but 1. So `max_tokens` becomes `max_completion_tokens`, a non-default `temperature` is dropped, and the budget is raised to at least 2048 (`MIN_REASONING_COMPLETION_TOKENS`). Otherwise thinking would leave a title's 80 tokens empty.
- **Other OpenAI models** only get `max_completion_tokens`.
- **Streams** to `openai` and `openrouter` send `stream_options.include_usage`.
- **Gemini, Groq, OpenRouter, Cerebras, Mistral and DeepSeek** get the request as sent: OpenAI-compatible `max_tokens`, `temperature` and `response_format`.
- **Failover on direct errors.** A 400, 403 or 422 from a direct provider moves on to the next entry (`direct_rejected`; a 401 already does, as `account`); from Omniroute, a bad request still stops the chain.
- **Empty replies.** A reply with no content (non-streamed, or a stream with no text) counts as a failure (`empty_reply`), and the next entry is tried.

**Where the direct entries sit.** Paid direct entries come right after the Omniroute paid entries and **before** the free Omniroute tail; one free direct entry ends every chain.

- When Omniroute is down, position does not matter: the chain jumps to the direct entries anyway.
- When Omniroute is up, a strong or cheap paid direct model is better than free models, so it comes before the free tail.
- This keeps "free models only at the end", and the cheap-tier price cap still holds.

| Class | Direct entries | Why |
|---|---|---|
| quality | `direct:openai/gpt-6.1-sol` ($2/$10) → `direct:groq/openai/gpt-oss-120b` ($0.15/$0.60) → … free tail … → `direct:openrouter/openrouter/free` ($0) | The blind-test winner on its own API; Groq gpt-oss (0.5 s live) as a second working provider when Omniroute and OpenAI are both down; then OpenRouter's free router. |
| cheap | `direct:openai/gpt-6-luna` ($0.10/$0.50) → `direct:groq/openai/gpt-oss-120b` ($0.15/$0.60) → … free tail … → `direct:openrouter/openrouter/free` ($0) | gpt-6-luna won the translate test; OpenAI and Groq direct both answered in the live check on 0.1.90 (OpenRouter's balance is negative, so it answers 402 even for free models). All entries are under the cheap cap and return JSON for `chat_session_title`. |

**No Gemini entries (owner decision, 2026-10-24).** The Gemini key is on the free tier: it hits 429 quickly, and the free-tier terms let Google use the prompts. In the live check, `gemini-3.8-flash` also spent 105 s thinking and returned a truncated reply. Provider support stays in the code, and a test keeps `direct:gemini/*` out of the shipped chains.

**Billing.**

- `direct:openrouter/openrouter/free` is priced $0 and billed 0.
- The other direct entries carry list prices in `model_prices.yaml`.
- The Gemini key may be on Google's free tier, but that is not certain, so it is billed at list price.

**Tests check that:**

- every chain has direct entries on at least 2 providers, all known to the registry;
- every chain ends with a free direct entry;
- quality chains include `direct:openai/gpt-6.1-sol`;
- routeway is the last Omniroute entry, and only direct entries may follow it.

## Logging

Each call logs one line, with no prompt text and no secrets:

```
llm.chain trace_id=… prompt=translate chain=codex/gpt-6-luna>opencode-go/deepseek-v4.1-flash>codex/gpt-5.6-luna>agy/gemini-3.8-flash-tiered>cinf/deepseek-v4.1-flash served_by=opencode-go/deepseek-v4.1-flash skipped=codex/gpt-6-luna:429/rate_limited
```

The level is INFO when a model served and nothing was skipped, or only
sticky entries were skipped (an earlier part of the same job had moved
past them). It is WARNING otherwise. The reasons are `<status>/<reason>` (`rate_limited`,
`server_error`, `timeout`, `connection`, `account`, `credits`,
`model_unavailable`, `request_error`), `sticky` (an earlier call of the
same job had moved past the model), or `combo_first_step_failed`.
`served_by=-` means every model failed. The per-attempt `llm.call` lines
are unchanged.

## Code map

| Concern | File |
|---|---|
| `models:` parsing and validation | `promptic/engine/engine.py` (`extract_model_config`, `parse_model_list`) |
| Chain, failover, stickiness, logging | `utils/integrations/openrouter.py` (`ModelChain`, `_complete_with_chain`, `_stream_with_model_chain`) |
| Promptic, chunked jobs, streams | `promptic/services.py` (`prompt_model_chain`, `_process_chunked`) |
| Translate, chat titles | `translate/services.py`, `chat/services.py` |
| OCR refine | `apps/ocr/refine.py` reads `ocr_refine.yaml`; `OCR_REFINE_MODEL` is no longer read |
