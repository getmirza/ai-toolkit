# Free / grace tier fallback — architecture and implementation plan

Source: `docs/SPEC_FREE_FALLBACK.md` in the Mirza parent repo (RFC).
Status: Phase 1 architecture and adapters are merged behind
`FREE_FALLBACK_ENABLED=false`. Free engines for TTS and STT need their
sidecars (Phase 2) before those capabilities can be switched on.

## Decisions (and where they differ from the RFC)

| RFC says | Decision | Reason |
|---|---|---|
| Celery/Redis queue routing | Redis list + in-process asyncio worker pool | ai-toolkit has no Celery; all tasks already run in-process with Mongo as the source of truth. A Redis list and one `asyncio.Semaphore` give the bounded CPU concurrency with far fewer moving parts. |
| Queue `free_fallback_queue` / `queue:tasks:free_fallback` | `queue:tasks:free_fallback` + `…:inflight` | `LMOVE` into an in-flight list makes a crash between dequeue and finish recoverable (`recover_inflight` at startup). |
| Chat enters the queue | Chat is **not** queued | Chat is request/response, and the free model is remote (no local CPU). It calls OpenRouter directly with backoff on 429 (Retry-After, capped 10 s). |
| Piper / Nemotron integrated in `apps/*` | HTTP adapters in `apps/*/free_engine.py`; engines run as sidecars | Nemotron needs torch + transformers. The ai-toolkit image already carries Paddle, so a second ML stack stays out of it. Sidecars expose **OpenAI-compatible** `/audio/speech` and `/audio/transcriptions`, so Piper ↔ pocket-tts-farsi can be swapped by URL. |
| Per-user pending cap, reject with `free_queue_full` | Per-workspace slot, extra tasks wait in line | Owner directive 2026-10-08 (zero-failure). See [Fair use](#fair-use-and-concurrency). |
| PaddleOCR local | In-process `PaddleLocalEngine`, pages run **one at a time** | `process_pages_with_paddle` fans all pages out to threads at once; one big PDF would use every core and bypass the worker bound. |

## Flow

```
service quota gate ── quota OK ──► paid engine (unchanged)
        │ quota < cost
        ▼
free_fallback.route_task(task, capability)
   disabled  → existing "insufficient_quota" error (unchanged behaviour)
   queued    → task: is_free_fallback, fallback_tier="grace",
               fallback_state="queued", fallback_notice=<Persian notice>,
               task_status=init, webhook emitted; job admitted (never rejected):
                 scope slot free → shared queue tail
                 scope slot held → scope waiting line (FIFO)
                        │
FreeFallbackWorker (app lifespan, N=FREE_FALLBACK_MAX_WORKERS ≤ 5)
   LMOVE → begin_processing (guards duplicates) → free engine →
   save_result (usage_amount=0, not metered) / save_error, fallback_state
   → ack: release scope slot; next waiting job of the scope → queue tail
```

Without Redis (or if admission fails), the job runs in-process under the
same semaphore. The service degrades but does not fail. In this mode the
per-workspace line does not apply; the server-wide bound still does.

### Ask first (opt-in, transcription only)

Source: owner decision, 2026-11-15. A transcription created with
`ask_before_free_fallback: true` (the Telegram/Bale bot sends it) does not
move on its own when credit is short:

- `fallback_state="needs_choice"`, `task_status=init`, nothing processed and
  nothing charged. `fallback_choice_amount` (coins needed) and
  `fallback_choice_balance` (coins held) are set.
- `POST /transcribes/{uid}/free-fallback-choice` with `{"choice": "free"}` runs
  the `route_task` path above once. `{"choice": "decline"}` ends the task with
  `fallback_state="declined"` and no processing.
- Repeating the same choice returns the task unchanged. The other choice after
  an answer, or any choice on a task with no open question, returns 409
  (`free_choice_not_pending`).
- After a top-up the user sends the file again; that is a new task on the paid
  route.

Clients that do not send the flag keep the automatic route above.

A claim never stays in `choosing`:
- If the free route raises after the claim, the question goes back to
  `needs_choice` and the answer is a 503 (the bot tells the user to tap again).
- The periodic reconciler (`settle_parked_choices`) resets a `choosing` claim
  older than `FREE_CHOICE_CLAIM_TIMEOUT_SECONDS` (120) to `needs_choice`, logged
  as `free_fallback.choice_recovered`.
- A question nobody answered within `FREE_CHOICE_TTL_SECONDS` (6 h) is declined
  (`free_fallback.choice_expired`), even when the bot is gone.

## Fair use and concurrency

Source: owner directive, 2026-10-08. It replaces the per-user cap of 3
pending tasks and the `free_queue_full` error.

- **Scope.** The limit is per workspace (`workspace_id`). A task without a
  workspace uses its `user_id` (`policy.admission_scope`).
- **One per workspace.** `FREE_FALLBACK_MAX_PENDING_PER_WORKSPACE = 1`: each
  scope has one slot key. The slot owner is in the shared queue or is
  running.
- **Zero failure.** A task whose scope slot is taken is accepted and waits
  in `queue:tasks:free_fallback:waiting:<scope>`. When the owner finishes
  (success, failure, or skipped), the oldest waiting task takes the slot and
  goes to the **tail** of the shared queue. Tasks that are already queued
  run first, so one busy workspace cannot block others.
- **Server bound.** At most `FREE_FALLBACK_MAX_WORKERS` (default 5, clamped
  1..5) free jobs run at the same time on the server.
- **Atomicity.** Admit and release are Lua scripts. A task can never wait
  without a slot owner ahead of it. The slot expires after 24 h only if its
  job is lost; the next admission of that scope moves the oldest waiting
  task first.

| Redis key | Type | Content |
|---|---|---|
| `queue:tasks:free_fallback` | list | Shared FIFO, at most one job per scope |
| `queue:tasks:free_fallback:inflight` | list | Jobs that are running (crash recovery) |
| `queue:tasks:free_fallback:slot:<scope>` | string, TTL 24 h | Job that owns the scope slot |
| `queue:tasks:free_fallback:waiting:<scope>` | list | Jobs of the scope that wait for the slot |

## Platform credits exhausted (upstream HTTP 402)

Source: owner directive, 2026-10-08, after the OpenRouter balance went
negative and promptic, summarize, and chat failed with "service
temporarily unavailable".

This is the second zero-failure case: the user has quota, but the
platform's provider account has none. It is independent of
`FREE_FALLBACK_ENABLED`.

- **Where.** `utils/integrations/openrouter.py`, the one client that all
  text LLM calls use: `complete_chat_json` and
  `stream_chat_deltas_with_usage` for calls **without** a per-prompt model
  list (chat threads), and the OpenAI-compatible proxy
  (`post_chat_completion_unchecked`, `stream_chat_completion_bytes`).
  Prompts with `models:` in their YAML (promptic, titles, translate, OCR
  refine) never use this chain. They try only their own list; see
  [per-prompt-model-chains.md](per-prompt-model-chains.md).
- **What.** On HTTP 402, and on 408/429/5xx, connection or account
  errors, the same request is sent again with `DEFAULT_MODEL` (the
  Omniroute combo, prod `mirza-chat`), then `FREE_CHAT_MODEL`, then each
  `PLATFORM_CREDITS_FALLBACK_MODELS` entry (default `openrouter/free`).
  The model that failed is not retried, also not as a combo's first step
  (`LLM_COMBO_FIRST_STEPS`). Any error moves to the next model.
  `openrouter/free` routes to any available free model. Other fields
  (messages, temperature, `response_format`) do not change. Retries for
  OpenRouter-native ids (`google/`, `deepseek/`, `openrouter/`, …) go to
  `OPENROUTER_BASE_URL` with `OPENROUTER_API_KEY` when that key is set;
  the others go to the gateway.
- **Evidence.** 2026-10-08, in the rebuilt container with a simulated 402:
  both Gemma free models returned 429 (rate-limited upstream);
  `openrouter/free` answered with `nvidia/nemotron-3-super-120b-a12b:free`,
  billed 0. A single free model is not enough.
- **When not.** A caller-supplied `api_key` (not platform credentials), a
  request already on the free model, a stream that has started, or
  `PLATFORM_CREDITS_FALLBACK_ENABLED=false`. Then the original
  `OpenRouterCreditsExhaustedError` is raised, as before.
- **Billing.** `estimate_text_cost` returns 0 for `:free` models and
  `openrouter/free`, so the fallback reply is not billed. Stream usage
  carries the serving `model` for this reason.
- **Alert.** `platform_credits.exhausted` at CRITICAL, once per affected
  call; `platform_credits.fallback_model_failed` (WARNING) per free model
  that fails; `platform_credits.fallback_failed` (CRITICAL) when none can
  serve.
- **Limit.** Free models are rate-limited and have a daily request limit,
  and OpenRouter can refuse them while the balance is negative. When all
  fail, the user gets the old error. Top up credits on the alert; this
  path only bridges the gap. Free-model quality, mainly for Persian, is
  lower than the paid model.
- **Rollback.** `PLATFORM_CREDITS_FALLBACK_ENABLED=false`.

## Observability

Structured log events (logger `utils.free_fallback.*`):

| Event | Level | Fields |
|---|---|---|
| `free_fallback.admitted` | INFO | capability, task, scope, `state=queued\|waiting\|in_process`, queue_depth, scope_waiting |
| `free_fallback.queue_depth_spike` | WARNING | as above; queue depth ≥ `FREE_FALLBACK_QUEUE_DEPTH_WARN` (default 20) |
| `free_fallback.scope_backlog_spike` | WARNING | as above; one scope has ≥ `FREE_FALLBACK_SCOPE_BACKLOG_WARN` (default 10) tasks waiting (abuse signal) |
| `free_fallback.job_started` / `job_finished` | INFO | capability, task, scope, waited_s / run_s |
| `free_fallback.job_failed`, `admit_failed`, `ack_failed` | ERROR | with traceback |
| `free_fallback.promoted` | INFO | scope |
| `free_fallback.recovered_inflight` | WARNING | count |
| `platform_credits.exhausted` | CRITICAL | requested_model, fallback_models; logged without the 402 exception so the Sentry 402 filter keeps it |
| `platform_credits.fallback_model_failed` | WARNING | model, error |
| `platform_credits.fallback_failed` | CRITICAL | requested_model; no free model could serve |

The thresholds only log. They never reject a task.

## Code map

| Concern | File |
|---|---|
| Settings | `app/server/config.py` (`FREE_FALLBACK_*`, `FREE_CHAT_*`, `FREE_TTS_*`, `FREE_STT_*`) |
| Policy, notice, status fields mixin, scope, backlog thresholds | `app/utils/free_fallback/policy.py` |
| Redis queue, scope slots (Lua), crash recovery | `app/utils/free_fallback/queue.py` |
| Interception (`route_task`, `begin_processing`) | `app/utils/free_fallback/routing.py` |
| Worker pool + handler registry | `app/utils/free_fallback/worker.py` |
| TTS — Gooya/Piper sidecar | `app/apps/texttospeech/free_engine.py` |
| STT — Shenava Koochik sidecar (`stt-shenava/`) | `app/apps/transcribe/free_engine.py` |
| OCR — PaddleOCR local | `app/apps/ocr/free_engine.py` |
| Chat — `FREE_CHAT_MODEL` (default `opencode-go/deepseek-v4.1-flash`) | `app/apps/language/chat/free_engine.py` |
| Per-prompt model lists (promptic, translate, titles, OCR refine) | `docs/per-prompt-model-chains.md` |

Paid economy tier: a transcribe task created with `provider="shenava"` runs on
the same sidecar right away (no free-queue wait) and is metered at the
`transcribe.providers.shenava.per_minute` price (default 0.1, one tenth of
Soniox; the default applies even when `AI_TOOLKIT_PRICING` omits it). An
unfunded `shenava` task still falls back to the grace queue
(`app/apps/transcribe/economy.py`).

Wired gates: `process_tts`; `process_transcribe` (main Soniox gate); OCR
fast-lang, legacy, pipeline, and document-intelligence gates;
`complete_assistant_message` (non-stream chat).
`resume_stuck_ocr_tasks` skips grace-tier tasks, because the free queue
recovers them.

## Plan

**Phase 1 — architecture (this change).** Policy, queue, worker, routing,
four adapters, gates above, status fields, and unit tests (core modules
100 % covered). The default is off.

**Phase 2 — engines and remaining gates.**
1. Build the `gooya-tts` and `nemotron-asr` sidecars (CPU, OpenAI-compatible,
   STT owns >120 s chunking) and add them to the root compose `bot` profile
   with health checks and CPU limits (`cpus:`). Then set `FREE_TTS_BASE_URL`
   and `FREE_STT_BASE_URL`.
2. Streaming chat (`iter_billed_reply_stream`): route to the free model and
   send the notice as an SSE meta event. This needs agreement on the client
   contract with mirza-bot and mirza-web.
3. Remaining 402 sources: `openai_compat/*` (`/v1/chat/completions`,
   `/v1/audio/*`), OCR archive and refine gates, X-post text path,
   promptic/translate. Each needs a product decision on whether it is
   "Chat/TTS/STT/OCR" in the spec's sense.
4. Clients (mirza-bot, mirza-web) render `fallback_notice` and
   `fallback_state`.

**Phase 3 — verification and release.** Load test: N concurrent unfunded
OCR/STT/TTS tasks from a few workspaces, CPU stays bounded (cgroup
metrics), at most 5 jobs run, one per workspace, and zero 402/500.
Real-journey check with a depleted test account. Then enable one capability
at a time (`FREE_FALLBACK_CAPABILITIES=ocr` first: no new service needed).

## Open decisions (owner)

- **Fair-use admission** — resolved 2026-10-08; see
  [Fair use](#fair-use-and-concurrency).
- **Top-up during the queue wait** — a user who pays while queued still gets
  the free engine. Re-checking quota at dequeue is possible later.
- **Disabling with jobs pending** — the worker stops when the flag is off.
  Queued tasks stay `init` until it is on again. Drain first, or
  re-run them through the paid path.

## Rollout and rollback

- Rollout: deploy with the flag off. Then set `FREE_FALLBACK_ENABLED=true`
  and `FREE_FALLBACK_CAPABILITIES=ocr`, verify, and widen.
- Upgrade note: jobs queued before the scope change have no `scope`. They
  run normally and do not hold a slot.
- Rollback: `FREE_FALLBACK_ENABLED=false`. Every gate returns to the
  previous `insufficient_quota` behaviour. New task fields are additive with
  defaults; no migration.
- Single-instance assumption (same as `resume_stuck_ocr_tasks`): scaling
  ai-toolkit to more than one replica needs per-job ownership before
  `recover_inflight` is safe.
