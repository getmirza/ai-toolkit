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
  - cursor/claude-haiku-5-5
  - cinf/deepseek-v4-flash
```

The prompt files are mounted read-only into the container, so a change to
a list takes effect on the next call. No rebuild is needed.

## Rules

- **When the next model is tried.** The same failover reasons as the
  platform chain (`classify_upstream_failure`): 402 credits, 408, 429, any
  5xx, a connection error, and a provider account error (401, or 400/403
  that names one). A per-prompt chain also moves on when the router does
  not know the model: a 404, or a 400/422 whose error says
  `model_not_found` / "unknown model" / "does not exist".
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
- a `cost_tier: cheap` prompt lists a fallback whose input or output price
  is above its primary's;
- a list is empty or has a duplicate, or a file still uses a bare `model:`;
- a listed id is in neither `app/tests/fixtures/omniroute_model_ids.txt`
  (a snapshot of Omniroute `/v1/models`, refresh it when you add a model)
  nor `model_prices.yaml` (for ids routed straight to OpenRouter, such as
  `openrouter/free`).

Chain shape checks (pending: they report as xfail until
`CHAIN_SHAPE_ENFORCED = True` in the test, which is set together with the
final per-prompt lists):

- at least 5 models from at least 4 distinct routes. A route is the
  Omniroute connection, so the aliases `agy`/`antigravity`, `cc`/`claude`,
  `cinf`/`cheaperinference`, `cu`/`cursor`, `cx`/`codex` and `kr`/`kiro`
  count as one route each. The same model through two routes counts as two;
- no two adjacent entries on the same route, so that one provider outage
  costs only one failed attempt.

## Logging

Each call logs one line, with no prompt text and no secrets:

```
llm.chain trace_id=… prompt=translate chain=codex/gpt-6-luna>cursor/claude-haiku-5-5>cinf/deepseek-v4-flash served_by=cursor/claude-haiku-5-5 skipped=codex/gpt-6-luna:429/rate_limited
```

The level is INFO when the first model served with nothing skipped, and
WARNING otherwise. The reasons are `<status>/<reason>` (`rate_limited`,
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
