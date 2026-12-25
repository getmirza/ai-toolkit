# Dictation (Mirza Qalam)

Hold-to-talk dictation: live audio goes through the realtime transcribe
socket, then the raw transcript is turned into typed text.

## API

- `GET /api/ai/v1/dictation/vocabulary` — the caller's personal terms.
- `PUT /api/ai/v1/dictation/vocabulary` — replace terms (`{"terms": [...]}`,
  max 200 terms, 64 chars each).
- `POST /api/ai/v1/dictation/cleanup` — `{"text", "transcribe_task_uid"?}` →
  `{"uid", "text", "raw_text"}`. Runs the `cleanup` prompt synchronously and
  meters it like any Promptic run. `402` on insufficient quota, `502` on
  provider failure.
- `POST /api/ai/v1/dictation/quality` — keyboard quality summaries
  (`{"items": [<=20]}`, counters only, auth required). `204` always; dropped
  unless `QUALITY_TELEMETRY_ENABLED=true`. Forwarded to Rybbit when
  `RYBBIT_URL`, `RYBBIT_API_KEY` and `RYBBIT_QUALITY_SITE_ID` are set.
  Contract: `keyboard/QUALITY_TELEMETRY.md` (Mirza workspace). Schema 2 `kind = keytrace`
  (opt-in detailed trace, key identity and scrubbed correction text) is described in
  `docs/KEYBOARD_TRACE_V2_2026-12.md` of the flow repo; its Rybbit events are `kb_*`.
- `POST /api/ai/v1/dictation/cleanup/{uid}/feedback` — `{"rating": "good"|"bad",
  "note"?}`; stored in the PrompticTask `meta_data.feedback`.

## Vocabulary

Terms are added to Soniox `context.terms` when a realtime session opens
(`apps/transcribe/realtime.py`) and listed in the cleanup prompt. A vocabulary
lookup failure never blocks the session.

## Keyboard intelligence (schema 3)

The Android outbox posts field-level typing summaries and voice turns to the existing
authenticated quality endpoint. This branch requires fresh opt-in. The field session
UUID joins turns to typing, the item UUID deduplicates retries, and counters describe
the reaction to an engine action. There is no account join or global user count.
Do not infer unique people or replay individual keystrokes. The service discards
legacy detailed key traces. Legacy coarse reports remain on the existing path.
Schema 3 never goes to Rybbit. MongoDB database keyboard_quality uses a 35-day
TTL for windows and generated reports. Expiration runs asynchronously.

The product owner reviews the daily and weekly summaries on
/back-office/keyboard-quality/ via human-only ai/backoffice read access to
GET /api/ai/v1/dictation/quality/intelligence. Operations owns missing data
and stale reports. The existing background worker checks each 15 minutes,
upserting the last complete UTC day and Monday-based week. Reports use receipt
time, including offline retries. Compare the latest two observed stable numeric
versions in the same period. Interactive comparison supports prereleases and
defaults to the preceding period. Feature selection filters issues only.

Effort is typed plus deleted graphemes per field session. Each session contributes
at most once to friction, 1 for the highest confidence tier, 0.5 for medium and
0 for low. Quality is 100 minus friction percent. These are provisional weights.
Manual typing, an isolated backspace and pauses alone carry no penalty.
Swipe success excludes pending outcomes and includes attempts without insertion
as possible failures. Coverage is resolved outcomes per insertion. Suggestion
acceptance divides explicit picks by eligible strip updates. Voice fallback
requires the matching voice session. Latencies include recording or gesture
time. Zero exposure yields null. The issue rate is affected sessions divided
by all filtered sessions. Severity, evidence confidence and reach are ordered
separately. New or worsening issues require at least 30 sessions per group,
five affected sessions and disjoint 95% Wilson intervals. Cohort mix, multiple
comparisons and repeated sessions can bias this screen. Confirm causes with
controlled reproduction. No automatic finding constitutes a verified cause.

For gaps, check the feature switch, active worker, storage errors, TTL index,
queue drops, app version and consented field eligibility before interpreting a
quiet period. No global installation denominator exists. A device that never
reconnects cannot report a loss. Deploy the receiver before the new client.
Rollback by disabling QUALITY_TELEMETRY_ENABLED and the Android build switch.
Disabled requests are acknowledged and dropped. Preserve the legacy trace
discard on rollback. Do not copy production data into fixture tests.

On uln with an isolated loopback Mongo container, run from ai-toolkit/app.
The optional wire case uses a JVM keyboard queue, real loopback HTTP, test
auth overrides and a random test database removed on exit. Set QUALITY_ANDROID_ROOT
to the mirza-flow checkout and QUALITY_TEST_MONGO_PORT to the disposable port.

```sh
.venv/bin/python -m pytest -q --no-cov tests/unit/test_product_intelligence.py tests/unit/test_dictation_quality.py tests/unit/test_sentry_quality_body.py
```

### Action evidence in schema 3

Use the receiver supporting the optional actions and work_ms pair before upgrading
the client. Old summaries without the pair have unknown action coverage. The app
requires renewed consent. A summary UUID and action index identify a logical
action, preserved across retries. The only time attached to an action is the
100 ms rounded offset from field entry. Up to 128 edits and modality changes
are carried per summary. Normal text keystrokes, characters, key labels and
touch coordinates are excluded. Device model comes from Android Build.MODEL.
The field-level network_type uses the existing stream_quality_events.py
transport vocabulary with unknown for missing observation. No route, address,
operator or wireless name is collected. Model and connection class are filters,
excluded from individual sample rows. Model choices are limited to 500.

Interpret the scores as hypotheses about extra effort. Switching input methods,
picking a suggestion and applying autocorrection score zero. Delete and word
delete count one action regardless of characters removed and score one point,
or two after recent automatic, swipe, suggestion or voice output. Delete then
retype and changing a swipe result score two. Explicit autocorrection reversal
scores three. A press can generate both a delete and its semantic outcome.
Points are evidence totals, never physical click counts or confirmed defects.
Corrections count rewrites, swipe fixes and reversals. The delete rate divides
delete actions by manually typed graphemes in instrumented summaries only,
scaled to 100. It can exceed 100 and is undefined without manual typing.
work_ms sums gaps of up to two seconds across observed interactions.
active_ms covers manual activity only. Neither measures foreground uptime.

The admin API returns counts across all matching summaries and at most 50 recent
actions, ordered by summary receipt then reverse array order. Window numbers
expire with the response. The keyboard product owner should review the daily
and weekly rates alongside sample coverage and the matching version baseline.
For a cross-component render test, set QUALITY_TEST_RESPONSE to an unused
temporary file in the Python report test and reuse the path in user-dashboard
with bun test src/sections/back-office/keyboard-quality.
