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
