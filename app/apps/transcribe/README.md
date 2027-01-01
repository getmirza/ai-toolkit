# Transcribe

Transcribe converts audio/video input to text.

## Responsibilities

- Accept audio or video file URLs.
- Accept direct multipart uploads without using an external media service.
- Accept base64 uploads as data URLs.
- Select transcription provider/model, defaulting to Soniox.
- Chunk long audio with ffmpeg when enabled.
- Process provider webhooks.
- Store transcript, provider metadata, and per-minute finance usage.
- Resolve public X/Twitter status URLs through the internal Cobalt instance,
  upload the audio to Media, and continue through this same task lifecycle.
- Resolve public Instagram Reel/Post URLs through the same social-media path.
- Use a constrained recovery agent to select registered fallback providers when
  media acquisition fails; store exhausted plans in task metadata.

## Notes

Video handling belongs inside this app: video inputs should be normalized to audio
before sending to a transcription provider. Public X URLs follow the same rule;
the bot submits the URL to Toolkit and never calls Cobalt or Media directly.

## API

- `POST /api/ai/v1/transcribes`
- `POST /api/ai/v1/transcribes/upload/file`
- `POST /api/ai/v1/transcribes/upload/base64`
- `GET /api/ai/v1/transcribes/{uid}/result`

## Model names

Clients choose a stable Mirza name, not a provider: providers change behind the
scenes (Soniox is hedged by Shenava after 60 s), so a provider name could be
untrue. The name is independent of the queue lane below.

| Name | Tier | Languages | Price per minute (coins) |
|------|------|-----------|--------------------------|
| `mirza-stt` | standard (today Soniox) | all | `transcribe.providers.soniox` × markup (1.2) |
| `mirza-stt-economy` | economy (today Shenava) | Persian, English | `transcribe.providers.shenava` × markup (0.12) |
| `mirza-stt-tiny` | Telegram's open TinyASR models on our servers | about 75, `supported_languages` in the model list | as economy |

`mirza-stt-tiny` takes an optional `language` (`ar`, `tr`, `de`, …; left out, it is
detected) and never moves to another tier: a language without a model is refused
(400, or a task that fails with `unsupported_language`) and costs nothing. Each
model is loaded for its job and leaves the memory with it. Engine and models
are Apache-2.0 (github.com/dkaraush/tinyasr).

`mirza-stt-economy` writes other languages on the standard tier at the standard
price (`economy.py`); the task then carries `meta_data.economy_language`.

Where the name is accepted: the `model` field of the task create routes and of
`POST /v1/audio/transcriptions`, and `GET /v1/models?capability=transcription`
lists them with their price. Task responses report the name in `mirza_model`
(`provider` and `model` stay as internal details). The old values keep working:
`provider=soniox`, `provider=shenava`, and provider-style ids such as
`soniox/stt-async-v5`. A name combined with a different `provider` is a 422.

## Examples

Base URL `https://getmirza.ir`, authentication with `x-api-key`. Set
`KEY=<your key>` first.

Synchronous, OpenAI style (the call waits for the transcript; the response
adds `"model": "mirza-stt"` when the model was given by name):

```bash
curl -X POST https://getmirza.ir/v1/audio/transcriptions \
  -H "x-api-key: $KEY" \
  -F file=@a.mp3 -F model=mirza-stt -F language=fa
```

Task API: create, check, fetch the text. Use `model=mirza-stt-economy` (or the
old `-F provider=shenava`) for the economy tier:

```bash
curl -X POST https://getmirza.ir/api/ai/v1/transcribes/upload/file \
  -H "x-api-key: $KEY" -F file=@a.mp3 -F model=mirza-stt-economy

curl https://getmirza.ir/api/ai/v1/transcribes/$UID -H "x-api-key: $KEY"
curl https://getmirza.ir/api/ai/v1/transcribes/$UID/result -H "x-api-key: $KEY"
```

`?blocking=true` on the create routes only waits until the task was submitted
to the queue; it does not wait for the transcript. Poll `GET .../{uid}` until
`task_status` is `completed`, or set `webhook_url`.

## Batch lane

`lane` on the task create routes (`/transcribes`, `/upload/file`,
`/upload/base64`): `fast` (default) or `batch`. A batch task is processed only
while no fast task is waiting, on at most `TRANSCRIBE_BATCH_SLOTS` (1) slot, so
interactive work is never delayed by it. It has no fixed start time: the create
response carries no time estimate (`estimate_basis: "batch_lane"`) and says so in
`lane_note`. A batch task waiting longer than `TRANSCRIBE_BATCH_MAX_WAIT_SECONDS`
(86400, 24 h) competes as a fast task. Price tier and lane are separate
choices (batch + economy, fast + standard, and so on); billing is unchanged.
Without `TRANSCRIBE_QUEUE_ENABLED=1` there is no queue to wait in: the task runs
like any other and `lane_note` says so.

```bash
curl -X POST https://getmirza.ir/api/ai/v1/transcribes/upload/file \
  -H "x-api-key: $KEY" -F file=@a.mp3 -F model=mirza-stt-economy -F lane=batch
```

Support: the metric `mirza_toolkit_transcribe_queue_depth{lane="fast|batch"}`
and the log line `transcribe_queue.job_started task=… lane=… waited_s=…
queued_fast=… queued_batch=…` (also `batch_promoted` when the guard moves a
job). The Telegram/Bale bots send no lane and stay fast.

## Speakers and segments

A completed Soniox transcription also has who-said-what-when
(`speakers.py`), returned by `GET /api/ai/v1/transcribes/{uid}` next to
`result`, which is unchanged:

```json
{
  "segments": [{"start": 1.1, "end": 20.9, "speaker": 1, "text": "…"}],
  "speakers": [{"id": 1, "label": "گویندهٔ ۱", "seconds": 546.0}],
  "diarization": {"status": "done", "engine": "soniox:stt-async-v5", "num_speakers": 2, "reason": null}
}
```

- Times are seconds from the start of the file. Speakers are numbered 1, 2, …
  in order of first appearance. A segment has one speaker and ends at a
  speaker change, a sentence end, a pause over 1 s, or at the first word
  break after 20 s. Punctuation never starts a segment.
- `diarization.status` is `done`, or `skipped` with a `reason`: `short_audio`
  (under 2 minutes) or `chunked` (speaker numbers do not carry across chunks).
  When skipped, every segment is speaker 1 but the times are real.
- All three are `null` until the task completes, and stay `null` for engines
  without word times (economy/Shenava, X posts). `segments` is not sent in
  task webhooks; `speakers` and `diarization` are.
- The Soniox file model is `SONIOX_ASYNC_MODEL` (default `stt-async-v5`).
  Background: `docs/DIARIZATION_RESEARCH_2026-10.md` in the platform repo.

## Realtime WebSocket

`WS /api/ai/v1/transcribes/realtime` proxies live audio to Soniox and streams
transcript deltas back. Reuses the existing Soniox bridge in `realtime.py` —
no Gemini Live API.

### Auth

USSO via handshake headers (`Authorization: Bearer <jwt>` or `x-api-key`) or,
for browsers that cannot set headers, query params `?access_token=<jwt>` /
`?api_key=<key>`.

### Protocol

1. Client sends **one JSON config object** as the first message. Allowed keys:

   ```
   audio_format, model, language_hints, enable_endpoint_detection,
   enable_speaker_diarization, enable_language_identification,
   sample_rate, num_channels, context, translation,
   max_endpoint_delay_ms, endpoint_sensitivity,
   endpoint_latency_adjustment_level
   ```

   Unknown keys are ignored. Defaults: model `stt-rt-v5`,
   `audio_format=auto`, `language_hints=["fa","en"]`. The server injects its
   own Soniox `api_key` and `client_reference_id` — do not send them.

   The keyboard may add `"purpose": "dictation"` (never sent to the provider):
   the session is then paid from the user's subscription when one applies
   (see [Dictation subscription](#dictation-subscription)). Any other value
   is ignored.

   The keyboard may add `"cleanup": true` (never sent to the provider) when
   it will ask `POST /dictation/cleanup` for a plain cleanup of this text:
   the server then cleans each finished part of the text while the person
   speaks, and the last part as soon as its final words arrive after the
   stop, so the cleanup request finds them ready
   (`apps/dictation/fast_cleanup.py`). Without it nothing changes.

2. Then stream **raw binary audio frames**. Optional text control messages:
   `{"type":"end"}`, `{"type":"finalize"}`, `{"type":"keepalive"}`.

3. Server sends JSON messages:

   | Message | Meaning |
   |---------|---------|
   | `{"type":"partial","text":...}` | interim transcript |
   | `{"type":"final","text":...}` | finalized segment |
   | `{"type":"finished","final_audio_proc_ms":...,"total_audio_proc_ms":...}` | session end; includes `task_uid` / `file_url` when the recording was persisted |
   | `{"type":"error","detail":...}` | failure (bad config, buffer overflow, upstream) |
   | `{"type":"session","billing":"subscription","seconds_left":N}` or `{"type":"session","billing":"coin","reason":...}` | first message, only for a session that sent `purpose: "dictation"`: how it is paid |

   Errors may also carry `code` (`provider_error`, `internal_error`,
   `audio_buffer_limit`, `invalid_control`) and `retryable`. A session that
   failed upstream ends with one `provider_error` (`provider`, `reason`,
   `retryable: true`, `task_uid`) and no `finished`; its recording and partial
   text are stored as an `error` task.

   Close codes: `4401` unauthorized, `4403` missing/invalid `SONIOX_API_KEY`,
   `4402` no coins (`error_code: "insufficient_quota"`). The coin check runs
   at connect; a user without coins is refused when the config arrives (or
   after 10 s without one), unless the session is a subscription session.

### Dictation subscription

The keyboard subscription is run by saas (the finance service); this service
is a thin client of its *metered sessions* (`dictation_sub.py`, saas
`apps/session`). saas holds every rule: who has `dictation_seconds`, the two
sessions at the same time, one charge per dictation, the settling of sessions
that never finished.

- **Start.** A session with `purpose: "dictation"` and without
  `attempt_mode: "segments"` opens a saas session: asset
  `dictation_seconds`, fallback `coin` at the live price per second, and the
  keyboard's `attempt_id` as the saas `operation_key`. The `session` message
  tells the app the answer: `billing: "subscription"` with `seconds_left`, or
  `billing: "coin"` with a `reason`: `no_seconds`, `session_limit`, `attempt`
  (a meeting link: stays a coin session of this service), `unavailable` (saas
  did not answer within 3 s, or billing is off: a coin session of this
  service, as before).
- **Who charges.** A session saas opened is charged by saas at its finish,
  also when saas put it on coins (`fallback`). Every other session is charged
  here exactly as before; a session without the purpose never touches any of
  this.
- **Heartbeat.** The first after 5 s (so a short dictation has its seconds
  on record at saas), then every 30 s, with the seconds of audio so far. Its
  answer can move the session to coins (saas gave its slot to another session of the
  user; the app gets a second `session` message with `billing: "coin"`,
  `reason: "session_limit"`) or set a cap. When it says the session is over
  on the server (its lease ran out and saas settled it), the session ends at
  the next audio: `{"type":"error","error_code":"session_over",
  "retryable":true}` instead of `finished`.
- **Cap.** When nothing pays above the seconds left (no coins), saas answers
  `cap_units`; the session ends when the audio reaches it: the text so far is
  sent and kept, then the client gets `{"type":"error","error_code":
  "subscription_exhausted","retryable":false,"task_uid":...}` instead of
  `finished`, with close code `4402`.
- **No coins.** The coin check still runs at connect. A user without coins is
  refused when the config arrives (or after 10 s without one), unless saas
  runs the session on the subscription.
- **Finish.** One `finish` with the seconds used, under the key
  `ai-toolkit:rt-session:<saas session id>`, tried again after 1, 3, 6, 12
  and 25 s (about 50 s, inside saas's 90 s lease). If it never arrives it is
  counted in `mirza_toolkit_billing_meter_failures_total` and nothing is
  charged here: saas settles the session from its last heartbeat. A failed
  live session is closed with 0 seconds, and so is a saas session whose open
  answered after this service stopped waiting for it (3 s,
  `DICTATION_SUB_OPEN_TIMEOUT_SECONDS`).
- **One ledger per attempt.** An attempt is charged in exactly one place.
  An attempt this service's coin ledger already holds (its first link was a
  coin link here) stays there: a later declared dictation of it is a coin
  session (`reason: "attempt"`) and saas is not told. An attempt saas keeps
  as an operation goes to saas for every later part: a file charge, and the
  coin link of a declared dictation that could not open its saas session,
  are sent with `operation_key`, `operation_asset`, `units` (the audio
  seconds) and `units_amount` (the transcription cost) at their full price,
  and saas charges only the audio not paid yet. saas is asked with
  `GET /operations/{attempt_id}/coverage`, 3 times; if it cannot answer, the
  charge fails as a meter failure (it is not moved to this service's
  ledger). Only saas's own "no such route" answer (404 with the JSON body
  `{"detail":"Not Found"}`) means a saas without sessions: this service's
  ledger, as before. Any other 404 (the proxy answers one in plain text
  while saas restarts) is a failure like the rest. A live link without the
  purpose (older apps) never asks.
- **Deploy order:** deploy saas (with the metered sessions) first, then this
  service. With an older saas this service still works: dictations run on
  coins (`reason: "unavailable"`) and file charges use this service's
  ledger.
- **Not an operation part:** the chunked path of long files names no audio
  duration on its charge, so it always goes through this service's ledger.
- **Logs:** `dictation_sub.session_started`, `dictation_sub.open_failed`,
  `dictation_sub.heartbeat_failed`, `dictation_sub.billing_changed`,
  `dictation_sub.session_over`, `dictation_sub.exhausted`,
  `dictation_sub.metered`, `dictation_sub.finish_retry`,
  `dictation_sub.finish_failed` (error), `dictation_sub.close_failed`,
  `dictation_sub.late_session_closed`,
  `billing.operation_unknown`, `billing.operation_covered`. The task's
  `meta_data` has `saas_session_id` and `billing`.

### Providers and failover

Soniox is primary; Speechmatics is the backup for raw `pcm_s16le`/`pcm_f32le`/
`mulaw` mono audio with a `sample_rate`, and for `wav/mp3/ogg/flac/aac/m4a/mp4/
mpeg/amr`. `auto`/`webm` (browser MediaRecorder) always stay on Soniox. If the
serving provider errors or closes mid-session, the bridge reconnects to the
other one and replays the audio that is not final yet (raw audio: from the
last finalized point, at most 60 s, paced at up to 4x real time; containers:
the whole recording, unpaced, and only before the first final), logging
`stt.session_failover`. The provider must end the transcript within 15 s of
end of stream plus its measured backlog (raw audio, up to 60 s more). The
circuit breaker routes *new* sessions away from a provider after 3 failed
sessions (120 s); rejections of one session's own request (Soniox 400/408,
Speechmatics `invalid_*`, `protocol_error`, `idle_timeout`) still fail over
but are not counted. Its latency rule compares audio sent
with `total_audio_proc_ms` (raw audio only) and is controlled by
`STT_BREAKER_LATENCY_MODE` (`shadow` by default: logged and counted, routing
unchanged). Each session logs one `Realtime session end` line (provider,
outcome, audio, backlog max/p95, provider message gaps). Metrics:
`mirza_toolkit_stt_breaker_trips_total`, `mirza_toolkit_stt_breaker_open`,
`mirza_toolkit_stt_sustained_backlog_total`,
`mirza_toolkit_stt_realtime_sessions_total`,
`mirza_toolkit_stt_session_failover_total`.

## Meeting: the live text becomes the final text (compose)

Owner decision 2026-11-15. A meeting that was streamed live is not sent to the
file provider again after Stop: the words of its live links are kept, and only
the stretches the links missed (the gaps) are transcribed from the uploaded
file. Rules in `compose.py`, the work in `compose_run.py`, what each link
covered in `live_timeline.py`.

**What the app sends**

1. On every live link, in the session config (first text frame), next to
   `attempt_id` and `attempt_mode: "segments"`:
   - `link_id`: a new id for every socket of the recording (letters, digits,
     `_ . : -`, at most 100).
   - `save_audio: false`. Such a link is never ended by the audio buffer
     limit.
   One link is one unbroken stretch of the file. When the app has to drop
   audio, it closes the link and opens a new one.
2. On the file task, in `meta_data`, next to the same `attempt_id`:
   `"compose": {"duration_ms": <length of the file>, "links": [{"id":
   "<link_id>", "start_ms": <file time of the link's first audio>}, ...]}`.

**What the app gets back.** The normal task, polled as before. `meta_data.
compose_report` says what happened: `mode` (`composed` or `full`), `reason`,
`coverage_pct`, `gap_seconds`, `gaps`, `links`, `links_named`,
`audio_seconds`.

**Full transcription instead** (same task, same result fields), with
`reason`: `bad_request`, `no_journal`, `duplicate_link`, `no_link`,
`length_mismatch` (file and `duration_ms` differ by more than 2 s),
`uncovered` (more than 25 %), `too_many_gaps` (more than 30 an hour and more
than 5), `links_overlap`, `link_past_end`, `no_audio`, `empty_text`,
`timeout` (20 minutes), `error`. Audio the backup provider served has no word
times and counts as a gap. A compose cut off by a restart gets the full
transcription from the reconciler after 30 minutes.

**Billing.** The user pays the whole recording, once per attempt, exactly as
for a full transcription; the gap job is not charged. **Cache.** A compose
task takes no text from the content cache and gives none. **Speakers.** Our
diarizer runs on the whole file, as for every long audio.

**Switch.** `COMPOSE_MODE` (`off`), `COMPOSE_USER_IDS` (empty: user ids for
whom it is on while the mode is off), `COMPOSE_MAX_UNCOVERED_RATIO` (0.25),
`COMPOSE_MAX_GAPS_PER_HOUR` (30), `COMPOSE_LINK_WAIT_SECONDS` (120). While it
is off, and for every app that sends no `compose`, nothing changes. One log
line per compose task: `transcribe.compose task=... outcome=composed|full_pass
reason=... coverage_pct=... gap_seconds=...`; one per stored link:
`live_timeline.saved`. No transcript text is logged.

## Operations (2026-10)

Failure and delay handling added after the 2026-10-16 audit. All values are
environment variables read in `server/config.py`.

| Feature | Variable (default) | Behavior |
|---------|--------------------|----------|
| Submission queue | `TRANSCRIBE_QUEUE_ENABLED` (0), `TRANSCRIBE_QUEUE_SLOTS` (4), `TRANSCRIBE_QUEUE_PER_SCOPE` (2) | Redis priority queue in front of submission: blocking requests and short audio first, aging prevents starvation, restart recovers in-flight jobs. A second `batch` lane runs only while the fast lane is empty (see Batch lane). Falls back to a bounded in-process run when Redis is unusable. |
| Reconciler | `TRANSCRIBE_RECONCILE_ENABLED` (1), `_INTERVAL_SECONDS` (60), `_STALE_SECONDS` (180), `_MAX_AGE_SECONDS` (21600) | Settles `processing` tasks from the Soniox job state when the webhook never arrived. Webhooks for completed tasks are ignored (no re-billing). |
| Time estimate | none | New tasks carry `estimated_seconds`, `estimated_range_seconds`, `estimated_completion_at`, `estimate_basis`. `GET /estimates/transcribe?audio_seconds=N[&source_url=...]` answers before a task exists. Constants in `eta.py` come from 391 completed tasks; each finished task logs `transcribe.eta_accuracy` for re-fitting. |
| Auto جزوه | `TRANSCRIBE_AUTO_STRUCTURE_ENABLED` (0) | Off: users must receive the original transcript. The bot has its own switch `AUTO_STRUCTURE_ENABLED`. To return per user. |
| Audio export | `AUDIO_EXPORT_MAX_BYTES` (40 MiB), `AUDIO_EXPORT_MAX_SOURCE_BYTES` (600 MiB), `AUDIO_EXPORT_PER_HOUR` (10) | `POST /audio-exports` returns a mono mp3 of a video task, sized under the cap (bitrate 24-96 kbps from the duration). Free, cached on the task, our Media files only. YouTube is not available: the server is asked to sign in (Cobalt `error.api.youtube.login`, yt-dlp). |

Social video links (X, Instagram): the audio is stored in Media first and the
public Media URL is given to Soniox; the task waits until Media serves the file.
