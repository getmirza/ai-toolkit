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

`mirza-stt-economy` writes other languages on the standard tier at the standard
price (`economy.py`); the task then carries `meta_data.economy_language`.

Where the name is accepted: the `model` field of the task create routes and of
`POST /v1/audio/transcriptions`, and `GET /v1/models?capability=transcription`
lists both with their price. Task responses report the name in `mirza_model`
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

A subscription is saas enrollments of the asset `dictation_seconds`
(`dictation_sub.py`). A session with `purpose: "dictation"` and without
`attempt_mode: "segments"` is a *subscription session* when the user has
seconds left and runs fewer than `DICTATION_SUB_MAX_SESSIONS` (2) subscription sessions at that
moment. Every other session is a coin session, exactly as before; the
`reason` in the `session` message says why: `attempt` (the config has
`attempt_mode: "segments"`: meeting live links stay on coins), `no_seconds`,
`session_limit`, `unavailable` (saas or Mongo did not answer within 3 s, or
billing is off).

- **Seconds left** is the saas quota `leftover` of `dictation_seconds`. It is
  read the way saas spends it: the workspace's enrollments and then the
  user's personal ones, added up (a personal workspace is read once). Credit
  (`available` on a postpaid tenant) never counts. When some enrollments
  show in both reads, saas refuses the sum (402) and the second try asks only
  for what one read alone shows.
- **Coins and debt:** overdue coin debt does not stop a subscription session
  (intended: the user paid for these seconds); it stops only what is paid in
  coins. A user *without coins* needs at least 5 s left to start one, and
  the session ends when the audio reaches the seconds left: the text so far
  is sent and kept, then the client gets `{"type":"error","error_code":
  "subscription_exhausted","retryable":false,"task_uid":...}` instead of
  `finished`, with close code `4402`. A user with coins is not cut; the
  audio above the seconds left is paid in coins.
- **Session limit:** a lease per running session in the Mongo collection
  `dictation_leases` (`{_id: "<user_id>:<slot>", user_id, slot, session_id,
  lease_until, reserved}`), renewed every 30 s, removed when the audio ends, free again
  90 s after a session died (TTL index on `lease_until`).
- **Session end:** the seconds left are read again and
  `min(duration, left)` is recorded as a usage of `dictation_seconds`
  (`meta_data.billing = "subscription"`, idempotency key
  `ai-toolkit:transcribe:<task_uid>:dictation_seconds`). Only the seconds
  above that are priced in coins (`billing = "subscription_overflow"`, key
  `...:dictation_overflow`). A 402 for the seconds (another session spent
  them) is tried once more with what is left. When saas could not record the
  seconds for another reason, no coins are charged for them (never twice).
- **Attempts:** the keyboard's `attempt_id` (no mode) does not stop a
  subscription session, and one attempt is charged once, in seconds and in
  coins together (`utils/billing/attempt_seconds.py`, collection
  `attempt_seconds`, kept 7 days like the coin ledger). A live link of an
  attempt draws only the audio no earlier part has paid: a retry that replays
  the whole dictation draws nothing more, a longer one draws the difference.
  A coin part of the attempt (overflow, a live coin session, the batch
  fallback) is priced only on the audio the seconds paid for do not cover
  (usage `meta_data.attempt_seconds_covered`; only its transcription cost,
  never a translation), then goes through the coin ledger as before.
  An attempt takes at most 4 subscription live parts, like the coin ledger;
  a part above that, after the 7-day window, or a coin part the coin ledger
  no longer takes, is charged on its own in full, so an attempt id used
  again is never free. An attempt without a seconds record is charged
  exactly as before. A coin part that names no audio duration (chunked
  batch) keeps its price.
- **saas failures:** the read of the seconds left and the usage are each
  tried 3 times at a session's end. Every subscription session has a claim
  in `attempt_seconds` (its attempt's record, or a record of its own when it
  has no attempt or the attempt takes no more parts). The amount is stored
  on the claim (`asked`) *before* the usage is sent. A draw that still has
  no outcome (a 5xx, a lost answer, a restart) stays *open*: live parts count
  it as covered (never drawn twice), coin parts do not (never free). The
  transcribe reconciler meters such a session again after 5 minutes
  (`dictation_sub.reconcile_claims`: only due claims, oldest first, at most
  8 tries with growing waits; then `dictation_sub.reconcile_gave_up`, an
  error for a person). A replay sends exactly the `asked` amount under the
  same idempotency key, whatever is left by then: saas may have recorded the
  first request, and only a 402 says it did not. A 402 for seconds is
  expected (another session spent them) and is not counted in
  `mirza_toolkit_billing_meter_failures_total`.
- **Two sessions without coins:** a session of a user without coins reserves
  its seconds on its lease (`reserved`); another such session gets only the
  seconds left minus what others reserved, and is refused under 5 s. What an
  ended session used stays reserved until its usage is recorded (at most
  10 minutes). Two that start at the same moment may both be refused, never
  both get everything.
- **Known limits:** seconds are not refunded (a failed live session is never
  billed; a refunded coin part does not give seconds back). A coin part and
  a seconds part of one attempt that end at the same moment are not
  coordinated. When a draw had no outcome and the batch fallback of the same
  attempt paid coins before the reconciler confirmed the seconds, that audio
  is paid in both; nothing is given back by itself, and
  `dictation_sub.paid_twice` (error) names the user and the seconds.
- **Logs:** `dictation_sub.session_started`, `dictation_sub.limit_reached`,
  `dictation_sub.decide_failed`, `dictation_sub.metered`,
  `dictation_sub.meter_failed`, `dictation_sub.lease_renew_failed`,
  `dictation_sub.lease_lost`, `dictation_sub.lease_release_failed`,
  `billing.attempt_seconds_applied`, `billing.attempt_seconds_unreadable`,
  `billing.attempt_seconds_no_duration`, `billing.attempt_seconds_closed`,
  `dictation_sub.exhausted`, `dictation_sub.reconciled`,
  `dictation_sub.reconcile_failed`, `dictation_sub.reconcile_gave_up`,
  `dictation_sub.paid_twice`, `dictation_sub.draw_not_durable`,
  `dictation_sub.no_free_seconds`. The
  task's `meta_data.billing` is `subscription` for such a session.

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
