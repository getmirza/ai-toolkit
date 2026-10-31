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

2. Then stream **raw binary audio frames**. Optional text control messages:
   `{"type":"end"}`, `{"type":"finalize"}`, `{"type":"keepalive"}`.

3. Server sends JSON messages:

   | Message | Meaning |
   |---------|---------|
   | `{"type":"partial","text":...}` | interim transcript |
   | `{"type":"final","text":...}` | finalized segment |
   | `{"type":"finished","final_audio_proc_ms":...,"total_audio_proc_ms":...}` | session end; includes `task_uid` / `file_url` when the recording was persisted |
   | `{"type":"error","detail":...}` | failure (bad config, buffer overflow, upstream) |

   Errors may also carry `code` (`provider_error`, `internal_error`,
   `audio_buffer_limit`, `invalid_control`) and `retryable`. A session that
   failed upstream ends with one `provider_error` (`provider`, `reason`,
   `retryable: true`, `task_uid`) and no `finished`; its recording and partial
   text are stored as an `error` task.

   Close codes: `4401` unauthorized, `4403` missing/invalid `SONIOX_API_KEY`.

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
| Submission queue | `TRANSCRIBE_QUEUE_ENABLED` (0), `TRANSCRIBE_QUEUE_SLOTS` (4), `TRANSCRIBE_QUEUE_PER_SCOPE` (2) | Redis priority queue in front of submission: blocking requests and short audio first, aging prevents starvation, restart recovers in-flight jobs. Falls back to a bounded in-process run when Redis is unusable. |
| Reconciler | `TRANSCRIBE_RECONCILE_ENABLED` (1), `_INTERVAL_SECONDS` (60), `_STALE_SECONDS` (180), `_MAX_AGE_SECONDS` (21600) | Settles `processing` tasks from the Soniox job state when the webhook never arrived. Webhooks for completed tasks are ignored (no re-billing). |
| Time estimate | none | New tasks carry `estimated_seconds`, `estimated_range_seconds`, `estimated_completion_at`, `estimate_basis`. `GET /estimates/transcribe?audio_seconds=N[&source_url=...]` answers before a task exists. Constants in `eta.py` come from 391 completed tasks; each finished task logs `transcribe.eta_accuracy` for re-fitting. |
| Auto جزوه | `TRANSCRIBE_AUTO_STRUCTURE_ENABLED` (0) | Off: users must receive the original transcript. The bot has its own switch `AUTO_STRUCTURE_ENABLED`. To return per user. |
| Audio export | `AUDIO_EXPORT_MAX_BYTES` (40 MiB), `AUDIO_EXPORT_MAX_SOURCE_BYTES` (600 MiB), `AUDIO_EXPORT_PER_HOUR` (10) | `POST /audio-exports` returns a mono mp3 of a video task, sized under the cap (bitrate 24-96 kbps from the duration). Free, cached on the task, our Media files only. YouTube is not available: the server is asked to sign in (Cobalt `error.api.youtube.login`, yt-dlp). |

Social video links (X, Instagram): the audio is stored in Media first and the
public Media URL is given to Soniox; the task waits until Media serves the file.
