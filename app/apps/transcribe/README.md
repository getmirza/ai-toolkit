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

   Close codes: `4401` unauthorized, `4403` missing/invalid `SONIOX_API_KEY`.
