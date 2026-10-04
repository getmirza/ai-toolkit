# OpenAI-compatible media APIs

Public base URL: `https://getmirza.ir/v1` (Traefik rewrites `/v1/...` to
`/api/ai/v1/openai/v1/...`; the long form keeps working). Authenticate with
`x-api-key: <key>` or `Authorization: Bearer <key>`:

```python
from openai import OpenAI

client = OpenAI(base_url="https://getmirza.ir/v1", api_key=MIRZA_API_KEY)
```

WebSockets use the same prefix: `wss://getmirza.ir/v1/ws` and
`wss://getmirza.ir/v1/realtime?model=<model-id>`. Paths below are relative to
the service root.

`GET /openai/v1/models` returns chat models and media models from configured
providers. Media IDs use `provider/upstream-model-id`; capability metadata is
one of `transcription`, `speech`, `image`, or `image_edit`. Model catalogs
that providers expose are cached for 15 minutes. A temporary catalog outage
uses the last successful result for that provider.

The model list includes `name`, `owned_by`, `capabilities`, input/output
modalities, request fields, supported REST paths, `websocket_path`, the
WebSocket request/response mode, and realtime protocol names. Each model
advertises only transports supported by its adapter. When the upstream catalog
provides them, each model also includes its description, price, supported parameters, defaults, voices,
languages, limits, and streaming support. Filter with `capability`, `provider`,
`transport`, or `search`; `limit` and `after` provide cursor pagination. For
example:

```text
GET /openai/v1/models?capability=image&provider=openrouter&search=flux&limit=50
GET /openai/v1/models?capability=speech&transport=websocket&limit=50
```

The media endpoints dispatch by the ID prefix:

| Endpoint | Providers |
| --- | --- |
| `POST /openai/v1/audio/transcriptions` | OpenAI, OpenRouter, Groq, Gemini, Soniox, Speechmatics, ElevenLabs Scribe |
| `POST /openai/v1/audio/speech` | OpenAI, OpenRouter, Gemini, Soniox, ElevenLabs |
| `POST /openai/v1/images/generations` | OpenAI, OpenRouter, Gemini, xAI, Replicate, fal |
| `POST /openai/v1/images/edits` | Models advertised with the `image_edit` capability |

`POST /openai/v1/images/edits` accepts the source image as `image` (as sent by
the OpenAI SDKs), `image[]`, or the legacy `file` field. GPT image models
always return base64 upstream; `response_format` is applied by this service.
Speechmatics detects the language when `language` is omitted.

OpenRouter image models are listed only when at least one provider endpoint
publishes a price; models with no endpoint or empty rates are hidden because
they cannot be billed safely.

Image streaming follows OpenAI's image streaming API. Send `stream: true`
(optionally `partial_images` 0-3) to `POST /openai/v1/images/generations`; the
response is `text/event-stream` with `image_generation.partial_image` /
`image_generation.completed` events and a final `data: [DONE]`. Image edits do
not stream: OpenRouter rejects streaming for image-to-image requests, so
`images/edits` with `stream: true` returns 400 (`param: "stream"`) before any
charge; `stream_endpoints` in the catalog lists where streaming applies. Only models with
`supports_streaming: true` and `stream_protocols: ["sse"]` accept it; others
return 400 with `param: "stream"`. Streamed images are always base64, so
`response_format` must be omitted or `b64_json`. On `/openai/v1/ws`, the same
`request.create` body with `stream: true` relays each event as its own
WebSocket message, then `response.done`. Usage is metered once, from the
completed event; an upstream error or a stream without a completed image is
not charged.

Acting for another user (`user_id` / `workspace_id` in the request body) is
allowed only for API keys with admin on the AI service, e.g. `admin:ai/*`
(service accounts such as mirza-bot). Other keys, including self-service user
keys, are always billed as their owner and get 403 `on_behalf_forbidden` when
they name a different user or workspace.

Errors keep the platform envelope (`message`, `error_code`, `detail`) and add
OpenAI's `error` object (`message`, `type`, `param`, `code`), so OpenAI SDKs
raise typed errors.

`GET /openai/v1/capabilities` lists all paths. REST uses the OpenAI request
schemas in the table above. TTS and image generation do not have an OpenAI
WebSocket protocol, so `/openai/v1/ws` provides a WebSocket transport for the
same REST request bodies and namespaced model IDs. Its URL is
`wss://<host>/api/ai/v1/openai/v1/ws`. Send one JSON message per request:

```json
{
  "type": "request.create",
  "path": "/audio/speech",
  "body": {
    "model": "openai/tts-1",
    "input": "Hello",
    "voice": "alloy",
    "response_format": "mp3"
  }
}
```

For transcriptions, `body.file` is `{ "filename": "clip.wav", "data": "<base64>" }`.
For image edits, `body.image` and optional `body.mask` use the same file object.
Each WebSocket file is limited to 10 MiB. Transcription and image requests return
their OpenAI response in `response.completed`; speech returns audio chunks in
`response.output_audio.delta` events and finishes with `response.done`. Errors
use the OpenAI `{ "type": "error", "error": ... }` shape. Authenticate the
WebSocket handshake with a Bearer token or `x-api-key`.

`/openai/v1/realtime?model=<model-id>` exposes model-specific realtime
protocols. OpenAI Realtime and GPT-Live models preserve native incremental
audio and transcript events. Gemini Live models are listed only after an
authenticated setup probe; the adapter accepts 16 kHz PCM input and emits
24 kHz PCM output. ElevenLabs `scribe_v2_realtime` maps Scribe partial and
committed transcripts to OpenAI Realtime events. Soniox TTS streams generated
audio chunks. Other
transcription models buffer audio until
`input_audio_buffer.commit`, then calls the selected model's transcription
adapter and return transcript events. Send `session.update` with
`session.type: "transcription"` and a catalog model ID, append base64 audio
using `input_audio_buffer.append`, then send `input_audio_buffer.commit`. PCM16
is the default input (`audio/pcm`, 24 kHz, mono); WAV, MP3, OGG, FLAC, WebM, and
AAC can be selected with `session.audio.input.format.type`. The selected model
routes to the same provider adapter as REST. Native models can be found with
`GET /openai/v1/models?transport=realtime`; their declared
`realtime_protocols` identify the upstream event protocol.

ElevenLabs TTS models require a voice the configured account owns. The model
catalog includes the account's available voice IDs and omits ElevenLabs TTS
models when the account has no usable voice. Public library voices are not
advertised as callable for accounts that cannot use them.

For OpenAI Realtime transcription or speech sessions, send the usual
`session.update`, audio-buffer, conversation, and response events. GPT-Live
starts from `session.update`, accepts `input_audio_buffer.append`, and streams
audio and transcript events in the OpenAI Realtime event shape. For Soniox TTS,
send `conversation.item.create` with `input_text`, then `response.create`; audio
arrives in `response.output_audio.delta` events until `response.done`.

OpenAI-compatible proxy credentials remain separate from direct OpenAI
credentials. Use `OPENAI_API_KEY` with `OPENAI_BASE_URL` for the proxy and
`OPENAI_DIRECT_API_KEY` for OpenAI's API. Other credentials use their provider
names in `sample.env`. Replicate and fal image models also require explicit
IDs in `OPENAI_COMPAT_REPLICATE_IMAGE_MODELS` and
`OPENAI_COMPAT_FAL_IMAGE_MODELS`. Direct Gemini image IDs are opt-in through
`GEMINI_IMAGE_MODELS`; add only IDs for which the Google project has image
generation quota. OpenRouter's Google image models remain listed independently.

Quota estimates use the existing finance configuration. Transcription pricing
can be set by provider and model under `transcribe.providers`; TTS pricing can
be set by provider and model under `speech.providers`; image pricing can be
set by model under `image.models`. See the `AI_TOOLKIT_PRICING` example in
`sample.env`.
