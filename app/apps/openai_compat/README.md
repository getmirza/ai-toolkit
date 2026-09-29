# OpenAI-compatible media APIs

`GET /openai/v1/models` returns chat models and media models from configured
providers. Media IDs use `provider/upstream-model-id`; capability metadata is
one of `transcription`, `speech`, `image`, or `image_edit`. Model catalogs
that providers expose are cached for 15 minutes. A temporary catalog outage
uses the last successful result for that provider.

The model list includes `name`, `owned_by`, `capabilities`, input/output
modalities, request fields, supported REST paths, `websocket_path`, the
WebSocket request/response mode, and protocol names. Every listed media model
supports both its listed REST endpoint and `/openai/v1/ws` with the same
namespaced model ID. When the upstream catalog provides them, each model
also includes its description, price, supported parameters, defaults, voices,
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

`/openai/v1/realtime?model=<model-id>` implements the OpenAI Realtime
transcription event protocol. It buffers audio until
`input_audio_buffer.commit`, then calls the selected model's transcription
adapter and returns transcript events. This endpoint currently provides
request/response transcription over a persistent WebSocket; it does not expose
upstream partial recognition while audio arrives. Send `session.update` with
`session.type: "transcription"` and a catalog model ID, append base64 audio
using `input_audio_buffer.append`, then send `input_audio_buffer.commit`. PCM16
is the default input (`audio/pcm`, 24 kHz, mono); WAV, MP3, OGG, FLAC, WebM, and
AAC can be selected with `session.audio.input.format.type`. The selected model
routes to the same provider adapter as REST. This is a WebSocket request flow;
it does not provide upstream partial recognition while audio is arriving.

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
