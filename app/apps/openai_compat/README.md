# OpenAI-compatible media APIs

`GET /openai/v1/models` returns chat models and media models from configured
providers. Media IDs use `provider/upstream-model-id`; capability metadata is
one of `transcription`, `speech`, `image`, or `image_edit`. Model catalogs
that providers expose are cached for 15 minutes. A temporary catalog outage
uses the last successful result for that provider.

The media endpoints dispatch by the ID prefix:

| Endpoint | Providers |
| --- | --- |
| `POST /openai/v1/audio/transcriptions` | OpenAI, OpenRouter, Groq, Gemini, Soniox, Speechmatics, ElevenLabs Scribe |
| `POST /openai/v1/audio/speech` | OpenAI, OpenRouter, Gemini, Soniox, ElevenLabs |
| `POST /openai/v1/images/generations` | OpenAI, OpenRouter, Gemini, xAI, Replicate, fal |
| `POST /openai/v1/images/edits` | Models advertised with the `image_edit` capability |

OpenAI-compatible proxy credentials remain separate from direct OpenAI
credentials. Use `OPENAI_API_KEY` with `OPENAI_BASE_URL` for the proxy and
`OPENAI_DIRECT_API_KEY` for OpenAI's API. Other credentials use their provider
names in `sample.env`. Replicate and fal image models also require explicit
IDs in `OPENAI_COMPAT_REPLICATE_IMAGE_MODELS` and
`OPENAI_COMPAT_FAL_IMAGE_MODELS`.

Quota estimates use the existing finance configuration. Transcription pricing
can be set by provider and model under `transcribe.providers`; TTS pricing can
be set by provider and model under `speech.providers`; image pricing can be
set by model under `image.models`. See the `AI_TOOLKIT_PRICING` example in
`sample.env`.
