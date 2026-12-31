"""FastAPI application server setup."""

import asyncio
import os

from fastapi import APIRouter, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi_mongo_base.core import app_factory

from apps.artifacts.routes import router as artifacts_router
from apps.backoffice.journey_routes import router as backoffice_journey_router
from apps.backoffice.problem_routes import router as backoffice_problems_router
from apps.backoffice.routes import router as backoffice_router
from apps.billing.routes import router as billing_router
from apps.converter.errors import (
    RetryableConversionError,
    retryable_conversion_error_handler,
)
from apps.converter.routes import router as artifact_convert_router
from apps.converter.task_routes import router as conversions_router
from apps.dictation import quality_reports
from apps.dictation.routes import router as dictation_router
from apps.gistjudge.routes import router as gistjudge_router
from apps.imagination.routes import router as imagination_router
from apps.insights.routes import router as insights_router
from apps.language.chat.routes import router as chat_router
from apps.language.promptic.routes import router as promptic_router
from apps.language.prompts.routes import router as prompts_router
from apps.language.translate.routes import router as translate_router
from apps.library.routes import router as library_router
from apps.ocr.convert_routes import router as convert_router
from apps.ocr.routes import router as ocr_router
from apps.ocr.services import resume_stuck_ocr_tasks
from apps.openai_compat.routes import router as openai_router
from apps.texttospeech.routes import router as texttospeech_router
from apps.trace.routes import router as trace_router
from apps.transcribe import live_timeline
from apps.transcribe.audio_routes import router as audio_exports_router
from apps.transcribe.estimate_routes import router as estimates_router
from apps.transcribe.highlight_routes import router as highlight_clips_router
from apps.transcribe.queue_worker import run_transcribe_queue_worker
from apps.transcribe.realtime import run_after_finish_worker
from apps.transcribe.realtime_sessions import router as realtime_sessions_router
from apps.transcribe.reconciler import run_transcribe_reconciler
from apps.transcribe.routes import router as transcribe_router
from apps.transcribe.subtitle_routes import router as subtitle_exports_router
from apps.transcribe.subtitle_video_routes import router as subtitle_videos_router
from apps.videogen.routes import router as videogen_router
from apps.voicemorph.routes import router as voicemorph_router
from apps.webpage.routes import router as webpage_router
from apps.websearch.routes import router as websearch_router
from apps.youtube.routes import router as youtube_router
from utils import content_cache, webhook_outbox
from utils.billing import attempts, refunds
from utils.free_fallback.worker import run_free_fallback_worker
from utils.interrupted import fail_interrupted_tasks
from utils.lifecycle import track_lifespan
from utils.prom import CONTENT_TYPE, REGISTRY
from utils.secret_scrub import install_log_scrubbing
from utils.sentry_setup import init_sentry
from utils.tracing import install_tracing

from . import config

_settings = config.get_settings()
# Before create_app: the integrations must patch Starlette before the app is built.
init_sentry(_settings)


async def preload_ocr_layout() -> None:
    """Start loading the OCR layout model in the background (never blocks)."""
    # Imported here: importing the OCR pipeline at module level creates its
    # loggers before logging is configured, and the configuration disables them.
    from apps.ocr.document_intelligence.page_figures import preload_layout

    await preload_layout()


async def run_background_workers() -> None:
    """Run the free-fallback, transcription queue and reconciler workers together."""
    await asyncio.gather(
        run_free_fallback_worker(),
        run_transcribe_queue_worker(),
        run_transcribe_reconciler(),
        run_after_finish_worker(),
        content_cache.run_reconciler(),
        webhook_outbox.run_worker(),
        refunds.run_worker(),
        quality_reports.run_worker(),
    )


app = app_factory.create_app(
    settings=_settings,
    origins=[],
    worker=run_background_workers,
    init_functions=[
        content_cache.init_indexes,
        webhook_outbox.init_indexes,
        refunds.init_indexes,
        attempts.init_indexes,
        live_timeline.init_indexes,
        resume_stuck_ocr_tasks,
        fail_interrupted_tasks,
        preload_ocr_layout,
    ],
)
install_tracing(app)
# Typed /convert 503s keep the library's JSON body and add Retry-After.
app.add_exception_handler(RetryableConversionError, retryable_conversion_error_handler)
# Credentials (presigned URLs, bot tokens, Authorization) out of every log line;
# Sentry events/breadcrumbs/spans are scrubbed by init_sentry's hooks.
install_log_scrubbing()  # after create_app configured logging

_cors_regex = os.getenv("CORS_ORIGIN_REGEX", r"https://getmirza\.ir").strip() or None
_cors_origins = _settings.cors_origins or ["http://localhost:8000"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_origin_regex=_cors_regex,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/metrics", include_in_schema=False)
async def metrics() -> Response:  # ruff: ignore[unused-async] - keep the existing ASGI metrics handler
    """Prometheus scrape target; reachable on the Docker network only."""
    return Response(REGISTRY.render(), media_type=CONTENT_TYPE)


server_router = APIRouter()

for router in [
    artifacts_router,
    backoffice_router,
    backoffice_problems_router,
    backoffice_journey_router,
    artifact_convert_router,
    billing_router,
    conversions_router,
    audio_exports_router,
    highlight_clips_router,
    subtitle_exports_router,
    subtitle_videos_router,
    dictation_router,
    quality_reports.router,
    estimates_router,
    gistjudge_router,
    prompts_router,
    promptic_router,
    chat_router,
    convert_router,
    imagination_router,
    insights_router,
    library_router,
    openai_router,
    ocr_router,
    texttospeech_router,
    # Before transcribe_router: /transcribes/realtime must win over /transcribes/{uid}.
    realtime_sessions_router,
    transcribe_router,
    trace_router,
    translate_router,
    videogen_router,
    voicemorph_router,
    webpage_router,
    websearch_router,
    youtube_router,
]:
    server_router.include_router(router)

app.include_router(server_router, prefix=config.Settings.base_path)

_openapi_schema = app.openapi()
_security_schemes = _openapi_schema.setdefault("components", {}).setdefault(
    "securitySchemes", {}
)
_security_schemes.update({
    "ApiKeyAuth": {"type": "apiKey", "in": "header", "name": "x-api-key"},
    "BearerAuth": {"type": "http", "scheme": "bearer", "bearerFormat": "JWT"},
    "MirzaEventsKey": {
        "type": "apiKey",
        "in": "header",
        "name": "X-Mirza-Events-Key",
    },
    "TranscriptionWebhookToken": {
        "type": "apiKey",
        "in": "query",
        "name": "token",
    },
})
_openapi_schema["security"] = [{"ApiKeyAuth": []}, {"BearerAuth": []}]

for _path in ("/api/ai/v1/health", "/api/ai/v1/ready", "/api/ai/v1/prompts/"):
    for _method in _openapi_schema["paths"].get(_path, {}):
        if _method in {"get", "post", "put", "patch", "delete"}:
            _openapi_schema["paths"][_path][_method]["security"] = []

_openapi_schema["paths"].get("/api/ai/v1/prompts/{prompt_name}/schema", {}).get(
    "get", {}
)["security"] = []
for _path in ("/api/ai/v1/insights/events", "/api/ai/v1/insights/operations"):
    for _method in _openapi_schema["paths"].get(_path, {}):
        if _method in {"get", "post", "put", "patch", "delete"}:
            _openapi_schema["paths"][_path][_method]["security"] = [
                {"MirzaEventsKey": []}
            ]
for _path in (
    "/api/ai/v1/transcribes/{uid}/webhook",
    "/api/ai/v1/transcribes/{uid}/webhook/{chunk_id}",
):
    _operation = _openapi_schema["paths"].get(_path, {}).get("post")
    if _operation is not None:
        _operation["security"] = [{"TranscriptionWebhookToken": []}]

_conversion_webhook = (
    _openapi_schema["paths"].get("/api/ai/v1/conversions/{uid}/webhook", {}).get("post")
)
if _conversion_webhook is not None:
    _conversion_webhook["security"] = []
app.openapi_schema = _openapi_schema

# Last: FastAPI merges router lifespans into lifespan_context on include_router.
track_lifespan(app)
