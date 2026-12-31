"""FastAPI server configuration."""

import dataclasses
import json
import os
from pathlib import Path
from typing import ClassVar, cast

import dotenv
from fastapi_mongo_base.core import config

dotenv.load_dotenv()


def parse_model_pairs(raw: str) -> dict[str, str]:
    """Parse ``"name=model,..."`` into a dict, skipping malformed entries."""
    pairs: dict[str, str] = {}
    for item in raw.split(","):
        name, _, model = item.partition("=")
        if name.strip() and model.strip():
            pairs[name.strip()] = model.strip()
    return pairs


def parse_url_list(raw: str | None, single: str | None) -> list[str]:
    """
    Return the comma-separated URLs in ``raw``, else ``[single]``, else [].

    Trailing slashes and blank entries are dropped.
    """
    urls = [url.strip().rstrip("/") for url in (raw or "").split(",")]
    urls = [url for url in urls if url]
    if not urls and single and single.strip():
        urls = [single.strip().rstrip("/")]
    return urls


@dataclasses.dataclass
class Settings(config.Settings):
    """Server config settings."""

    project_name: str = os.getenv("PROJECT_NAME", "pishrun ai")
    root_url: str = os.getenv("ROOT_URL", "getmirza.ir")
    base_dir: Path = Path(__file__).resolve().parent.parent
    prompts_dir: ClassVar[Path] = (
        Path(__file__).resolve().parent.parent
        / "apps"
        / "language"
        / "promptic"
        / "prompts"
    )
    base_path: str = "/api/ai/v1"
    storage_path: str = os.getenv("STORAGE_PATH", str(base_dir / "storage"))

    coverage_dir: Path = base_dir / "htmlcov"
    currency: str = "IRR"
    # Sentry is initialised by utils.sentry_setup.init_sentry (server process
    # only, release from the code, scrubbing). No DSN here keeps the
    # fastapi-mongo-base setup_sentry, which create_app calls, switched off.
    sentry_dsn: str | None = None

    finance_api_key: str | None = os.getenv("FINANCE_API_KEY")
    finance_base_url: str | None = os.getenv("FINANCE_BASE_URL")
    # Read-only directory of bench runs (hub benchmarks/); unset = no runs listed.
    backoffice_bench_dir: str | None = os.getenv("BACKOFFICE_BENCH_DIR")
    # Blind listening runs: <dir>/<run_id>/listening_form.csv + <sample_id>.mp3.
    # Unset = the listening pages are off. Never holds an engine key file.
    backoffice_listening_dir: str | None = os.getenv("BACKOFFICE_LISTENING_DIR")
    # The one tenant the back-office may read. Unset = fail closed (no access).
    backoffice_tenant_id: str | None = os.getenv("BACKOFFICE_TENANT_ID")
    # Error tracker (GlitchTip) read by the back-office problems page. The page
    # shows only failed tasks while the token is unset.
    glitchtip_api_url: str = os.getenv(
        "GLITCHTIP_API_URL", "https://sentry.uln.me/api/0"
    )
    glitchtip_api_token: str | None = os.getenv("GLITCHTIP_API_TOKEN")
    glitchtip_org: str = os.getenv("GLITCHTIP_ORG", "mahdi")
    media_api_key: str | None = os.getenv("MEDIA_API_KEY")
    media_base_url: str | None = os.getenv("MEDIA_BASE_URL")
    # Client-facing Media base; MEDIA_BASE_URL stays for server-to-server calls.
    media_public_base_url: str = os.getenv(
        "MEDIA_PUBLIC_BASE_URL", "https://getmirza.ir/api/media/v1/"
    )
    cobalt_api_url: str = os.getenv("COBALT_API_URL", "")
    # Shared secret for internal event producers (mirza-bot and support-bot).
    # Leave unset to keep the Insights API closed rather than accepting events
    # anonymously in a partially configured deployment.
    mirza_events_api_key: str | None = os.getenv("MIRZA_EVENTS_API_KEY")
    # Back-office judges for the gist comparison tool (comma-separated USSO user
    # ids). Admins on the AI service (admin:ai/*) are always allowed.
    gist_judge_user_ids: ClassVar[list[str]] = [
        uid.strip()
        for uid in os.getenv("GIST_JUDGE_USER_IDS", "").split(",")
        if uid.strip()
    ]

    youtube_transcript_api_key: str | None = os.getenv("YOUTUBE_TRANSCRIPT_API_KEY")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "https://omni.uln.me/v1")
    openai_direct_api_key: str | None = os.getenv("OPENAI_DIRECT_API_KEY")
    openrouter_api_key: str | None = os.getenv("OPENROUTER_API_KEY")
    openrouter_base_url: str = os.getenv(
        "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
    )
    groq_api_key: str | None = os.getenv("GROQ_API_KEY")
    gemini_api_key: str | None = os.getenv("GEMINI_API_KEY") or os.getenv(
        "GEMINI_PROJECT_KEY"
    )
    gemini_image_models: str = os.getenv("GEMINI_IMAGE_MODELS", "")
    elevenlabs_api_key: str | None = os.getenv("ELEVENLABS_API_KEY")
    speechmatics_api_key: str | None = os.getenv("SPEECHMATICS_API_KEY")
    speechmatics_base_url: str = os.getenv(
        "SPEECHMATICS_BASE_URL", "https://asr.api.speechmatics.com/v2"
    )
    # Direct providers for prompt chains (direct:<provider>/<model>), used
    # when Omniroute is down (utils/integrations/direct_providers.py).
    cerebras_api_key: str | None = os.getenv("CEREBRAS_API_KEY")
    mistral_api_key: str | None = os.getenv("MISTRAL_API_KEY")
    deepseek_api_key: str | None = os.getenv("DEEPSEEK_API_KEY")
    # After Omniroute stopped answering, new prompt chains start at their
    # direct entries for this many seconds; then Omniroute is probed again.
    router_breaker_cooldown_s: float = float(
        os.getenv("ROUTER_BREAKER_COOLDOWN_S", "60")
    )
    xai_api_key: str | None = os.getenv("XAI_API_KEY")
    xai_base_url: str = os.getenv("XAI_BASE_URL", "https://api.x.ai/v1")
    default_model: str = os.getenv("DEFAULT_MODEL", "codex/gpt-6.1-sol")
    title_model: str = os.getenv("TITLE_MODEL", "codex/gpt-6.1-sol")
    soniox_api_key: str | None = os.getenv("SONIOX_API_KEY")
    soniox_webhook_secret: str | None = os.getenv("SONIOX_WEBHOOK_SECRET")
    soniox_ws_url: str = os.getenv(
        "SONIOX_WS_URL", "wss://stt-rt.soniox.com/transcribe-websocket"
    )
    # File (async) model. "stt-async-preview" was retired by Soniox and points
    # to an older model; v5 is current and was tested on Persian meetings
    # (docs/DIARIZATION_RESEARCH_2026-10.md). Set the env var to roll back.
    soniox_async_model: str = os.getenv("SONIOX_ASYNC_MODEL", "stt-async-v5")
    soniox_rt_model: str = os.getenv("SONIOX_RT_MODEL", "stt-rt-v5")
    soniox_rt_language_hints: ClassVar[list[str]] = json.loads(
        os.getenv("SONIOX_RT_LANGUAGE_HINTS", '["fa", "en"]')
    )
    soniox_rt_max_buffer_bytes: int = int(
        os.getenv("SONIOX_RT_MAX_BUFFER_BYTES", str(50 * 1024 * 1024))
    )
    # Realtime STT breaker, latency rule. Mode off | shadow | enforce: shadow
    # only logs and counts sessions whose real stream backlog would trip it.
    stt_breaker_latency_mode: str = os.getenv("STT_BREAKER_LATENCY_MODE", "shadow")
    stt_breaker_lag_threshold_ms: float = float(
        os.getenv("STT_BREAKER_LAG_THRESHOLD_MS", "2500")
    )
    stt_breaker_lag_sustain_seconds: float = float(
        os.getenv("STT_BREAKER_LAG_SUSTAIN_SECONDS", "5")
    )
    stt_breaker_lag_min_sessions: int = int(
        os.getenv("STT_BREAKER_LAG_MIN_SESSIONS", "2")
    )
    openai_compat_models: str = os.getenv("OPENAI_COMPAT_MODELS", "")
    openai_compat_replicate_image_models: str = os.getenv(
        "OPENAI_COMPAT_REPLICATE_IMAGE_MODELS", ""
    )
    openai_compat_fal_image_models: str = os.getenv(
        "OPENAI_COMPAT_FAL_IMAGE_MODELS", ""
    )
    openai_stream_max_bytes: int = int(
        os.getenv("OPENAI_STREAM_MAX_BYTES", str(8 * 1024 * 1024))
    )
    default_tts_model: str = os.getenv(
        "DEFAULT_TTS_MODEL", "google/gemini-3.1-flash-tts-preview"
    )

    exa_api_key: str | None = os.getenv("EXA_API_KEY")
    replicate_api_key: str | None = os.getenv("REPLICATE_API_KEY")
    fal_api_key: str | None = os.getenv("FAL_API_KEY")

    # Keyboard quality telemetry (POST /dictation/quality). Off by default: the
    # endpoint answers 204 and drops the batch. Rybbit forwarding needs all three.
    quality_telemetry_enabled: bool = (
        os.getenv("QUALITY_TELEMETRY_ENABLED", "false").lower() == "true"
    )
    rybbit_url: str | None = os.getenv("RYBBIT_URL")
    rybbit_api_key: str | None = os.getenv("RYBBIT_API_KEY")
    rybbit_quality_site_id: str | None = os.getenv("RYBBIT_QUALITY_SITE_ID")

    # Persian-first routing (MIR-60): pipeline is broken for Persian output
    # (CER ~0.55 in the MIR-42 benchmark), so the in-code default is the AST
    # pipeline; deployments wanting another engine set OCR_ENGINE explicitly.
    ocr_engine: str = os.getenv("OCR_ENGINE", "document_intelligence")
    ocr_pipeline_dpi: int = int(os.getenv("OCR_PIPELINE_DPI", "300"))
    ocr_pipeline_enable_layout: bool = (
        os.getenv("OCR_PIPELINE_ENABLE_LAYOUT", "true").lower() == "true"
    )
    ocr_pipeline_enable_preprocessing: bool = (
        os.getenv("OCR_PIPELINE_ENABLE_PREPROCESSING", "true").lower() == "true"
    )
    ocr_vlm_model: str = os.getenv("OCR_VLM_MODEL", "qwen/qwen3-vl-235b-a22b-instruct")
    # MIR-60 Persian-first fast routing: when set (e.g.
    # "llm:qwen/qwen3-vl-235b-a22b-instruct"), single-page inputs with an
    # unspecified request engine run this engine first;
    # the Persian/Arabic share of the fast OCR output is recorded in provider_meta.
    # Unset disables routing entirely (legacy behavior; rollback = unset env).
    ocr_fast_lang_engine: str | None = os.getenv("OCR_FAST_LANG_ENGINE")
    ocr_refine: bool = os.getenv("OCR_REFINE", "false").lower() == "true"
    ocr_refine_briefing_max_chars: int = int(
        os.getenv("OCR_REFINE_BRIEFING_MAX_CHARS", "24000")
    )
    ocr_refine_chunk_max_chars: int = int(
        os.getenv("OCR_REFINE_CHUNK_MAX_CHARS", "12000")
    )
    ocr_layout_confidence_threshold: float = float(
        os.getenv("OCR_LAYOUT_CONFIDENCE_THRESHOLD", "0.5")
    )
    paddle_pipeline_name: str = os.getenv("PADDLE_PIPELINE_NAME", "PaddleOCR-VL-1.5")
    paddle_device: str = os.getenv("PADDLE_DEVICE", "cpu")

    ocr_di_crop_padding_ratio: float = float(
        os.getenv("OCR_DI_CROP_PADDING_RATIO", "0.10")
    )
    ocr_di_iou_threshold: float = float(os.getenv("OCR_DI_IOU_THRESHOLD", "0.40"))
    ocr_di_max_concurrent_vlm: int = int(os.getenv("OCR_DI_MAX_CONCURRENT_VLM", "5"))
    # Layout detection (PaddleX predictor) is not safe to call concurrently on
    # one shared model instance -- see LayoutDetector/DocumentIntelligencePipeline
    # for details -- so this bounds how many pages may be "in flight" at once
    # (each still serializes on layout detection via a lock, but their VLM/HTTP
    # element-extraction step overlaps), not raw parallel inference.
    # OCR files processed at the same time across the whole service; the rest
    # wait in order. 2026-11-08: 25 files at once, then two restarts lost 22.
    # Tasks one user (else workspace) runs at once; a package can set its own
    # number (utils/task_limits.py). Free tier 1, paying user 3.
    user_max_parallel_free: int = int(os.getenv("USER_MAX_PARALLEL_FREE", "1"))
    user_max_parallel_paid: int = int(os.getenv("USER_MAX_PARALLEL_PAID", "3"))
    ocr_max_concurrent_tasks: int = int(os.getenv("OCR_MAX_CONCURRENT_TASKS", "5"))
    ocr_di_max_concurrent_pages: int = int(
        os.getenv("OCR_DI_MAX_CONCURRENT_PAGES", "4")
    )
    ocr_di_output_debug: bool = (
        os.getenv("OCR_DI_OUTPUT_DEBUG", "false").lower() == "true"
    )
    # "element" (default): layout detection, then one VLM call per element.
    # "page": one VLM call per page through OCR_PAGE_MODELS, no layout model
    # (apps/ocr/document_intelligence/page_reader.py). Rollback: unset.
    ocr_di_mode: str = os.getenv("OCR_DI_MODE", "element").strip().lower()
    # Page-mode model chain, primary first; entries as in per-prompt chains
    # (docs/per-prompt-model-chains.md), direct: entries skip Omniroute.
    ocr_page_models: ClassVar[list[str]] = [
        model.strip()
        for model in os.getenv(
            "OCR_PAGE_MODELS",
            "direct:gemini/gemini-3.1-flash-lite,direct:openai/gpt-6-luna",
        ).split(",")
        if model.strip()
    ]
    # Element mode: models tried after OCR_VLM_MODEL when it is rate limited or
    # down, in order. They must read images: each was probed with a real crop
    # (2026-11-14: gpt-6-luna read a Persian line; a model is added only
    # after such a probe). DeepSeek was removed 2026-11-29 (no account).
    ocr_element_fallback_models: ClassVar[list[str]] = [
        model.strip()
        for model in os.getenv(
            "OCR_ELEMENT_FALLBACK_MODELS",
            "codex/gpt-6-luna",
        ).split(",")
        if model.strip()
    ]
    # A page no cloud model could read is read by local PaddleOCR (plain text,
    # marked as lower quality, not charged) instead of being left empty.
    ocr_local_rescue: bool = os.getenv("OCR_LOCAL_RESCUE", "true").lower() not in {
        "0",
        "false",
        "no",
    }
    ocr_page_max_side: int = int(os.getenv("OCR_PAGE_MAX_SIDE", "2000"))
    # Page mode finds pictures with a layout model (PP-DocLayoutV4) and labels
    # them on the page image (document_intelligence/page_figures.py). A page
    # whose layout fails or passes the time limit is read without pictures.
    # Rollback: OCR_PAGE_FIGURES=false (plain prompt, no pictures).
    ocr_page_figures: bool = os.getenv("OCR_PAGE_FIGURES", "true").lower() == "true"
    ocr_page_layout_timeout_s: float = float(
        os.getenv("OCR_PAGE_LAYOUT_TIMEOUT_S", "20")
    )
    # Pages laid out side by side (one model, ~350 MB, per worker), CPU threads
    # per model, and the longest side of the copy the model reads.
    ocr_page_layout_workers: int = int(os.getenv("OCR_PAGE_LAYOUT_WORKERS", "2"))
    ocr_page_layout_threads: int = int(os.getenv("OCR_PAGE_LAYOUT_THREADS", "4"))
    ocr_page_layout_max_side: int = int(
        os.getenv("OCR_PAGE_LAYOUT_MAX_SIDE", "1600")
    )
    # A scanned page that would wait longer than this for the layout model is
    # read without pictures at once (digital PDF pages take pictures from the
    # PDF and never wait).
    ocr_page_layout_max_wait_s: float = float(
        os.getenv("OCR_PAGE_LAYOUT_MAX_WAIT_S", "8")
    )
    # A PDF whose every page holds real text (made by Word or LibreOffice) is
    # rebuilt from its own text, fonts and lines, with no OCR: exact numbers
    # and the real fonts (document_intelligence/native). Owner, 2026-10-30.
    # Rollback: OCR_NATIVE=false (every PDF goes the element way again).
    ocr_native: bool = os.getenv("OCR_NATIVE", "true").lower() == "true"

    # Free / grace tier fallback (docs/free-fallback.md, SPEC_FREE_FALLBACK).
    # Off by default; rollback = unset FREE_FALLBACK_ENABLED. A capability
    # only falls back when its free engine is also configured.
    free_fallback_enabled: bool = (
        os.getenv("FREE_FALLBACK_ENABLED", "false").lower() == "true"
    )
    free_fallback_capabilities: str = os.getenv(
        "FREE_FALLBACK_CAPABILITIES", "chat,tts,stt,ocr,text"
    )
    # Free jobs (TTS/STT/OCR) share this many server-wide slots; clamped to 1..5.
    free_fallback_max_workers: int = int(os.getenv("FREE_FALLBACK_MAX_WORKERS", "5"))
    # Local speech engine (stt-shenava): jobs it runs at once (its STT_WORKERS),
    # and how many of them queued jobs must leave free for fast work (paid
    # economy, the standard-tier backup). See policy.queued_stt_slots.
    local_stt_capacity: int = int(os.getenv("LOCAL_STT_CAPACITY", "3"))
    local_stt_reserved_fast: int = int(os.getenv("LOCAL_STT_RESERVED_FAST", "1"))
    # Warning thresholds (log only, never reject): shared queue depth, and
    # tasks of one workspace (or user) waiting behind its active task.
    free_fallback_queue_depth_warn: int = int(
        os.getenv("FREE_FALLBACK_QUEUE_DEPTH_WARN", "20")
    )
    free_fallback_scope_backlog_warn: int = int(
        os.getenv("FREE_FALLBACK_SCOPE_BACKLOG_WARN", "10")
    )
    free_fallback_job_timeout_seconds: float = float(
        os.getenv("FREE_FALLBACK_JOB_TIMEOUT_SECONDS", "900")
    )
    # A short voice Soniox has not finished after this long is also sent to
    # the Shenava sidecar; the first transcript wins (owner, 2026-10-29: a
    # 23 s voice waited 4 min 13 s on Soniox). 0 turns the hedge off.
    transcribe_hedge_after_seconds: float = float(
        os.getenv("TRANSCRIBE_HEDGE_AFTER_SECONDS", "60")
    )
    transcribe_hedge_max_audio_seconds: float = float(
        os.getenv("TRANSCRIBE_HEDGE_MAX_AUDIO_SECONDS", "120")
    )
    free_chat_model: str = os.getenv(
        "FREE_CHAT_MODEL", "codex/gpt-6-luna"
    )
    # Translation, notes and chat for users without credit: zero-priced models,
    # tried in order. Enabled by "text" in FREE_FALLBACK_CAPABILITIES.
    free_text_models: ClassVar[list[str]] = [
        model.strip()
        for model in os.getenv(
            "FREE_TEXT_MODELS", "auto/best-free,direct:openrouter/openrouter/free"
        ).split(",")
        if model.strip()
    ]
    # Platform credits empty (upstream HTTP 402): serve LLM calls with
    # free models and log platform_credits.exhausted at CRITICAL.
    # Independent of FREE_FALLBACK_ENABLED. Rollback: set to false.
    platform_credits_fallback_enabled: bool = (
        os.getenv("PLATFORM_CREDITS_FALLBACK_ENABLED", "true").lower() == "true"
    )
    # Tried in order after FREE_CHAT_MODEL when it is rate-limited or down.
    # openrouter/free routes to any available free model.
    platform_credits_fallback_models: ClassVar[list[str]] = [
        model.strip()
        for model in os.getenv(
            "PLATFORM_CREDITS_FALLBACK_MODELS",
            "openrouter/free",
        ).split(",")
        if model.strip()
    ]
    # Overall deadline (seconds) of one call through a prompt's model chain,
    # all attempts included (docs/per-prompt-model-chains.md). Calls a user
    # waits on (dictation, streams, titles, single promptic runs) get the
    # first; background work (chunk parts, translate tasks, OCR refine) the
    # second.
    llm_chain_deadline_s: float = float(os.getenv("LLM_CHAIN_DEADLINE_S", "240"))
    # A model that answered 429 is skipped by model-list walks this long, then
    # asked again. The router's own "cooling down" lasts about a minute.
    llm_model_cooldown_s: float = float(os.getenv("LLM_MODEL_COOLDOWN_S", "60"))
    llm_chain_background_deadline_s: float = float(
        os.getenv("LLM_CHAIN_BACKGROUND_DEADLINE_S", "600")
    )
    # Once a chain switched to its direct entries (Omniroute down), they get
    # at least this many seconds, even if the hung Omniroute attempts spent
    # the budget above.
    llm_chain_direct_reserve_s: float = float(
        os.getenv("LLM_CHAIN_DIRECT_RESERVE_S", "90")
    )
    # Router combos used as fallbacks, with the model each one tries first
    # ("combo=model,..."). A combo is not used as the fallback of a call whose
    # failed model is its first step, since the router would call it again.
    llm_combo_first_steps: ClassVar[dict[str, str]] = parse_model_pairs(
        os.getenv("LLM_COMBO_FIRST_STEPS", "mirza-chat=codex/gpt-6.1-sol")
    )
    # Sidecar engines expose OpenAI-compatible audio endpoints so the
    # implementation behind them (Piper/Gooya, Shenava) stays swappable.
    free_tts_base_url: str | None = os.getenv("FREE_TTS_BASE_URL")
    free_tts_model: str = os.getenv("FREE_TTS_MODEL", "gooya-piper")
    free_tts_voice: str = os.getenv("FREE_TTS_VOICE", "gooya")
    # Local speech engine instances (stt-shenava, stt-shenava-2, ...): each job
    # goes to the least busy one (apps/transcribe/free_engine.py). Without
    # FREE_STT_BASE_URLS the single FREE_STT_BASE_URL is the only instance.
    # free_stt_base_url stays the "is it configured" switch: the first URL.
    free_stt_base_urls: ClassVar[list[str]] = parse_url_list(
        os.getenv("FREE_STT_BASE_URLS"), os.getenv("FREE_STT_BASE_URL")
    )
    free_stt_base_url: str | None = (
        free_stt_base_urls[0] if free_stt_base_urls else None
    )
    free_stt_model: str = os.getenv("FREE_STT_MODEL", "shenava-koochik-v1.0")
    # Our own speaker diarization sidecar (stt-diarizer, Nemotron-3). Unset
    # means speakers come from Soniox as before (apps/transcribe/diarizer.py).
    diarizer_base_url: str | None = os.getenv("DIARIZER_BASE_URL")
    # How long the background speaker job may take, as fixed seconds plus
    # seconds per second of audio; past that, the first guess stays. The text
    # never waits for it, so the limit is generous: it must cover waiting in
    # the sidecar's one-at-a-time queue behind other long files (2026-11-01:
    # four recordings lost their speakers at 60 s + 0.1 s/s).
    diarizer_wait_base_seconds: float = float(
        os.getenv("DIARIZER_WAIT_BASE_SECONDS", "900")
    )
    diarizer_wait_per_audio_second: float = float(
        os.getenv("DIARIZER_WAIT_PER_AUDIO_SECOND", "0.2")
    )

    minutes_price: float = float(os.getenv("MINUTES_PRICE", 1))
    # SOCKS tunnel to a server in Iran, for links unreachable from here.
    iran_proxy_url: str | None = os.getenv("IRAN_PROXY_URL") or None
    pricing: ClassVar[dict] = json.loads(os.getenv("AI_TOOLKIT_PRICING", "{}"))

    transcribe_enable_chunking: bool = (
        os.getenv("TRANSCRIBE_ENABLE_CHUNKING", "0") == "1"
    )
    transcribe_chunk_min_minutes: int = int(
        os.getenv("TRANSCRIBE_CHUNK_MIN_MINUTES", 5)
    )
    transcribe_chunk_max_minutes: int = int(
        os.getenv("TRANSCRIBE_CHUNK_MAX_MINUTES", 10)
    )
    transcribe_chunk_min_silence_ms: int = int(
        os.getenv("TRANSCRIBE_CHUNK_MIN_SILENCE_MS", 750)
    )
    transcribe_chunk_silence_threshold: int = int(
        os.getenv("TRANSCRIBE_CHUNK_SILENCE_THRESHOLD", -40)
    )
    transcribe_chunk_format: str = os.getenv("TRANSCRIBE_CHUNK_FORMAT", "wav")
    transcribe_max_parallel_requests: int = int(
        os.getenv("TRANSCRIBE_MAX_PARALLEL_REQUESTS", 3)
    )
    transcribe_poll_interval_seconds: float = float(
        os.getenv("TRANSCRIBE_POLL_INTERVAL_SECONDS", 5)
    )
    transcribe_chunking_fallback_single: bool = (
        os.getenv("TRANSCRIBE_CHUNKING_FALLBACK_SINGLE", "1") == "1"
    )
    # Redis priority queue in front of transcription submission. Off by default;
    # enable per environment after the staging check.
    # Auto جزوه for long audio. Off since 2026-10-17: users got Persian notes and
    # never saw the original transcript. To return personalised per user.
    transcribe_auto_structure_enabled: bool = (
        os.getenv("TRANSCRIBE_AUTO_STRUCTURE_ENABLED", "0") == "1"
    )
    # Section times in the notes (kill switch; on for everyone).
    transcribe_timed_notes_enabled: bool = (
        os.getenv("TRANSCRIBE_TIMED_NOTES_ENABLED", "1") == "1"
    )
    # Audio export for the "get audio" button; Telegram bots upload at most 50 MB.
    audio_export_max_bytes: int = int(
        os.getenv("AUDIO_EXPORT_MAX_BYTES", 40 * 1024 * 1024)
    )
    audio_export_per_hour: int = int(os.getenv("AUDIO_EXPORT_PER_HOUR", 10))
    audio_export_max_source_bytes: int = int(
        os.getenv("AUDIO_EXPORT_MAX_SOURCE_BYTES", 600 * 1024 * 1024)
    )
    # Highlight video (cut of a user's own video at its key moments): only for
    # the user ids listed (or "*"), at most N cuts per user per hour, and a
    # source video up to this long.
    highlight_clip_users: str = os.getenv("HIGHLIGHT_CLIP_USERS", "")
    # The whole cut (download, probe, ffmpeg) must end within this; the bot waits longer.
    highlight_clip_timeout_seconds: int = int(
        os.getenv("HIGHLIGHT_CLIP_TIMEOUT_SECONDS", 2400)
    )
    # The reel is sent by the bot's own client, which takes files up to 2 GB; a
    # little less, so the file always goes. Held at 500 MB until Media streams uploads (a
    # scheduled task of 2 Dec 2026 fixes Media; then raise this to 1800 MB).
    highlight_clip_max_bytes: int = int(
        os.getenv("HIGHLIGHT_CLIP_MAX_BYTES", 500 * 1024 * 1024)
    )
    highlight_clip_per_hour: int = int(os.getenv("HIGHLIGHT_CLIP_PER_HOUR", 6))
    highlight_clip_max_source_bytes: int = int(
        os.getenv("HIGHLIGHT_CLIP_MAX_SOURCE_BYTES", 1536 * 1024 * 1024)
    )
    highlight_clip_max_source_seconds: int = int(
        os.getenv("HIGHLIGHT_CLIP_MAX_SOURCE_SECONDS", 3 * 3600)
    )
    transcribe_queue_enabled: bool = os.getenv("TRANSCRIBE_QUEUE_ENABLED", "0") == "1"
    transcribe_queue_slots: int = int(os.getenv("TRANSCRIBE_QUEUE_SLOTS", 4))
    transcribe_queue_per_scope: int = int(os.getenv("TRANSCRIBE_QUEUE_PER_SCOPE", 2))
    # Batch lane: runs only while the fast lane is empty, on at most this many
    # slots (so interactive work always finds a free one); a batch job older
    # than the max wait competes as a fast job.
    transcribe_batch_slots: int = int(os.getenv("TRANSCRIBE_BATCH_SLOTS", 1))
    transcribe_batch_max_wait_seconds: int = int(
        os.getenv("TRANSCRIBE_BATCH_MAX_WAIT_SECONDS", 24 * 3600)
    )
    # Settle tasks whose Soniox webhook never arrived by polling the job instead.
    transcribe_reconcile_enabled: bool = (
        os.getenv("TRANSCRIBE_RECONCILE_ENABLED", "1") == "1"
    )
    transcribe_reconcile_interval_seconds: float = float(
        os.getenv("TRANSCRIBE_RECONCILE_INTERVAL_SECONDS", 60)
    )
    transcribe_reconcile_stale_seconds: int = int(
        os.getenv("TRANSCRIBE_RECONCILE_STALE_SECONDS", 180)
    )
    transcribe_reconcile_max_age_seconds: int = int(
        os.getenv("TRANSCRIBE_RECONCILE_MAX_AGE_SECONDS", 6 * 3600)
    )
    # A meeting's live text becomes its final text (apps/transcribe/compose.py):
    # "on" for every file task that asks for it, "off" for none but the users
    # listed in COMPOSE_USER_IDS. Old apps never ask, so they are not affected.
    compose_mode: str = os.getenv("COMPOSE_MODE", "off")
    compose_user_ids: ClassVar[list[str]] = [
        uid.strip()
        for uid in os.getenv("COMPOSE_USER_IDS", "").split(",")
        if uid.strip()
    ]
    # Above either limit the whole file is transcribed, as before.
    compose_max_uncovered_ratio: float = float(
        os.getenv("COMPOSE_MAX_UNCOVERED_RATIO", "0.25")
    )
    compose_max_gaps_per_hour: float = float(
        os.getenv("COMPOSE_MAX_GAPS_PER_HOUR", "30")
    )
    # How long a file task waits for the live links it names to be stored.
    compose_link_wait_seconds: float = float(
        os.getenv("COMPOSE_LINK_WAIT_SECONDS", "120")
    )
    # Free-tier question: a claim not routed within this many seconds goes back to
    # the question; a question nobody answered within the TTL is declined.
    free_choice_claim_timeout_seconds: int = int(
        os.getenv("FREE_CHOICE_CLAIM_TIMEOUT_SECONDS", 120)
    )
    free_choice_ttl_seconds: int = int(os.getenv("FREE_CHOICE_TTL_SECONDS", 6 * 3600))
    # Re-send failed customer webhooks of finished tasks (utils/webhook_outbox.py).
    webhook_retry_enabled: bool = os.getenv("WEBHOOK_RETRY_ENABLED", "1") == "1"
    webhook_retry_interval_seconds: float = float(
        os.getenv("WEBHOOK_RETRY_INTERVAL_SECONDS", 30)
    )
    # Give the coins back when a task fails (utils/billing/refunds.py).
    refund_failed_tasks_enabled: bool = (
        os.getenv("REFUND_FAILED_TASKS_ENABLED", "1") == "1"
    )
    refund_sweep_interval_seconds: float = float(
        os.getenv("REFUND_SWEEP_INTERVAL_SECONDS", 300)
    )

    @classmethod
    def get_log_config(
        cls,
        console_level: str = "INFO",
        log_format: str | None = None,
        **kwargs: object,
    ) -> dict[str, object]:
        """Return logging configuration dictionary."""
        # Use absolute path for log file
        log_file_path = cls.base_dir / "logs" / "app.log"
        # Ensure logs directory exists
        log_file_path.parent.mkdir(parents=True, exist_ok=True)

        # Parent passes "json" or "text", not a logging format string.
        resolved_format = log_format or getattr(cls, "log_format", "json")
        if resolved_format == "json":
            from fastapi_mongo_base.logging.formatters import JsonFormatter

            formatter: dict[str, object] = {"()": JsonFormatter}
        else:
            formatter = {
                "format": (
                    "[{levelname} {name} : {filename}:{lineno} : {asctime} "
                    "-> {funcName:10}] {message}"
                ),
                "style": "{",
            }
        log_config = {
            "formatters": {
                "standard": formatter,
            },
            "handlers": {
                "console": {
                    "class": "logging.StreamHandler",
                    "level": console_level,
                    "formatter": "standard",
                },
                "file": {
                    "class": "logging.FileHandler",
                    "level": "INFO",
                    "formatter": "standard",
                    "filename": str(log_file_path),
                },
            },
            "loggers": {
                "": {
                    "handlers": [
                        "console",
                        "file",
                    ],
                    "level": console_level,
                    "propagate": True,
                },
            },
            "version": 1,
        }
        return log_config


def get_settings() -> Settings:
    """Return the process-wide Settings singleton as a typed instance."""
    return cast(Settings, Settings())
