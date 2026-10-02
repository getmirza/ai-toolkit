# AI Toolkit

Backend سرویس هوش مصنوعی — FastAPI + MongoDB/Beanie. ماژول‌ها به صورت REST API در دسترس هستند، احراز هویت از طریق USSO انجام می‌شود.

## API Base

```
/api/ai/v1
```

## ماژول‌ها

### 🖼️ OCR / Document Intelligence
موتورهای OCR (انتخاب با `OCR_ENGINE` یا فیلد `ocr_engine` در درخواست؛ درخواست اولویت دارد):

| Engine | روش | توضیح |
|--------|-----|-------|
| `document_intelligence` (پیش‌فرض) | AST-based | Pipeline کامل: Loader → Layout → Element Processing → AST → Markdown + DOCX |
| `pipeline` | Layout Detection + VLM | تشخیص layout با PP-DocLayoutV2+V3 ensemble، dedup با IOU >40%، استخراج عنصر به عنصر |
| `paddleocr_vl_1_5` | PaddleOCR محلی | پردازش تصویر کامل روی CPU |
| `llm` | VLM تمام‌صفحه | ارسال کل صفحه به مدل بینایی |

**Document Intelligence Pipeline (در حال توسعه):**

```
Document Loader → Layout Detection (V2+V3)
→ Element Processing (text/table/formula/figure/chart/code)
→ Reading Order (RTL-aware columns)
→ Document AST → Markdown + DOCX (با OMML برای فرمول‌ها)
```

ویژگی‌ها:
- **مسیریابی سریع فارسی‌محور (اختیاری)**: با `OCR_FAST_LANG_ENGINE`، ورودی‌های تک‌صفحهٔ بدون `ocr_engine` ابتدا با موتور سریع (مثلاً `llm@qwen3-vl`) پردازش می‌شوند؛ سهم خط فارسی/عربیِ خروجی در `provider_meta.script_routing` ثبت می‌شود و خطای پردازش به موتور پیش‌فرض برمی‌گردد.
- **تشخیص dual-model** با PP-DocLayoutV2 و V3 هم‌زمان، ادغام با IOU dedup
- **Font Detection** خودکار از PDF → B Nazanin (فارسی) / Calibri (انگلیسی)
- **خروجی DOCX واقعی** با OMML برای فرمول‌ها، Table Grid برای جداول، Header/Footer
- **Asset Manager** برای تصاویر

پالایش اختیاری پس از تشخیص متن فقط برای موتور هوشمندی سند فعال است؛ پیش‌فرض خاموش است و هزینهٔ هر صفحه را تغییر نمی‌دهد. مقدار درخواست بر تنظیم محیطی اولویت دارد:

- `OCR_REFINE`
- `ocr_refine`

### 🎤 Transcribe
تبدیل صوت به متن با Soniox API. پشتیبانی از chunking خودکار برای فایل‌های طولانی.
وبهوک‌های Soniox با `SONIOX_WEBHOOK_SECRET` امضا می‌شوند.
پخش زندهٔ صوت نیز از طریق WebSocket در `WS /api/ai/v1/transcribes/realtime` پشتیبانی می‌شود.

### 📺 YouTube
استخراج زیرنویس و transcript.

### 💬 Chat
Session/Thread/Message با history و SSE streaming.

### 🤖 Promptic
اجرای قالب‌های YAML+Jinja2 با مدل‌های LLM مختلف.

### 🔄 Translate
ترجمه متون از طریق Promptic.

### 🔗 OpenAI Compat (سطح زنده)
پروکسی سازگار با OpenAI در `/openai/v1`:

| Endpoint | توضیح |
|----------|--------|
| `GET /openai/v1/models` | لیست مدل‌ها |
| `POST /openai/v1/chat/completions` | چت (stream و non-stream با metering) |
| `POST /openai/v1/audio/speech` | TTS از طریق upstream سازگار با OpenAI |
| `POST /openai/v1/audio/transcriptions` | رونویسی sync با Soniox |

ماژول `language/completion` همان منطق مشترک را reuse می‌کند و مسیر canonical همین `/openai/v1` است.

### 📈 Mirza Insights (داخلی)

`POST /insights/events` یک event stream append-only برای jobهای Mirza است و
`GET /insights/operations` گزارش کنترل‌رومِ پنجرهٔ زمانی را برمی‌گرداند. این
API فقط با `MIRZA_EVENTS_API_KEY` فعال است. eventها فقط metadata عملیاتی دارند؛
prompt، transcript و فایل کاربر در آن ذخیره نمی‌شود. برای control room داخلی،
snapshot شمارهٔ تلفنِ verified، Telegram ID (اگر کانال Telegram باشد) و نام
workspace هم ثبت می‌شود؛ این API داخلی است و نباید public شود.

## شروع سریع

```bash
cp sample.env .env   # تنظیم کلیدها
docker compose up -d --build
```

## Development

```bash
cd app
uv sync
uv run ruff check .
uv run mypy .
uv run pytest
```

## Environment Variables

| متغیر | پیش‌فرض | توضیح |
|-------|---------|-------|
| `OCR_ENGINE` | `document_intelligence` | موتور پیش‌فرض OCR (`pipeline` یا `document_intelligence` و…) |
| `OCR_VLM_MODEL` | `qwen/qwen3-vl-235b-a22b-instruct` | مدل VLM برای OCR |
| `OCR_FAST_LANG_ENGINE` | — (خاموش) | مسیریابی سریع فارسی‌محور برای ورودی تک‌صفحه‌ای بدون `ocr_engine` (مثل ربات). قالب `llm:<model>` یا فقط `<model>`. سهم فارسی/عربیِ خروجی OCR در `provider_meta.script_routing` ثبت می‌شود؛ خطا → موتور پیش‌فرض |
| `OCR_PIPELINE_DPI` | `300` | رزولوشن صفحات PDF |
| `DEFAULT_MODEL` | `openai/gpt-5.6-luna` | مدل پیش‌فرض Chat |
| `DEFAULT_TTS_MODEL` | `google/gemini-3.1-flash-tts-preview` | مدل TTS برای `/openai/v1/audio/speech` |
| `OPENAI_COMPAT_MODELS` | — | لیست مدل‌های اضافه برای `/openai/v1/models` (با کاما) |
| `OPENAI_API_KEY` | — | کلید API برای upstream سازگار با OpenAI |
| `OPENAI_BASE_URL` | `https://omni.uln.me/v1` | آدرس پایهٔ upstream سازگار با OpenAI |
| `SONIOX_API_KEY` | — | کلید Soniox برای transcribe |
| `SONIOX_WEBHOOK_SECRET` | — | امضای HMAC وب‌هوک Soniox (الزامی برای callback) |
| `MIRZA_EVENTS_API_KEY` | — | کلید داخلی ثبت و خواندن رویدادهای Mirza؛ بدون آن Insights بسته می‌ماند |
