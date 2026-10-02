# OCR Benchmark

Reproducible engine/quality/cost comparison for the OCR engines in
``apps/ocr`` over a fixed Persian + English corpus.

## Corpus

Fixed, versioned under ``corpus/``:

- Synthetic items generated deterministically from ``corpus_content.py``
  (Persian/English digital-text, degraded-scan, table-heavy, multi-column,
  complex-layout pages). Ground truth is exact by construction: the same
  block data renders the PDF and the reference text/markdown.
- One real user document (``real-psych-pages``, Media uid
  ``01a0eda0-3d8b-7f10-bf53-a23c10f7457c``): 6 digital-text pages with
  ground truth from the pymupdf text layer and 3 scanned pages. Its raw
  PDF lives in the gitignored ``corpus/.cache/`` and is checksummed in
  ``MANIFEST.json``.

``MANIFEST.json`` pins page file hashes; ``ground_truth.json`` holds the
reference text/markdown for every synthetic page.

## Engines and options

Adapters in ``engines.py`` wrap the production engines:

| option | production engine | notes |
|---|---|---|
| ``di@<model>`` | ``document_intelligence`` | layout + per-element VLM |
| ``pipeline@<model>`` | ``pipeline`` | layout + per-element VLM |
| ``llm@<model>`` | ``llm`` | full-page VLM + enhancement |
| ``paddleocr_vl_1_5`` | ``paddleocr_vl_1_5`` | local, production extraction path |
| ``paddle_markdown_projection`` | — | local, post-fix extraction projection |

Every provider call goes through ``UsageRecorder`` which adds
``usage: {include: true}`` so the OpenRouter response carries real token
counts and cost; per-call latency is recorded. Local engines report zero
provider cost.

## Running

From ``app/`` inside the service image (PaddleX/Paddle deps installed):

```bash
# rebuild the committed synthetic corpus (deterministic)
python -m apps.ocr.benchmarks.make_corpus

# full comparison (VLM options; real Media item included)
python -m apps.ocr.benchmarks.runner \
  --options "di@google/gemini-3.1-flash-lite,pipeline@google/gemini-3.1-flash-lite,llm@google/gemini-3.1-flash-lite,llm@google/gemini-3.5-flash-lite,llm@google/gemini-3.8-flash,llm@qwen/qwen3-vl-235b-a22b-instruct,llm@qwen/qwen3-vl-30b-a3b-instruct" \
  --tag main-run

# local engine subset (slow on CPU; keep the page set small)
python -m apps.ocr.benchmarks.runner \
  --options "paddle_markdown_projection" \
  --tag paddle-run \
  --items fa-digital-medical,fa-scan-clinic,fa-table-invoice,en-digital-report,en-multicol-paper,fa-multicol-news

# fetch/checksum the real Media item (needs MEDIA_BASE_URL + MEDIA_API_KEY)
python -c "from apps.ocr.benchmarks.corpus import register_real_pdf_fetch; register_real_pdf_fetch()"
```

Environment: ``OPENAI_API_KEY``/``OPENAI_BASE_URL`` for the provider,
``MEDIA_*`` for the real item. Results accumulate in
``results/<tag>/run.jsonl``; ``summary.json``/``summary.csv`` are rebuilt
after each option completes.

## Metrics

Per page (``metrics.py``):

- ``cer_raw``/``cer_norm``, ``wer_raw``/``wer_norm`` — raw and normalized
  (Arabic→Persian letter folding, digit unification, diacritics/ZWNJ strip,
  whitespace collapse)
- ``cer_by_script_norm`` — CER restricted to fa / latin / digit character
  subsequences, so Persian errors cannot hide behind Latin accuracy
- ``structure`` — heading/table/list/image counts and preservation scores
  against the reference markdown

Per option (``summary.csv``): means over pages plus per-page time, call
count, token usage, and cost (response-reported and estimated).
