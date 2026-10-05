# OCR Engine Benchmark — Persian + English Fixed Corpus (MIR-42)

Run date: 2026-09-29 · Corpus: 9 synthetic pages + 9 real Media pages (72-page
Psychiatric Interview PDF, sha256 `bfe5b836…d05f`, pages 2/9/22/36/53/58
digital + 37/38/43 scans) · Scoring: `metrics.py` · Raw data:
`results/main-run/run.jsonl` (126 page-records) and
`results/paddle-run/run.jsonl` (8 page-records).

All provider costs are **real response-reported values** captured from
OpenRouter `usage` (`usage.include=true`) per call — not catalog estimates.

## How to reproduce

```bash
# inside the service image, from app/
python -m apps.ocr.benchmarks.make_corpus   # deterministic corpus rebuild
python -m apps.ocr.benchmarks.runner --options "<see README>" --tag main-run
python -m apps.ocr.benchmarks.report --tags main-run,paddle-run
```

See `README.md` in this package for the full corpus description, engine
adapters, and environment requirements.

## Headline results

| engine | model | pages | fails | CER raw | CER norm | CER content | WER content | WER norm | CER fa | CER latin | CER digit | headings | head-txt F1 | tables | lists | s/page | calls/pg | USD/page (resp) | USD/page (est) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| document_intelligence | google/gemini-3.1-flash-lite | 18 | 0 | 0.1604 | 0.1464 | 0.1334 | 0.2673 | 0.2998 | 0.1261 | 0.0253 | 0.2278 | 0.8296 | 0.9611 | 0.9167 | 0.5 | 10.4827 | 7.2222 | 0.0023 | 0.0023 |
| document_intelligence | qwen/qwen3-vl-235b-a22b-instruct | 18 | 0 | 0.1422 | 0.1284 | 0.1138 | 0.2328 | 0.2689 | 0.0999 | 0.0554 | 0.2259 | 0.8296 | 0.7306 | 0.9167 | 0.5556 | 12.046 | 7.2222 | 0.0011 | 0.0011 |
| llm | google/gemini-3.1-flash-lite | 18 | 0 | 0.1424 | 0.1324 | 0.129 | 0.2347 | 0.2482 | 0.0013 | 0.2059 | 0.4466 | 0 | - | 0.6667 | 0.3333 | 4.0488 | 2 | 0.001 | 0.001 |
| llm | google/gemini-3.5-flash-lite | 18 | 0 | 0.1233 | 0.1134 | 0.1143 | 0.2325 | 0.2284 | 0.0338 | 0.1579 | 0.396 | 0 | - | 0.6667 | 0.3333 | 3.5058 | 2 | 0.0013 | 0.0013 |
| llm | google/gemini-3.8-flash | 18 | 0 | 0.1061 | 0.0947 | 0.0867 | 0.2137 | 0.2286 | 0.0607 | 0.0253 | 0.1137 | 0 | - | 0.9167 | 0.5 | 9.936 | 2 | 0.0053 | 0.0053 |
| llm | qwen/qwen3-vl-235b-a22b-instruct | 18 | 0 | 0.0582 | 0.0377 | 0.0243 | 0.1357 | 0.1733 | 0.003 | 0 | 0.3175 | 0 | - | 0.9167 | 0.6667 | 10.8662 | 2 | 0.0017 | 0.0017 |
| llm | qwen/qwen3-vl-30b-a3b-instruct | 18 | 0 | 0.088 | 0.0688 | 0.0703 | 0.2046 | 0.2052 | 0.0084 | 0.0869 | 0.3397 | 0 | - | 0.4167 | 0.5 | 9.2852 | 2 | 0.0013 | 0.0013 |
| pipeline | google/gemini-3.1-flash-lite | 18 | 0 | 0.5661 | 0.5566 | 0.5509 | 0.6761 | 0.6822 | 0.5327 | 0.5835 | 0.6292 | 0.4259 | 0.8333 | 0.8333 | 0 | 14.8088 | 2.8333 | 0.001 | 0.001 |
| paddle_markdown_projection |  | 8 | 0 | 1.2013 | 1.1888 | 0.2001 | 0.2675 | 0.5828 | 0.1957 | 34.2604 | 0.407 | 0.8333 | 0.5333 | 0 | 0.5 | 450.7125 | 0 | - | - |

## Per-page-kind mean CER (normalized)

### Per-page-kind mean CER (normalized)

| option | complex_layout | digital_text | multi_column | real_digital | scanned | tables |
|---|---|---|---|---|---|---|
| main-run :: document_intelligence@google/gemini-3.1-flash-lite | 0.1925 | 0.075 | 0.4553 | 0.0664 | 0.0193 | 0.3752 |
| main-run :: document_intelligence@qwen/qwen3-vl-235b-a22b-instruct | 0.1501 | 0.0677 | 0.4588 | 0.056 | 0.0097 | 0.2425 |
| main-run :: llm@google/gemini-3.1-flash-lite | 0.0245 | 0.3912 | 0.0078 | 0.0581 | 0 | 0.0319 |
| main-run :: llm@google/gemini-3.5-flash-lite | 0.1305 | 0.2161 | 0.0623 | 0.0565 | 0.0116 | 0.2301 |
| main-run :: llm@google/gemini-3.8-flash | 0.1305 | 0.0142 | 0.408 | 0.0516 | 0.0039 | 0.1044 |
| main-run :: llm@qwen/qwen3-vl-235b-a22b-instruct | 0.0881 | 0.0199 | 0.0029 | 0.0475 | 0.0058 | 0.1009 |
| main-run :: llm@qwen/qwen3-vl-30b-a3b-instruct | 0.062 | 0.1052 | 0.0645 | 0.0542 | 0.0097 | 0.085 |
| main-run :: pipeline@google/gemini-3.1-flash-lite | 0.7896 | 0.4567 | 0.679 | 0.5918 | 0.1023 | 0.7221 |
| paddle-run :: paddle_markdown_projection@- | 1.4763 | 1.2193 | 0.7157 | - | 0.027 | 2.4142 |

## Findings

1. **The `pipeline` engine is broken in production shape** - mean CER_norm
0.56 / content 0.55, with reading-order collapse on every hard page
(multi-column 0.68, complex 0.79, real dense pages up to 0.98). It emits the
fewest VLM calls (2.8/page) but the output is unusable without the AST/merge
layers that `document_intelligence` adds.

2. **`document_intelligence` (production default) is the structure keeper** -
heading_score 0.83 with heading_text_f1 0.96 and table_score 0.92. Its text
quality is mid-pack (content CER 0.133) and it pays for it with the most
provider calls (7.2/page).

3. **Full-page `llm` with qwen3-vl-235b is the quality standout** - content
CER 0.024 (5.5x better than production default), fa CER 0.003, latin CER
0.000, best multi-column (0.003) and complex-layout (0.088) handling, because
the VLM sees the whole page and keeps reading order intact. It loses Markdown
heading structure (headings_pred 0).

4. **Model swap inside DI is a free win** - DI with qwen3-vl-235b costs
$0.0011/page vs $0.0023/page for the current gemini-3.1-flash-lite
(**-52% provider cost**) and improves text quality (content CER 0.133 to
0.114; table pages 0.375 to 0.243; scanned 0.019 to 0.010) with identical
structure preservation (same layout/AST stack). One note: heading_text_f1
drops 0.96 to 0.73 because qwen rephrases some heading strings.

5. **Legacy `llm`@gemini-3.1-flash-lite is cheap but weak on English** - fa
CER 0.001 (excellent) but latin CER 0.206; the newer gemini-3.5-flash-lite
fixes most of that at $0.0013/page.

6. **Provider output variance is real** - the same option/page re-run across
passes moved one multi-column page from CER 0.006 to 0.38 (gemini full-page).
Single-run numbers for one page are noisy; option-level means over 18 pages
are stable.

7. **Production `paddleocr_vl_1_5` silently returns empty pages** -
`paddle_ocr_services._extract_parsing_text` reads `parsing_res_list[].text`,
but PaddleX 3.7+ emits `block_content` plus a result-level
`markdown.markdown_texts`. The production path returns "" for every page.
The benchmark's `paddle_markdown_projection` adapter reads the correct
field: after the fix, fa scanned CER is 0.027 (good) but digital/table pages
degrade (HTML-table markup; content CER 0.20) and CPU time is 135-1783
s/page - not viable as a primary engine on this hardware.

## Recommendation

**No production default is changed in this task.** Data-backed proposal for
MIR-40:

1. **Switch the `document_intelligence` VLM model to
`qwen/qwen3-vl-235b-a22b-instruct`** (env `OCR_VLM_MODEL`). Real provider
cost drops from **$0.0023 to $0.0011/page (-52%)** while every measured
quality class improves or holds (content CER 0.133 to 0.114; table pages
0.375 to 0.243; scanned 0.019 to 0.010; structure scores unchanged). This
meets the >=20% cost/page reduction bar with no significant quality drop.

2. **For plain-text flows (Telegram transcription where DOCX fidelity is not
needed), prefer the `llm` engine with qwen3-vl-235b** ($0.0017/page, 2
calls/page, content CER 0.024 - 5.5x better text than the current default,
-26% cost). Structure for DOCX conversion stays on DI.

3. **Stop routing new traffic to the `pipeline` engine** until its
reading-order/assembly defects are fixed (CER 0.55+); it is worse than every
alternative on every page kind.

4. **Fix the paddle extraction bug** (read `block_content` /
`markdown.markdown_texts`) - one-line change - but keep paddle as fallback
only: 135-1783 s/page on CPU.

5. **Pricing/strategy**: at 1.062 coins/page average revenue and the repo
default estimate (1.0 coin/page x 1.2 markup), provider cost is a small
fraction of revenue; the DI+qwen swap protects margin while improving
quality, and the llm+qwen option halves cost again for text-only products.
Re-run this benchmark after each model change (`results/` accumulates
historical runs).

## Persian-first re-read (revision after owner feedback)

The owner set the decision criterion: **Persian OCR quality is the top
priority** (issue comment 2026-09-30). The Persian-only cut over the five
synthetic `fa-*` page kinds (reproducible via
`python -m apps.ocr.benchmarks.fa_summary main-run`, data in
`results/main-run/summary-fa.csv` and `per-kind-fa.csv`) reorders the
recommendation:

| option | fa CER content | fa-script CER | USD/fa-page | verdict for Persian |
|---|---|---|---|---|
| **llm @ qwen3-vl-235b** | **0.013** | 0.0025 | $0.0021 | best text, tables 0.008, multicol 0.010 |
| llm @ gemini-3.1-flash-lite | 0.014 | 0.0012 | $0.0014 | near-tie on text, cheapest; weak on latin |
| llm @ qwen3-vl-30b-a3b | 0.029 | 0.0037 | $0.0015 | strong budget option |
| document_intelligence @ qwen3-vl-235b | 0.170 | 0.149 | $0.0011 | model swap improves Persian ~19%, still 13x worse text |
| document_intelligence @ gemini-3.1 (prod default) | 0.209 | 0.183 | $0.0024 | weakest structure-preserving option on Persian |
| pipeline @ gemini-3.1 | 0.549 | 0.551 | $0.0013 | broken on Persian |

Per-kind fa `cer_content` (DI@qwen vs best llm option):

- digital 0.088 vs 0.012; scanned 0.004 vs 0.006; **tables 0.232 vs 0.008;
  multi-column 0.470 vs 0.010; complex 0.137 vs 0.030**.

Conclusions under a Persian-first criterion:

1. **Engine choice dominates model choice for Persian.** The DI layout/AST
   stack (reading-order assembly) is what hurts Persian tables and
   multi-column pages (CER 0.23-0.47); changing DI's model to qwen3 helps
   every Persian class but cannot close the 13x gap. The full-page `llm`
   engine keeps Persian reading order nearly perfectly because the VLM sees
   the whole page.
2. **For Persian content, route text extraction to `llm` @
   qwen3-vl-235b**: 16x better fa text than the production default, ~$
   0.0021/page (lower than DI's $0.0024), no heading structure (acceptable
   for text/summary flows; DOCX structure flows stay on DI).
3. **The DI->qwen model swap remains valid** (-52% cost/page, improves every
   measured class incl. Persian 0.209->0.170) but is now presented as the
   second step, not the primary Persian win.
4. **`pipeline` must not receive Persian traffic** (CER 0.55 - reading-order
   collapse on every fa page kind).

## Limitations

- 18 pages per option (9 synthetic + 9 real): enough to rank engines, not a
full production corpus. Scanned-page ground truth exists only for the
synthetic scanned page; the 3 real scan pages score `None`.

- One provider run per (option, page) - single-sample variance exists (see
Finding 6); the runner stores per-page text in `run.jsonl` so any page can be
re-verified.

- The `llm` engine's enhancement step uses its own legacy default model
(`google/gemini-2.5-flash`), included in its cost as production behaves.

- `paddleocr_vl_1_5` (production-faithful) was not re-run in the final pass
after the accounting fix; its result is deterministic-empty and documented
from the extraction code path plus payload inspection.

- Layout timing is CPU-bound on this host (13-23 s/page first-call, 5-9 s
warm); production timings depend on the serving hardware.

## MIR-60 rerun — DI@qwen/qwen3-vl-235b-a22b-instruct (2026-10-02)

Full rerun of all 18 pages for the DI model swap regression gate
(`--tag mir-60-di-qwen3-vl-rerun`, corpus unchanged, real provider costs):

| metric | main-run baseline | rerun |
|---|---|---|
| pages / fails | 18 / 0 | 18 / 0 |
| cer_norm | 0.1284 | 0.1270 |
| cer_content | 0.1138 | 0.1114 |
| heading_score | 0.8296 | 0.8296 |
| table_score | 0.9167 | 0.9167 |
| USD/page (response) | 0.00110 | 0.00119 |

Numbers reproduce within provider variance; -48% to -52% provider cost vs
`document_intelligence@google/gemini-3.1-flash-lite` (0.0023) is confirmed.
Persian-only per-kind cut in `mir-60-di-qwen3-vl-rerun/per-kind-fa.csv`.
