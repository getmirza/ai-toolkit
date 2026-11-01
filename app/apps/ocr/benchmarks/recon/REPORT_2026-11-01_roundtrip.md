# Round-trip layout check — 2026-11-01

Every method rebuilt the owner's real pages with the production model chain;
each Word output was printed to PDF (LibreOffice) and laid over the source
(`roundtrip.py`). 11 pages with a real text layer, 12 picture pages (scans,
photos, a slide cover, 4 manhwa pieces). Outputs: `word` the pipeline's own
Word, `layout` every element in a fixed box at its source position, `site`
Markdown → converter → Word (what users get today, except native mode which
delivers its own `word`).

## Text pages

| method | output | text found | in place | font | size | paragraphs | pictures | coins/page | s/page |
|---|---|---|---|---|---|---|---|---|---|
| native | word (delivered) | 97% | 19% | 77% | 87% | 75% | 5% | 0.01 | 4 |
| native | layout | 96% | 32% | 32% | 44% | 71% | 19% | 0.01 | 4 |
| native | site | 97% | 7% | 1% | 55% | 73% | 5% | 0.01 | 4 |
| page | site (delivered) | 95% | 9% | 1% | 56% | 74% | 0% | 0.15 | 8 |
| page | layout | 60% | 0% | 36% | 0% | 71% | 13% | 0.15 | 8 |
| element | site (delivered) | 92% | 4% | 1% | 56% | 70% | 7% | 0.44 | 82 |
| element | layout | 90% | 33% | 32% | 37% | 65% | 15% | 0.44 | 82 |

## Picture pages (where text sits: overlap of text areas)

| method | output | text area | pictures | coins/page | s/page |
|---|---|---|---|---|---|
| element | layout | 21% | 3% | 0.37 | 41 |
| element | site (delivered) | 10% | 1% | 0.37 | 41 |
| page | site | 10% | 6% | 0.12 | 6 |
| page / native | layout | 0% | 5% | 0.12 | 6 |
| comic | any | 0% | 2–6% | 0.06 | 3 |

## What it says

- Text is kept (92–97%); layout is not. No output keeps more than a third of
  the words in place; what users get today keeps 4–9%.
- Fonts survive only in native mode's own Word (77% family, 87% size);
  every converter output loses the font (1%).
- `layout` places some text but clips it: fixed boxes cut overflowing text
  (page mode layout: 60% of the text left) and page mode has no positions
  at all (0% in place).
- Picture pages: text lands where it was in at most a fifth of the area;
  comic mode puts all text under the picture (0%).

## Ceiling: perfect reading, how much layout survives (`ceiling.py`)

Word built from the source's own text layer (no model), 9 text pages, same
round trip. Free metric-compatible fonts (Liberation, Carlito, Caladea) were
added to the printer's user font folder; that moved the ceiling 83% -> 84%
and the native outputs not at all, so missing fonts are not today's loss.

| output | text found | in place | font | size | paragraphs |
|---|---|---|---|---|---|
| lines: a fixed box per source line, own font/size/side | 92% | 84% | 84% | 98% | 76% |
| blocks: a fixed box per source paragraph, Word wraps | 95% | 69% | 85% | 98% | 79% |
| native word (delivered today) | 97% | 18% | 77% | 87% | 75% |
| native layout (`docx_absolute`) | 96% | 31% | 31% | 44% | 71% |

- The loss is in the rebuild, not in the reading: with the same perfect
  input, our fixed-position renderer keeps 31% in place, a plain per-line
  rebuild 84%.
- `docx_absolute` differs from `blocks` in three ways, each visible in the
  table: font sizes fixed at 11/13/16 with a rough shrink (size 44%), one
  font for the whole file (font 31%), every paragraph right-aligned, English
  too (test-en 24% vs 79%).
- Line breaks matter: letting Word wrap a paragraph (`blocks`) costs 15
  points against keeping the source's lines (`lines`).
- What `lines` still misses: justified source lines (words spread to the
  edge; ours are not), a Nastaliq font the printer lacks (oit-text 56%), and
  matcher noise on repeated words and words stored in pieces.
- Found while building it: a paragraph per text box spills a full page onto
  the next ones (1 page -> 5) and takes the boxes along. All boxes of a page
  now share one paragraph. `docx_absolute` has the same pattern but did not
  spill on these pages.

## Checks on the check

- An identical file scores 100%, moved/resized/refonted text is caught
  (`tests/unit/test_ocr_roundtrip.py`).
- Line matching first undercounted wrapped and split lines (Word rebuild
  67% "found"); words now, and a source word stored in pieces ("ضو"+"ابط")
  counts inside the whole rebuilt word: 97%.
- Slides and glyph-font pages have unreadable text layers; they are judged
  as pictures, the same test production uses (`is_native_page`).
- Cost column: model calls recorded by the bench (1 coin = 1 cent).
