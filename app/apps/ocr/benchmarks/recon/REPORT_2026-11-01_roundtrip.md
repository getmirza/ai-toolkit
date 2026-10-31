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

## Checks on the check

- An identical file scores 100%, moved/resized/refonted text is caught
  (`tests/unit/test_ocr_roundtrip.py`).
- Line matching first undercounted wrapped and split lines (Word rebuild
  67% "found"); words now, and a source word stored in pieces ("ضو"+"ابط")
  counts inside the whole rebuilt word: 97%.
- Slides and glyph-font pages have unreadable text layers; they are judged
  as pictures, the same test production uses (`is_native_page`).
- Cost column: model calls recorded by the bench (1 coin = 1 cent).
