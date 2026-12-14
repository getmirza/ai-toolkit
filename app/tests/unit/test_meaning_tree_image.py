"""The meaning tree as a picture: parsing, layout and a real render."""

from __future__ import annotations

import io
import re

import pytest
from PIL import Image

from apps.ocr import meaning_tree_image as mti

FA = """- ایده‌ی اصلی متن
  - ایده‌ی بزرگ یک
    - نکته‌ی الف
    - نکته‌ی ب
  - ایده‌ی بزرگ دو
    - نکته‌ی ج
      - جزئیات با English word
"""

EN = """- Main idea
    - Big one
        - Point A
    - Big two
"""


def test_parse_reads_two_and_four_space_indent_and_tabs() -> None:
    fa = mti.parse_tree(FA)
    assert [n.text for n in fa] == ["ایده‌ی اصلی متن"]
    assert [c.text for c in fa[0].children] == ["ایده‌ی بزرگ یک", "ایده‌ی بزرگ دو"]
    assert fa[0].children[1].children[0].children[0].text.startswith("جزئیات")
    en = mti.parse_tree(EN)
    assert en[0].children[0].children[0].text == "Point A"
    tabbed = mti.parse_tree("- A\n\t- B\n\t\t- C\n")
    assert tabbed[0].children[0].children[0].text == "C"


def test_parse_ignores_headings_blank_lines_and_strips_emphasis() -> None:
    roots = mti.parse_tree("Meaning tree: x\n\n- **Main**\n  - `code` idea\n")
    assert roots[0].text == "Main"
    assert roots[0].children[0].text == "code idea"


def test_parse_keeps_several_roots() -> None:
    roots = mti.parse_tree("- One\n  - a\n- Two\n  - b\n")
    assert [r.text for r in roots] == ["One", "Two"]


def test_limit_cuts_size_and_depth_but_keeps_every_big_idea() -> None:
    lines = ["- root"]
    for i in range(10):
        lines.append(f"  - big {i}")
        for j in range(20):
            lines.append(f"    - leaf {i}-{j}")
    limited = mti._limit(mti.parse_tree("\n".join(lines)))
    assert mti.count_nodes(limited) <= mti.MAX_NODES
    assert len(limited[0].children) == 10
    deep = mti._limit(mti.parse_tree("- a\n  - b\n    - c\n      - d\n        - e\n"))
    assert mti.count_nodes(deep) == 4


def test_direction_follows_the_text() -> None:
    assert mti.is_rtl(mti.parse_tree(FA))
    assert not mti.is_rtl(mti.parse_tree(EN))
    assert 'dir="rtl"' in mti.build_html(mti.parse_tree(FA))
    assert 'dir="ltr"' in mti.build_html(mti.parse_tree(EN))


def test_html_escapes_text() -> None:
    html = mti.build_html(mti.parse_tree("- <b>x</b>\n  - a & b\n"))
    assert "<b>x</b>" not in html
    assert "&lt;b&gt;" in html and "a &amp; b" in html


def test_no_tree_gives_none() -> None:
    assert mti.render_png("") is None
    assert mti.render_png("just a sentence") is None
    assert mti.render_png("- only a root") is None


@pytest.mark.parametrize("text", [FA, EN])
def test_render_png_is_a_real_mind_map_picture(text: str) -> None:
    png = mti.render_png(text, title="عنوان")
    assert png is not None and png.startswith(b"\x89PNG")
    image = Image.open(io.BytesIO(png))
    assert 600 < image.width < 1600
    assert 200 < image.height < 4000
    # Not blank: a dark root, coloured branches and curves.
    colours = image.convert("RGB").getcolors(maxcolors=100000) or []
    assert len(colours) > 5


def _big_tree(big: int = 8, leaves: int = 5) -> str:
    lines = ["- Main idea of a long talk"]
    for i in range(big):
        lines.append(f"  - Big idea number {i} with some words")
        lines.extend(f"    - Supporting point {i}.{j} said in a few words" for j in range(leaves))
    return "\n".join(lines)


def test_a_big_tree_stays_a_sane_picture_and_has_curves() -> None:
    roots = mti._limit(mti.parse_tree(_big_tree()))
    html = mti.build_html(roots, title="t")
    assert html.count("<path ") == mti.count_nodes(roots) - 1  # one curve per link
    png = mti.render_png(_big_tree(), title="t")
    assert png is not None
    image = Image.open(io.BytesIO(png))
    # Telegram shrinks a photo to about 1280 px: keep it near that, not a strip.
    assert image.width < 2200
    assert image.height < image.width * 1.6


_BOX_RE = re.compile(
    r'class="n"[^>]*style="left:([\d.]+)px;top:([\d.]+)px;width:(\d+)px;height:(\d+)px;'
)


@pytest.mark.parametrize("text", [FA, EN, _big_tree(), _big_tree(big=6, leaves=3)])
def test_boxes_never_overlap_and_stay_on_the_canvas(text: str) -> None:
    roots = mti._limit(mti.parse_tree(text))
    html = mti.build_html(roots, title="t")
    boxes = [tuple(float(v) for v in m) for m in _BOX_RE.findall(html)]
    assert len(boxes) == mti.count_nodes(roots)
    size = re.search(r"size: (\d+)px (\d+)px", html)
    assert size is not None
    canvas_w, canvas_h = int(size.group(1)), int(size.group(2))
    for x, y, w, h in boxes:
        assert x >= 0 and y >= 0 and x + w <= canvas_w and y + h <= canvas_h
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            apart = (
                a[0] + a[2] <= b[0] or b[0] + b[2] <= a[0] or a[1] + a[3] <= b[1] or b[1] + b[3] <= a[1]
            )
            assert apart, (a, b)


def test_a_big_tree_spreads_to_both_sides_of_the_root() -> None:
    html = mti.build_html(mti.parse_tree(_big_tree()))
    xs = [float(m[0]) for m in _BOX_RE.findall(html)]
    root_x = xs[0]
    assert min(xs) < root_x < max(xs)


def test_a_small_tree_stays_on_one_side() -> None:
    en = mti.build_html(mti.parse_tree(EN))
    fa = mti.build_html(mti.parse_tree(FA))
    en_x = [float(m[0]) for m in _BOX_RE.findall(en)]
    fa_x = [float(m[0]) for m in _BOX_RE.findall(fa)]
    assert en_x[0] == min(en_x)  # Latin: root at the left edge, tree grows right
    assert fa_x[0] == max(fa_x)  # Persian: root at the right edge, tree grows left


def test_the_cut_is_fair_to_every_big_idea() -> None:
    limited = mti._limit(mti.parse_tree(_big_tree(big=12, leaves=20)))
    assert mti.count_nodes(limited) <= mti.MAX_NODES
    sizes = [len(branch.children) for branch in limited[0].children]
    assert len(sizes) == 12 and min(sizes) >= 1
    assert max(sizes) - min(sizes) <= 1


def test_every_line_follows_the_tree_direction_not_its_first_letter() -> None:
    # A Persian line that starts with a Latin name must stay right-to-left.
    html = mti.build_html(mti.parse_tree("- ایده‌ی اصلی\n  - GPT-4 مدل تازه\n    - جزئیات\n"))
    assert 'dir="auto"' not in html
    assert html.count('dir="rtl"') >= 4


def test_lone_star_and_underscore_are_text_and_pairs_are_emphasis() -> None:
    roots = mti.parse_tree("- snake_case and 2*3\n  - **bold** and `code`\n")
    assert roots[0].text == "snake_case and 2*3"
    assert roots[0].children[0].text == "bold and code"


def test_a_huge_line_is_cut() -> None:
    roots = mti.parse_tree("- root\n  - " + "x" * 5000 + "\n")
    assert len(roots[0].children[0].text) <= mti.MAX_TEXT_CHARS


def test_a_long_unbreakable_word_wraps_inside_its_box() -> None:
    html = mti.build_html(mti.parse_tree("- root\n  - Internationalization\n"))
    assert "overflow-wrap: anywhere" in html
    assert mti._line_count("Internationalization", 1) >= 2


def test_capitals_are_not_undercounted() -> None:
    assert mti._line_count("NASA GPT-4 API ROADMAP 2026", 2) >= 2


def test_roots_and_title_are_capped() -> None:
    many = "\n".join(f"- root {i}\n  - child" for i in range(10))
    assert len(mti._limit(mti.parse_tree(many))) == mti.MAX_ROOTS
    html = mti.build_html(mti.parse_tree("- r\n  - c\n"), title="x" * 500)
    assert "x" * (mti.MAX_TITLE_CHARS + 1) not in html


def test_a_picture_messengers_would_refuse_is_not_made() -> None:
    # One big idea with 89 long points is a very tall strip: no picture, text fallback.
    lines = ["- r", "  - big"] + [f"    - {'word ' * 24}{i}" for i in range(89)]
    png = mti.render_png("\n".join(lines))
    if png is not None:
        image = Image.open(io.BytesIO(png))
        assert sum(image.size) <= 10000
        assert max(image.size) <= 20 * min(image.size)


def test_pdf_is_one_vector_page_with_the_same_tree() -> None:
    pdf = mti.render_pdf(EN, title="Title")
    assert pdf is not None and pdf.startswith(b"%PDF")
    import pymupdf

    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        assert doc.page_count == 1
        assert "main" in doc[0].get_text().lower() or "Main" in doc[0].get_text()


def test_pdf_has_no_tree_gives_none() -> None:
    assert mti.render_pdf("just a sentence") is None
    assert mti.render_pdf("- only a root") is None
