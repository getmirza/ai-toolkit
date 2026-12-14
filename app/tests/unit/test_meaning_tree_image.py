"""The meaning tree as a picture: parsing, layout and a real render."""

from __future__ import annotations

import io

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
def test_render_png_is_a_real_picture_of_the_right_width(text: str) -> None:
    png = mti.render_png(text, title="عنوان")
    assert png is not None and png.startswith(b"\x89PNG")
    image = Image.open(io.BytesIO(png))
    assert image.width == mti.WIDTH_PX  # a small tree is one column
    assert 200 < image.height < 4000
    # Not blank: the root banner is dark, the cards are coloured.
    colours = image.convert("RGB").getcolors(maxcolors=100000) or []
    assert len(colours) > 5


def _big_tree(big: int = 8, leaves: int = 5) -> str:
    lines = ["- Main idea of a long talk"]
    for i in range(big):
        lines.append(f"  - Big idea number {i} with some words")
        lines.extend(f"    - Supporting point {i}.{j} said in a few words" for j in range(leaves))
    return "\n".join(lines)


def test_a_big_tree_is_wide_not_a_tall_strip() -> None:
    png = mti.render_png(_big_tree(), title="t")
    assert png is not None
    image = Image.open(io.BytesIO(png))
    assert image.width == mti.WIDE_PX
    # 49 nodes: two columns keep the picture near square, not 6000 px tall.
    assert image.height < 3200
    assert image.height < image.width * 2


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
