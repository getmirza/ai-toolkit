"""
Draw a meaning tree (a nested Markdown list) as one PNG picture.

The owner's rule (14 Dec 2026): a meaning tree is something you *look at*, not
a flat list of 90 lines. The picture has the main idea on top, one coloured
card per big idea, and the supporting points hanging under each card with a
connector line. Text is shaped by Pango (WeasyPrint), so Persian joins and
mixes with Latin words correctly; the PDF page is rasterised with PyMuPDF and
cropped to its content.
"""

from __future__ import annotations

import html
import io
import logging
import re
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

WIDTH_PX = 1080  # a small tree: one column
WIDE_PX = 1600  # a big tree: two columns, so the picture is not a tall strip
WIDE_FROM_NODES = 16
MAX_TEXT_CHARS = 200
_PAGE_HEIGHT_PX = 12000
# A tree that is still bigger than this is cut, so one picture stays readable
# and inside the messengers' picture size limits.
MAX_NODES = 90
MAX_DEPTH = 4
_PALETTE = (
    ("#1F6FEB", "#E8F1FE"),
    ("#0F9D58", "#E6F6EC"),
    ("#E8710A", "#FEF1E3"),
    ("#B23AEE", "#F5E9FD"),
    ("#D93025", "#FCE8E6"),
    ("#00838F", "#E0F4F6"),
    ("#7B5E00", "#FBF3D6"),
)
_ARABIC_RE = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿ]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_ITEM_RE = re.compile(r"^(?P<indent>[ \t]*)(?:[-*+•]|\d+[.)])\s+(?P<text>\S.*)$")
_EMPHASIS_RE = re.compile(r"\*\*(.+?)\*\*|__(.+?)__|`(.+?)`")


@dataclass
class TreeNode:
    """One idea and the ideas that hang under it."""

    text: str
    children: list[TreeNode] = field(default_factory=list)


def _clean(text: str) -> str:
    """Drop paired bold/code markers; a lone * or _ is part of the text."""
    text = _EMPHASIS_RE.sub(lambda m: m.group(1) or m.group(2) or m.group(3), text)
    text = text.strip()
    if len(text) > MAX_TEXT_CHARS:
        text = text[: MAX_TEXT_CHARS - 1].rstrip() + "…"
    return text


def parse_tree(markdown: str) -> list[TreeNode]:
    """
    Read a nested list into trees (normally exactly one root).

    Indent is compared, not counted, so two spaces, four spaces and tabs all
    work. Lines that are not list items (a heading, a blank line) are ignored.
    """
    roots: list[TreeNode] = []
    stack: list[tuple[int, TreeNode]] = []
    for raw in (markdown or "").splitlines():
        match = _ITEM_RE.match(raw.replace("\t", "    "))
        if not match:
            continue
        text = _clean(match.group("text"))
        if not text:
            continue
        indent = len(match.group("indent"))
        node = TreeNode(text)
        while stack and stack[-1][0] >= indent:
            stack.pop()
        if stack:
            stack[-1][1].children.append(node)
        else:
            roots.append(node)
        stack.append((indent, node))
    return roots


def count_nodes(roots: list[TreeNode]) -> int:
    """Number of ideas in all trees."""
    return sum(1 + count_nodes(root.children) for root in roots)


def _limit(roots: list[TreeNode]) -> list[TreeNode]:
    """
    Cut depth and size, level by level and fairly.

    Each level adds the first child of every parent, then the second child of
    every parent, and so on, so a cut never leaves the last big ideas bare.
    """
    budget = MAX_NODES
    limited = [TreeNode(root.text) for root in roots]
    budget -= len(limited)
    frontier = list(zip(roots, limited, strict=True))
    for _depth in range(1, MAX_DEPTH):
        nxt: list[tuple[TreeNode, TreeNode]] = []
        widest = max((len(src.children) for src, _ in frontier), default=0)
        for k in range(widest):
            for src, dst in frontier:
                if k < len(src.children) and budget > 0:
                    copy = TreeNode(src.children[k].text)
                    dst.children.append(copy)
                    budget -= 1
                    nxt.append((src.children[k], copy))
        frontier = nxt
        if not frontier or budget <= 0:
            break
    return limited


def is_rtl(roots: list[TreeNode]) -> bool:
    """True when the tree is mostly Arabic-script (Persian) text."""
    arabic = latin = 0
    stack = list(roots)
    while stack:
        node = stack.pop()
        arabic += len(_ARABIC_RE.findall(node.text))
        latin += len(_LATIN_RE.findall(node.text))
        stack.extend(node.children)
    return arabic >= latin and arabic > 0


def _items(nodes: list[TreeNode], accent: str, direction: str) -> str:
    if not nodes:
        return ""
    parts = ['<ul style="border-color:%s">' % accent]
    for node in nodes:
        parts.append(
            '<li><span class="dot" style="background:%s"></span>'
            '<span class="t" dir="%s">%s</span>%s</li>'
            % (
                accent,
                direction,
                html.escape(node.text),
                _items(node.children, accent, direction),
            )
        )
    parts.append("</ul>")
    return "".join(parts)


def wide_or_narrow(roots: list[TreeNode]) -> int:
    """Picture width: one column for a small tree, two for a big one."""
    return WIDE_PX if count_nodes(roots) >= WIDE_FROM_NODES else WIDTH_PX


def build_html(roots: list[TreeNode], *, title: str = "") -> str:
    """The tree as one self-contained HTML page (no network, no scripts)."""
    rtl = is_rtl(roots)
    direction = "rtl" if rtl else "ltr"
    width = wide_or_narrow(roots)
    columns = 2 if width == WIDE_PX else 1
    side = "right" if rtl else "left"
    other = "left" if rtl else "right"
    blocks: list[str] = []
    for root in roots:
        cards = []
        for index, branch in enumerate(root.children):
            accent, tint = _PALETTE[index % len(_PALETTE)]
            cards.append(
                '<div class="card" style="border-%s-color:%s">'
                '<div class="head" style="background:%s;color:%s" dir="%s">%s</div>'
                "%s</div>"
                % (
                    side,
                    accent,
                    tint,
                    accent,
                    direction,
                    html.escape(branch.text),
                    _items(branch.children, accent, direction),
                )
            )
        blocks.append(
            '<div class="root" dir="%s">%s</div><div class="cards">%s</div>'
            % (direction, html.escape(root.text), "".join(cards))
        )
    heading = (
        '<div class="title" dir="%s">%s</div>' % (direction, html.escape(title))
        if title
        else ""
    )
    css = f"""
    @page {{ size: {width}px {_PAGE_HEIGHT_PX}px; margin: 0; }}
    html {{ background: #ffffff; }}
    body {{ margin: 0; font-family: 'Vazirmatn', 'Noto Sans', sans-serif;
            color: #1b1f24; direction: {direction}; }}
    .sheet {{ width: {width - 2 * 28}px; padding: 28px; background: #f6f7f9; }}
    .title {{ font-size: 26px; color: #5b6470; margin: 0 4px 14px; }}
    .root {{ background: #1b1f24; color: #ffffff; font-size: 40px; font-weight: 700;
             line-height: 1.6; padding: 22px 28px; border-radius: 18px;
             margin-bottom: 22px; text-align: center; }}
    .cards {{ column-count: {columns}; column-gap: 18px; }}
    .card {{ break-inside: avoid; background: #ffffff; border-radius: 16px; margin-bottom: 18px;
             border-{side}: 10px solid #1F6FEB; padding: 0 0 14px; }}
    .head {{ font-size: 33px; font-weight: 700; line-height: 1.6;
             padding: 12px 24px; border-radius: 6px 6px 0 0; }}
    ul {{ list-style: none; margin: 8px 30px 0 30px; padding: 0 22px 0 22px;
          border-{side}: 3px solid #1F6FEB; }}
    ul ul {{ margin: 4px 14px 4px 14px; }}
    li {{ position: relative; font-size: 29px; line-height: 1.65; padding: 3px 0; }}
    .dot {{ display: inline-block; width: 11px; height: 11px; border-radius: 6px;
            margin-{other}: 12px; }}
    """
    return (
        f'<!doctype html><html lang="{"fa" if rtl else "en"}"><head>'
        f'<meta charset="utf-8"><style>{css}</style></head>'
        f'<body dir="{direction}"><div class="sheet">{heading}{"".join(blocks)}'
        "</div></body></html>"
    )


def render_png(markdown: str, *, title: str = "") -> bytes | None:
    """
    Render a nested list as a PNG, or None when there is no tree to draw.

    A text with no list item (the model broke the format) gives None so the
    caller sends the plain text instead of an empty picture.
    """
    roots = parse_tree(markdown)
    if not any(root.children for root in roots):
        return None  # no list, or a lone line: no tree
    roots = _limit(roots)

    import pymupdf
    from PIL import Image, ImageChops
    from weasyprint import HTML

    document = HTML(string=build_html(roots, title=title)).write_pdf()
    with pymupdf.open(stream=document, filetype="pdf") as pdf:
        zoom = 96 / 72
        pixmap = pdf[0].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        image = Image.open(io.BytesIO(pixmap.tobytes("png"))).convert("RGB")
    background = Image.new("RGB", image.size, (255, 255, 255))
    box = ImageChops.difference(image, background).getbbox()
    if box is None:
        return None
    image = image.crop((0, 0, image.width, box[3]))
    out = io.BytesIO()
    image.save(out, format="PNG", optimize=True)
    return out.getvalue()
