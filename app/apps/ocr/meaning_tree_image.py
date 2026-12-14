"""
Draw a meaning tree (a nested Markdown list) as one PNG mind map.

The owner's rule (14 Dec 2026): a meaning tree is something you *look at*, and
it must be a real tree, like an XMind / markmap mind map: the main idea at one
edge, branches that curve out to the big ideas, and from them to the points.
Each branch has its own colour. The tree grows left-to-right for Latin text and
right-to-left for Persian. Text is shaped by Pango (WeasyPrint), so Persian
joins and mixes with Latin words correctly; the PDF page is rasterised with
PyMuPDF.
"""

from __future__ import annotations

import html
import io
import re
from dataclasses import dataclass, field

MAX_TEXT_CHARS = 120
MAX_TITLE_CHARS = 80
MAX_ROOTS = 3
# Telegram refuses a photo with width + height > 10000 or a side ratio > 20.
_MAX_SUM_PX = 9000
_MAX_RATIO = 15
TWO_SIDED_FROM = 22  # nodes; a bigger tree spreads to both sides of the root
# A tree that is still bigger than this is cut, so one picture stays readable
# and inside the messengers' picture size limits.
MAX_NODES = 90
MAX_DEPTH = 4  # root + three levels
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
    roots = roots[:MAX_ROOTS]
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


# Per level (root, big idea, point, detail): font size, box width, fill style.
_FONT = (40, 31, 26, 25)
_WIDTH = (270, 250, 380, 380)
_PAD_X, _PAD_Y = 18, 9
_LINE = 1.5
_GAP_X = 70  # horizontal room for the curve between two levels
_GAP_Y = 12  # between sibling boxes
_GAP_GROUP = 30  # between two big ideas
_MARGIN = 36
_EM_ARABIC = 0.5  # average glyph width / font size for Persian letters
_EM_OTHER = 0.64  # Latin letters and digits; a bit high so boxes never clip
_ROOT_FILL = "#1b1f24"


@dataclass
class _Box:
    node: TreeNode
    level: int
    accent: str
    tint: str
    w: int
    h: int
    x: float = 0.0
    y: float = 0.0
    kids: list[_Box] = field(default_factory=list)
    span: float = 0.0  # height of this box and everything under it


def _line_count(text: str, level: int) -> int:
    """How many lines the text takes in a box of this level."""
    size = _FONT[level]
    room = _WIDTH[level] - 2 * _PAD_X - (4 if level >= 2 else 0)
    lines, used = 1, 0.0
    for word in text.split():
        arabic = len(_ARABIC_RE.findall(word))
        length = (arabic * _EM_ARABIC + (len(word) - arabic) * _EM_OTHER) * size
        space = size * _EM_OTHER * 0.5
        if used and used + space + length > room:
            lines += 1
            used = 0.0
        used += (space if used else 0.0) + length
        while used > room:  # a single very long word wraps by letters
            lines += 1
            used -= room
    return lines


def _make(node: TreeNode, level: int, accent: str, tint: str) -> _Box:
    lines = _line_count(node.text, level)
    height = round(lines * _FONT[level] * _LINE + 2 * _PAD_Y)
    box = _Box(node, level, accent, tint, _WIDTH[level], height)
    box.kids = [_make(kid, level + 1, accent, tint) for kid in node.children]
    return box


def _span(box: _Box) -> float:
    if box.kids:
        inner = [_span(kid) for kid in box.kids]
        kids_h = sum(inner) + _GAP_Y * (len(inner) - 1)
    else:
        kids_h = 0.0
    box.span = max(box.h, kids_h)
    return box.span


def _place(box: _Box, top: float, columns: list[float]) -> None:
    """Give every box its x (by level) and y (centred on its children)."""
    box.x = columns[box.level]
    if not box.kids:
        box.y = top + (box.span - box.h) / 2
        return
    kids_h = sum(k.span for k in box.kids) + _GAP_Y * (len(box.kids) - 1)
    cursor = top + (box.span - kids_h) / 2
    centres = []
    for kid in box.kids:
        _place(kid, cursor, columns)
        centres.append(kid.y + kid.h / 2)
        cursor += kid.span + _GAP_Y
    box.y = (centres[0] + centres[-1]) / 2 - box.h / 2


def _walk(box: _Box):
    yield box
    for kid in box.kids:
        yield from _walk(kid)


def _split(kids: list[_Box]) -> tuple[list[_Box], list[_Box]]:
    """Two stacks of big ideas with about the same height (order is kept)."""
    total = sum(k.span for k in kids)
    best, best_gap, run = 1, float("inf"), 0.0
    for i, kid in enumerate(kids[:-1], start=1):
        run += kid.span
        gap = abs(total - 2 * run)
        if gap < best_gap:
            best, best_gap = i, gap
    return kids[:best], kids[best:]


def build_html(roots: list[TreeNode], *, title: str = "") -> str:
    """
    The tree as one self-contained HTML page: boxes and curves, absolutely placed.

    A small tree grows to one side of its root (right for Latin text, left for
    Persian). A big one spreads to both sides so the picture is not a tall
    strip. Several roots are stacked; normally there is exactly one.
    """
    rtl = is_rtl(roots)
    direction = "rtl" if rtl else "ltr"
    title = title.strip()[:MAX_TITLE_CHARS]
    trees: list[_Box] = []
    palette_index = 0
    for root in roots:
        top = _make(root, 0, _ROOT_FILL, "#ffffff")
        for index in range(len(top.kids)):
            accent, tint = _PALETTE[(palette_index + index) % len(_PALETTE)]
            top.kids[index] = _make(top.node.children[index], 1, accent, tint)
        palette_index += len(top.kids)
        trees.append(top)

    # Distance of each level's near edge from the root edge, going outward.
    columns = [0.0, float(_GAP_X)]
    for level in range(2, 4):
        columns.append(columns[-1] + _WIDTH[level - 1] + _GAP_X)
    deepest = max(box.level for tree in trees for box in _walk(tree))
    reach = columns[deepest] + _WIDTH[deepest]  # one side, root edge to far edge

    # Which side each stack of big ideas goes to: +1 right, -1 left.
    stacks: list[tuple[_Box, list[_Box], int]] = []
    for tree in trees:
        for big in tree.kids:
            _span(big)
        both = count_nodes([tree.node]) >= TWO_SIDED_FROM and len(tree.kids) >= 2
        if both:
            first, second = _split(tree.kids)
            stacks.append((tree, first, 1))
            stacks.append((tree, second, -1))
        else:
            stacks.append((tree, tree.kids, -1 if rtl else 1))
    right_used = any(side > 0 for _, _, side in stacks)
    left_used = any(side < 0 for _, _, side in stacks)
    root_w = _WIDTH[0]
    root_x = _MARGIN + (reach if left_used else 0.0)
    canvas_w = round(root_x + root_w + (reach if right_used else 0.0) + _MARGIN)

    head_h = 64 if title else 0
    cursor = float(_MARGIN + head_h)
    side_of: dict[int, int] = {}
    for tree in trees:
        mine = [(kids, side) for t, kids, side in stacks if t is tree]
        heights = [sum(k.span for k in kids) + _GAP_GROUP * (len(kids) - 1) for kids, _ in mine]
        block = max([tree.h, *heights])
        centre = cursor + block / 2
        for (kids, side), height in zip(mine, heights, strict=True):
            at = centre - height / 2
            for kid in kids:
                _place(kid, at, columns)
                for box in _walk(kid):
                    side_of[id(box)] = side
                at += kid.span + _GAP_GROUP
        tree.x, tree.y = root_x, centre - tree.h / 2
        cursor += block + _GAP_GROUP
    canvas_h = round(cursor - _GAP_GROUP + _MARGIN)

    def left_of(box: _Box) -> float:
        if box.level == 0:
            return box.x
        if side_of[id(box)] > 0:
            return root_x + root_w + box.x
        return root_x - box.x - box.w

    paths: list[str] = []
    cells: list[str] = []
    for tree in trees:
        for box in _walk(tree):
            if box.level == 0:
                style = f"background:{_ROOT_FILL};color:#fff;font-weight:700;border-radius:20px;"
            elif box.level == 1:
                style = f"background:{box.accent};color:#fff;font-weight:700;border-radius:16px;"
            else:
                style = (
                    f"background:{box.tint};color:#1b1f24;border-radius:12px;"
                    f"border:2px solid {box.accent};"
                )
            inset = 0 if box.level < 2 else 4  # the border takes 2 px a side
            cells.append(
                '<div class="n" dir="%s" style="left:%.1fpx;top:%.1fpx;width:%dpx;height:%dpx;'
                'font-size:%dpx;%s"><span style="width:%dpx;height:%dpx">%s</span></div>'
                % (
                    direction,
                    left_of(box),
                    box.y,
                    box.w,
                    box.h,
                    _FONT[box.level],
                    style,
                    box.w - inset,
                    box.h - inset,
                    html.escape(box.node.text),
                )
            )
            for kid in box.kids:
                side = side_of[id(kid)]
                if side > 0:
                    x1, x2 = left_of(box) + box.w, left_of(kid)
                else:
                    x1, x2 = left_of(box), left_of(kid) + kid.w
                y1, y2 = box.y + box.h / 2, kid.y + kid.h / 2
                mid = (x1 + x2) / 2
                width = (6, 4, 3)[min(kid.level - 1, 2)]
                paths.append(
                    '<path d="M%.1f %.1f C%.1f %.1f %.1f %.1f %.1f %.1f" fill="none" '
                    'stroke="%s" stroke-width="%d" stroke-linecap="round"/>'
                    % (x1, y1, mid, y1, mid, y2, x2, y2, kid.accent, width)
                )
    heading = (
        '<div class="title" dir="%s" style="%s:%dpx">%s</div>'
        % (direction, "right" if rtl else "left", _MARGIN, html.escape(title))
        if title
        else ""
    )
    css = f"""
    @page {{ size: {canvas_w}px {canvas_h}px; margin: 0; }}
    html, body {{ margin: 0; padding: 0; background: #f6f7f9; }}
    body {{ font-family: 'Vazirmatn', 'Noto Sans', sans-serif; width: {canvas_w}px;
            height: {canvas_h}px; position: relative; }}
    svg {{ position: absolute; left: 0; top: 0; }}
    .n {{ position: absolute; box-sizing: border-box; line-height: {_LINE};
          display: table; }}
    .n span {{ display: table-cell; vertical-align: middle; box-sizing: border-box;
               padding: 0 {_PAD_X}px; overflow-wrap: anywhere; }}
    .title {{ position: absolute; top: {_MARGIN - 8}px; font-size: 26px; color: #5b6470; }}
    """
    return (
        f'<!doctype html><html lang="{"fa" if rtl else "en"}"><head>'
        f'<meta charset="utf-8"><style>{css}</style></head><body dir="{direction}">'
        f'<svg width="{canvas_w}" height="{canvas_h}" xmlns="http://www.w3.org/2000/svg">'
        f'{"".join(paths)}</svg>{heading}{"".join(cells)}</body></html>'
    )


def _pdf_document(markdown: str, title: str) -> bytes | None:
    roots = parse_tree(markdown)
    if not any(root.children for root in roots):
        return None  # no list, or a lone line: no tree
    from weasyprint import HTML

    return HTML(string=build_html(_limit(roots), title=title)).write_pdf()


def render_pdf(markdown: str, *, title: str = "") -> bytes | None:
    """
    Render the same mind map as a one-page PDF (vector: sharp at any zoom).

    None when there is no tree. No size guard: a PDF page has no messenger
    photo limits.
    """
    return _pdf_document(markdown, title)


def render_png(markdown: str, *, title: str = "") -> bytes | None:
    """
    Render a nested list as a PNG mind map, or None when there is no tree.

    A text with no list item (the model broke the format) gives None so the
    caller sends the plain text instead of an empty picture.
    """
    document = _pdf_document(markdown, title)
    if document is None:
        return None

    import pymupdf
    from PIL import Image

    with pymupdf.open(stream=document, filetype="pdf") as pdf:
        zoom = 96 / 72
        pixmap = pdf[0].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        image = Image.open(io.BytesIO(pixmap.tobytes("png"))).convert("RGB")
    if max(image.size) > _MAX_RATIO * min(image.size):
        return None  # a strip no messenger shows well: send the text instead
    if sum(image.size) > _MAX_SUM_PX:
        scale = _MAX_SUM_PX / sum(image.size)
        image = image.resize(
            (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
            Image.LANCZOS,
        )
    out = io.BytesIO()
    image.save(out, format="PNG", optimize=True)
    return out.getvalue()
