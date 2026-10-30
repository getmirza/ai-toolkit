# ruff: file-ignore[ambiguous-unicode-character-string] -- math symbols are matched on purpose
"""
Formulas on a Word-made PDF page: found from the PDF, read by a model.

Word and LibreOffice print an equation as loose glyphs: italic variables,
math symbols (∫ ∑ √ ± ≤ …) and digits stacked into fractions, roots and
exponents. That text cannot be read back as a formula, so:

1. find:  spans that are math (italic single letters, math symbols, math
          fonts) are grouped into regions by closeness;
2. read:  each region's picture goes to the page model, which writes LaTeX;
          the Word renderer turns LaTeX into a real Word equation;
3. keep:  when no model is set or it fails, the region stays as a picture,
          so nothing on the page is lost.

Only the formula regions go to a model; the rest of the page stays the PDF's
own exact text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_MATH_SYMBOLS = set("∫∑∏√±∓∞≤≥≠≈∂∇×÷∈∉⊂⊃∪∩→←⇒⇔∀∃αβγδεθλμπσφωΔΣΩ")
_MATH_FONTS = re.compile(r"math|opensymbol|stix|cambria|asana|symbol", re.IGNORECASE)
_ITALIC_FLAG = 2
_LATEX_FENCE = re.compile(r"^\s*(\$\$?|\\\[|```(?:latex)?)|(\$\$?|\\\]|```)\s*$")


@dataclass
class FormulaRegion:
    """One formula: its box on the page (points) and the spans that draw it."""

    bbox: tuple[float, float, float, float]
    spans: list[dict] = field(default_factory=list)


def is_math_span(span: dict) -> bool:
    """Tell whether a span draws part of a formula."""
    text = "".join(c["c"] for c in span["chars"]).strip()
    if not text:
        return False
    if any(ch in _MATH_SYMBOLS for ch in text) or _MATH_FONTS.search(span["font"]):
        return True
    italic = bool(span["flags"] & _ITALIC_FLAG) or "italic" in span["font"].lower()
    # An italic run of a few Latin letters is a variable name (x, ac, dx).
    return (
        italic and len(text.replace(" ", "")) <= 3 and text.replace(" ", "").isascii()
    )


def _near(a: tuple[float, ...], b: tuple[float, ...], size: float) -> bool:
    """
    Two boxes belong to one formula: close side by side, touching above/below.

    Formulas on their own lines can sit 2 pt apart, so the vertical reach is
    small; fraction parts and exponents overlap or touch their base.
    """
    across, down = 1.0 * size, 0.1 * size
    return not (
        a[2] + across < b[0]
        or b[2] + across < a[0]
        or a[3] + down < b[1]
        or b[3] + down < a[1]
    )


def _union(
    a: tuple[float, ...], b: tuple[float, ...]
) -> tuple[float, float, float, float]:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _groups(spans: list[dict]) -> list[list[dict]]:
    """Group spans that are near one another (union-find)."""
    parent = list(range(len(spans)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(spans):
        for j in range(i + 1, len(spans)):
            if _near(a["bbox"], spans[j]["bbox"], max(a["size"], spans[j]["size"])):
                parent[root(i)] = root(j)
    groups: dict[int, list[dict]] = {}
    for i, span in enumerate(spans):
        groups.setdefault(root(i), []).append(span)
    return list(groups.values())


def find_formulas(spans: list[dict]) -> tuple[list[FormulaRegion], list[dict]]:
    """
    Split a page's spans into formula regions and the remaining text spans.

    Math spans and the digits, "=" and brackets around them (in a text font)
    are grouped by closeness; a group with at least two math spans is one
    formula. A lone italic letter in a sentence stays text.
    """
    candidates = [s for s in spans if is_math_span(s) or _formula_like(s)]
    regions = []
    for group in _groups(candidates):
        math = sum(is_math_span(s) for s in group)
        # Two math spans, or one variable with a stack of digits and brackets
        # around it (a matrix: "A = [1 2; 3 4]").
        if math < 2 and not (math == 1 and len(group) >= 4):
            continue
        box = tuple(group[0]["bbox"])
        for span in group[1:]:
            box = _union(box, span["bbox"])
        regions.append(FormulaRegion(bbox=box, spans=group))
    taken = {id(s) for r in regions for s in r.spans}
    return regions, [s for s in spans if id(s) not in taken]


def _formula_like(span: dict) -> bool:
    """Digits, operators and brackets: what a formula holds besides its variables."""
    text = "".join(c["c"] for c in span["chars"]).replace(" ", "")
    return bool(text) and all(ch.isdigit() or ch in "=+-−()[]{}|/.,^_<>" for ch in text)


def formula_prompt(region: FormulaRegion) -> str:
    """
    Ask for LaTeX, giving the formula's exact characters from the PDF.

    The model only has to work out the structure (fractions, exponents,
    matrices); the digits come from the document itself, so a Persian zero
    is never read as a dot.
    """
    glyphs = " ".join(
        "".join(c["c"] for c in span["chars"]).strip()
        for span in sorted(region.spans, key=lambda s: (s["bbox"][1], s["bbox"][0]))
    )
    return (
        "This image is one mathematical formula from a document. Write it as "
        "LaTeX only: no $ signs, no explanation. Use exactly these characters, "
        f"which the document itself holds for this formula: {glyphs}\n"
        "Keep every digit in the same script (Persian digits stay Persian)."
    )


def clean_latex(text: str) -> str:
    """Strip fences a model may put around LaTeX."""
    lines = [
        ln for ln in text.strip().splitlines() if not _LATEX_FENCE.fullmatch(ln.strip())
    ]
    return _LATEX_FENCE.sub("", "\n".join(lines)).strip()
