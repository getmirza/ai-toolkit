# ruff: file-ignore[ambiguous-unicode-character-string, ambiguous-unicode-character-docstring, ambiguous-unicode-character-comment] -- Persian letters and digits are the subject here
"""
Text of one PDF line, rebuilt from its characters; real font names.

A PDF made by Word or LibreOffice keeps every character with its box, but
reading the characters in stored order breaks Persian text:

- the stored order is not the reading order ("ین ا سرویس" for "این سرویس");
- the لا ligature is stored as alef + lam, the alef with a zero-width box
  ("اطالعات" for "اطلاعات");
- some spaces are stored with a wrong box, wider than the gap they fill.

So a line is rebuilt from positions: characters sorted right to left for a
Persian line (left to right for a Latin one), runs of digits and Latin
letters inside a Persian line turned back to left to right, the zero-width
alef put after its lam, and spaces placed where the gap between two letters
is wide enough. Measured on the owner's own Word-made PDFs (2026-10-30).
"""

from __future__ import annotations

import re
import unicodedata

# A gap wider than this share of the font size between two letters is a space.
SPACE_GAP = 0.18
# Characters drawn as bullets or icons in private-use fonts (Symbol, Wingdings).
_PRIVATE_USE = re.compile(r"[-]")
_SUBSET_PREFIX = re.compile(r"^[A-Z]{6}\+")
_STYLE_WORDS = re.compile(
    r"(,|-)?(bold|italic|oblique|regular|medium|light|semibold|black|mt|ps)+$",
    re.IGNORECASE,
)
# PDF names whose readable name does not follow from the rules below.
_KNOWN_FONTS = {
    "timesnewroman": "Times New Roman",
    "timesnewromanpsmt": "Times New Roman",
    "couriernew": "Courier New",
    "arialmt": "Arial",
}


def is_rtl_char(ch: str) -> bool:
    """Tell whether ``ch`` is a Persian/Arabic/Hebrew letter (strong right-to-left)."""
    return unicodedata.bidirectional(ch) in ("R", "AL")


def _is_ltr_char(ch: str) -> bool:
    """Letters and digits that read left to right, also inside a Persian line."""
    return unicodedata.bidirectional(ch) in ("L", "EN", "AN") or ch.isdigit()


def is_rtl_line(text: str) -> bool:
    """Tell whether a line reads right to left (mostly Persian letters)."""
    rtl = sum(is_rtl_char(ch) for ch in text)
    ltr = sum(unicodedata.bidirectional(ch) == "L" for ch in text)
    return rtl > 0 and rtl >= ltr


def _attach_marks(ordered: list[dict], marks: list[dict]) -> list[dict]:
    """Put each vowel mark (tanwin, fatha, ...) right after the letter it sits on."""
    out = list(ordered)
    for mark in marks:
        if not out:
            break
        base = min(
            range(len(out)), key=lambda i: abs(_x_center(out[i]) - _x_center(mark))
        )
        out.insert(base + 1, {**mark, "bbox": out[base]["bbox"]})
    return out


def _x_center(char: dict) -> float:
    x0, _, x1, _ = char["bbox"]
    return (x0 + x1) / 2


def _is_ligature_alef(alef: dict, lam: dict) -> bool:
    """Tell whether a zero-width alef at a lam's right edge is the lam-alef ligature."""
    ax0, _, ax1, _ = alef["bbox"]
    _, _, lx1, _ = lam["bbox"]
    return (
        alef["c"] == "ا"
        and lam["c"] == "ل"
        and ax1 - ax0 < 0.3
        and abs(ax0 - lx1) < 0.6
    )


def _fix_ligatures(ordered: list[dict]) -> list[dict]:
    """Put a ligature alef after its lam (reading order: ل then ا)."""
    out = list(ordered)
    for i in range(len(out) - 1):
        if _is_ligature_alef(out[i], out[i + 1]):
            out[i], out[i + 1] = out[i + 1], out[i]
    return out


def _numeric(ch: str) -> bool:
    """Digits and the separators written inside a number (۴۱۲٬۰۰۰, 3.5)."""
    return ch.isdigit() or ch in "٬٫,."


def _drop_overlapping_spaces(chars: list[dict]) -> list[dict]:
    """
    Drop a stored space drawn on top of another character.

    Word/LibreOffice store a space on the same box as a thousands separator
    ("۴۱۲٬۰۰۰"); kept, it would split the number in two.
    """
    # Only a separator inside a number: in Nastaliq and B Zar, letters and
    # digits overlap the real spaces next to them.
    drawn = [c for c in chars if c["c"] in "٬٫,."]

    def covered(space: dict) -> bool:
        sx0, _, sx1, _ = space["bbox"]
        width = max(sx1 - sx0, 1e-6)
        return any(
            min(sx1, c["bbox"][2]) - max(sx0, c["bbox"][0]) > 0.5 * width for c in drawn
        )

    return [c for c in chars if c["c"].strip() or not covered(c)]


def _zero_width(char: dict) -> bool:
    x0, _, x1, _ = char["bbox"]
    return x1 - x0 < 0.3


def _drop_space_before_zero_width(ordered: list[dict]) -> list[dict]:
    """
    Drop a stored space right before a zero-width letter.

    Word draws some ligatures ("اً", "لا") as a zero-width letter and stores the
    neighbouring space at the wrong place, which split "احتراماً" in two.
    """
    out = []
    for i, char in enumerate(ordered):
        following = ordered[i + 1] if i + 1 < len(ordered) else None
        if char["c"] == " " and following is not None and _zero_width(following):
            continue
        out.append(char)
    return out


def _with_spaces(ordered: list[dict], size: float, rtl: bool) -> str:
    """Join letters, adding a space wherever the gap between two is wide."""
    text = ""
    previous = None
    for char in ordered:
        if previous is not None:
            px0, _, px1, _ = previous["bbox"]
            x0, _, x1, _ = char["bbox"]
            gap = (px0 - x1) if rtl else (x0 - px1)
            wide = gap > SPACE_GAP * size and not _zero_width(char)
            in_number = _numeric(previous["c"]) and _numeric(char["c"])
            if wide and not in_number and " " not in (text[-1:], char["c"]):
                text += " "
        text += char["c"]
        if not _zero_width(char):  # gaps are measured from drawn letters only
            previous = char
    return text


# A percent sign next to a digit belongs to the number. A plus or minus in
# front of a number on a Persian line is drawn to its right and read before
# it, so it is not part of the run; between two digits it is ("۲۲۱۰-۹۸").
_SIGNS = "%٪"
_SEPARATORS = ",.٫٬/:"
# A hyphen between two digits does not join them on a Persian line: Word
# and LibreOffice both draw "۹-۱-۲" and "۹۸-۲۲۱۰" as separate numbers, the
# first on the right (the owner's manual and the synthetic letter, 2026-10-30).


def _ltr_runs_back(text: str) -> str:
    """
    Inside a Persian line read right to left, turn number and Latin runs back.

    A run is digits and Latin letters with what binds them: a sign or a
    percent sign touching a digit ("۱۴٫۱٪"), a separator between two digits
    ("۴۱۲٬۰۰۰", "۱۴۰۴/۰۸/۰۷"), and a space between two Latin words
    ("Protocol HTTP"). Everything else keeps its place.
    """
    out: list[str] = []
    i = 0
    while i < len(text):
        end = _run_end(text, i)
        if end > i:
            out.append(text[i:end][::-1])
            i = end
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def _in_run(text: str, i: int, start: int) -> bool:
    """Whether character ``i`` belongs to the left-to-right run begun at ``start``."""

    def ltr(k: int) -> bool:
        return 0 <= k < len(text) and _is_ltr_char(text[k])

    def latin(k: int) -> bool:
        return 0 <= k < len(text) and unicodedata.bidirectional(text[k]) == "L"

    ch = text[i]
    inside = i > start
    if ltr(i):
        return True
    if ch in _SIGNS:  # a percent sign touching a digit
        return (inside and ltr(i - 1)) or ltr(i + 1)
    if ch in _SEPARATORS:  # between two digits: 412,000 / 1404/08/07
        return inside and ltr(i - 1) and ltr(i + 1)
    if ch == "-" and _digit(text, i - 1) and _digit(text, i + 1):
        return False  # "۹-۱-۲": separate numbers
    if ch.isascii() and not ch.isspace():
        # Latin punctuation between Latin letters or digits ("a=2", "b=-3")
        # belongs to the run; at its edge ("2)" before Persian text) it does not.
        return inside and _bounded_by_latin(text, i)
    if ch == " ":  # between two Latin words
        return inside and latin(i - 1) and latin(i + 1)
    return False


def _ascii_digit_or_latin(text: str, k: int) -> bool:
    return 0 <= k < len(text) and (text[k].isascii() and text[k].isalnum())


def _digit(text: str, k: int) -> bool:
    return 0 <= k < len(text) and text[k].isdigit()


def _bounded_by_latin(text: str, i: int) -> bool:
    """Tell whether Latin punctuation at ``i`` leads on to a Latin letter or digit."""
    j = i
    while (
        j < len(text)
        and text[j].isascii()
        and not text[j].isalnum()
        and not text[j].isspace()
    ):
        j += 1
    return _ascii_digit_or_latin(text, j)


def _run_end(text: str, start: int) -> int:
    """End of the left-to-right run starting at ``start`` (``start`` if none)."""
    i = start
    while i < len(text) and _in_run(text, i, start):
        i += 1
    # A run needs a digit or a Latin letter; a lone sign is not a run.
    return i if any(_is_ltr_char(c) for c in text[start:i]) else start


def _kept(char: dict, size: float) -> bool:
    """Keep letters, and stored spaces whose box is at most 3/4 of a font size wide."""
    if _PRIVATE_USE.match(char["c"]):
        return False
    # A broken font map can give a glyph a control character (Calibri's
    # space read as "\x03"); a Word file cannot hold one, so building it
    # failed. Real gaps still become spaces from the letters' positions.
    if unicodedata.category(char["c"][:1]) == "Cc":
        return False
    if char["c"].strip():
        return True
    x0, _, x1, _ = char["bbox"]
    # Real spaces measured up to 0.62 of the font size (B Zar 9 pt: 5.6 pt);
    # the misplaced ones are wider than the font size itself.
    return char["c"] == " " and 0 < x1 - x0 <= 0.75 * size


def _is_mark(piece: str) -> bool:
    """Tell whether ``piece`` is a single vowel mark."""
    return len(piece) == 1 and unicodedata.category(piece) == "Mn"


def line_text(chars: list[dict], size: float, default_rtl: bool = False) -> str:
    """
    Rebuild one line's text in reading order from its characters.

    A line without letters (a number, "+۱۴٫۱٪") reads in ``default_rtl``,
    the direction of the page it is on.
    """
    letters = _drop_overlapping_spaces([c for c in chars if _kept(c, size)])
    if not any(c["c"].strip() for c in letters):
        return ""
    joined = "".join(c["c"] for c in letters)
    has_letters = any(
        unicodedata.bidirectional(ch) in ("L", "R", "AL") for ch in joined
    )
    if not has_letters:
        rtl = default_rtl
    elif default_rtl and any(is_rtl_char(ch) for ch in joined):
        rtl = True  # "حذف فیلد LocalDateTime" on a Persian page
    else:
        rtl = is_rtl_line(joined)
    marks = [c for c in letters if _is_mark(c["c"])]
    bases = [c for c in letters if not _is_mark(c["c"])]
    ordered = _attach_marks(sorted(bases, key=_x_center, reverse=rtl), marks)
    if rtl:
        ordered = _fix_ligatures(ordered)
    ordered = _drop_space_before_zero_width(ordered)
    text = _with_spaces(ordered, size, rtl)
    text = _ltr_runs_back(text) if rtl else text
    text = re.sub(r" +([،؛؟:.!)])", r"\1", text) if rtl else text
    return re.sub(r" {2,}", " ", text).strip()


def font_name(pdf_name: str) -> str:
    """
    Return the installed font name behind a PDF font name.

    "ABCDEF+BNazaninBold" -> "B Nazanin", "BTitr" -> "B Titr",
    "ArialMT" -> "Arial", "Vazirmatn-Regular" -> "Vazirmatn".
    """
    name = _SUBSET_PREFIX.sub("", pdf_name or "").strip()
    known = _KNOWN_FONTS.get(re.sub(r"[^a-z]", "", name.lower()))
    if known:
        return known
    previous = None
    while previous != name:
        previous, name = name, _STYLE_WORDS.sub("", name)
    known = _KNOWN_FONTS.get(re.sub(r"[^a-z]", "", name.lower()))
    if known:
        return known
    # Persian office fonts: "BNazanin" is installed as "B Nazanin".
    if re.fullmatch(r"B[A-Z][a-zA-Z]+", name):
        return f"B {name[1:]}"
    return name


def is_bold(span: dict) -> bool:
    """Bold by the PDF flag or by the font name."""
    return bool(span["flags"] & 16) or "bold" in span["font"].lower()
