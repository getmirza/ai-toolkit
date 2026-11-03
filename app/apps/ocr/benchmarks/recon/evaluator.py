"""
Evaluator for rebuilt Word documents.

Three parts, usable alone:
- inventory(docx): what the Word file really contains (paragraphs with
  heading/list/RTL flags, tables as cell grids, OMML equations, pictures,
  native charts, header/footer text and page-number fields), body text boxes
  included.
- truth_score(inv, truth): benchmark scoring against a known source.
- judge(source_png, output_png): a VLM compares the original page with the
  rendered rebuilt page and lists differences (reference-free; the agent's
  self-check).
"""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import tempfile
import unicodedata
from difflib import SequenceMatcher
from io import BytesIO
from pathlib import Path

import httpx
import pymupdf
from docx import Document
from docx.table import Table
from lxml import etree
from PIL import Image

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
    "v": "urn:schemas-microsoft-com:vml",
    "c": "http://schemas.openxmlformats.org/drawingml/2006/chart",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
}


def X(el, query: str):  # ruff: ignore[invalid-function-name] -- xpath with our own prefixes (python-docx lacks v/c)
    return etree._Element.xpath(el, query, namespaces=NS)


_FA_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


# ── fuzzy matching (stdlib; same 0-100 scale as rapidfuzz) ──────────────────
def _ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b, autojunk=False).ratio() * 100


def _partial_ratio(a: str, b: str) -> float:
    """Best match of the shorter string against a same-length window of the longer."""
    short, long = (a, b) if len(a) <= len(b) else (b, a)
    if not short:
        return 0.0
    if short in long:
        return 100.0
    best = 0.0
    for block in SequenceMatcher(None, short, long, autojunk=False).get_matching_blocks():
        start = max(0, block.b - block.a)
        best = max(best, _ratio(short, long[start:start + len(short)]))
    return best


# ── text normalization ─────────────────────────────────────────────────────
def norm(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "").translate(_FA_DIGITS)
    t = t.replace("ي", "ی").replace("ك", "ک").replace("‌", "").replace("ـ", "")
    t = re.sub(r"[*_`#|>]", " ", t)
    return re.sub(r"\s+", " ", t).strip().lower()


_NUM_RE = re.compile(r"\(?[-+−]?\d[\d,٬]*(?:[.٫/]\d+)*\)?%?٪?")


def numbers(text: str) -> list[str]:
    """Every number token, normalized (digits ASCII, separators kept as written)."""
    t = unicodedata.normalize("NFKC", text or "").translate(_FA_DIGITS)
    out = []
    for m in _NUM_RE.findall(t):
        n = m.replace("٬", ",").replace("٫", ".").replace("−", "-").replace("٪", "%")
        n = n.strip("()") if n.startswith("(") and n.endswith(")") else n
        if re.search(r"\d", n):
            out.append(n.rstrip(".,"))
    return out


# ── inventory ──────────────────────────────────────────────────────────────
def _para_info(p) -> dict:
    text = "".join(t.text or "" for t in p.iter(f"{{{NS['w']}}}t"))
    style = X(p, "./w:pPr/w:pStyle/@w:val")
    style = style[0] if style else ""
    sizes = [int(s) for s in X(p, ".//w:rPr/w:sz/@w:val") if s.isdigit()]
    bold = bool(X(p, ".//w:rPr/w:b"))
    return {
        "text": text,
        "style": style,
        "heading": style.lower().startswith(("heading", "title")) or (bold and max(sizes or [0]) >= 26),
        "list": bool(X(p, "./w:pPr/w:numPr")) or "list" in style.lower(),
        "rtl": bool(X(p, "./w:pPr/w:bidi")),
        "omml": len(X(p, ".//m:oMath")),
        "image": len(X(p, ".//w:drawing | .//v:imagedata | .//w:pict//v:shape[v:imagedata]")),
    }


def _table_grid(tbl, doc) -> list[list[str]]:
    t = Table(tbl, doc)
    rows = []
    for r in t.rows:
        cells, last = [], None
        for c in r.cells:
            if c._tc is last:  # horizontal merge repeats the same cell
                continue
            last = c._tc
            cells.append(c.text.strip())
        rows.append(cells)
    return rows


def inventory(docx_path: Path) -> dict:
    doc = Document(str(docx_path))
    body = doc.element.body
    paras = [_para_info(p) for p in body.iter(f"{{{NS['w']}}}p")
             if not X(p, "ancestor::w:tbl")]
    tables = [_table_grid(t, doc) for t in body.iter(f"{{{NS['w']}}}tbl")
              if not X(t, "ancestor::w:tbl")]
    header_txt, footer_txt, page_field = [], [], False
    for s in doc.sections:
        for part, bucket in ((s.header, header_txt), (s.footer, footer_txt),
                             (s.first_page_header, header_txt), (s.first_page_footer, footer_txt)):
            try:
                el = part._element
            except Exception:
                continue
            bucket.append(" ".join(t.text or "" for t in el.iter(f"{{{NS['w']}}}t")))
            if X(el, ".//w:instrText[contains(., 'PAGE')] | .//w:fldSimple[contains(@w:instr, 'PAGE')]"):
                page_field = True
    all_text = " ".join(p["text"] for p in paras) + " " + " ".join(
        c for t in tables for r in t for c in r)
    return {
        "paragraphs": paras,
        "tables": tables,
        "omml": len(X(body, ".//m:oMath")),
        "omml_text": [" ".join(X(x, ".//m:t/text()")) for x in X(body, ".//m:oMath")],
        "images": len(X(body, ".//w:drawing[.//a:blip] | .//v:imagedata")),
        "native_charts": len(X(body, ".//c:chart")),
        "header": " ".join(header_txt).strip(),
        "footer": " ".join(footer_txt).strip(),
        "page_field": page_field,
        "columns": max([int(c) for c in X(body, ".//w:sectPr/w:cols/@w:num")] or [1]),
        "text": all_text,
        "numbers": numbers(all_text + " " + " ".join(header_txt + footer_txt)),
    }


# ── benchmark scoring against known truth ──────────────────────────────────
def _best_para(text: str, paras: list[dict]) -> tuple[int, dict | None]:
    best, hit = 0, None
    for p in paras:
        s = _ratio(norm(text), norm(p["text"]))
        if s > best:
            best, hit = s, p
    return best, hit


def _table_match(rows: list[list[str]], grids: list[list[list[str]]]) -> dict:
    want = [[norm(c) for c in r] for r in rows]
    best = {"found": 0.0, "cell_f1": 0.0, "rows_exact": 0.0, "rows_reversed": 0.0, "shape_ok": False}
    for g in grids:
        got = [[norm(c) for c in r] for r in g]
        flat_w, flat_g = [c for r in want for c in r if c], [c for r in got for c in r if c]
        if not flat_g:
            continue
        pool, hit = list(flat_g), 0
        for c in flat_w:
            if c in pool:
                pool.remove(c)
                hit += 1
        p, r = hit / len(flat_g), hit / len(flat_w)
        f1 = 0 if hit == 0 else 2 * p * r / (p + r)
        exact = sum(1 for wr in want if wr in got) / len(want)
        rev = sum(1 for wr in want if wr[::-1] in got and wr != wr[::-1]) / len(want)
        if f1 > best["cell_f1"]:
            best = {"found": 1.0, "cell_f1": round(f1, 3), "rows_exact": round(exact, 3),
                    "rows_reversed": round(rev, 3),
                    "shape_ok": len(got) == len(want) and all(len(a) == len(b) for a, b in zip(got, want))}
    return best


def truth_score(inv: dict, truth: dict) -> dict:
    """Per-element results and the concrete misses, against the source's truth."""
    res: dict = {"elements": [], "misses": []}
    pictures_needed = 0
    truth_numbers: list[str] = []
    for el in truth["elements"]:
        t = el["type"]
        r = {"type": t}
        if t in ("title", "heading", "paragraph", "caption", "list_item"):
            score, hit = _best_para(el["text"], inv["paragraphs"])
            r["found"] = score >= 85
            r["text_sim"] = score
            if t in ("title", "heading"):
                r["kept_as_heading"] = bool(hit and r["found"] and hit["heading"])
            if t == "list_item":
                r["kept_as_list"] = bool(hit and r["found"] and hit["list"])
            truth_numbers += numbers(el["text"])
        elif t in ("header", "footer"):
            part = inv[t]
            r["in_header_footer_part"] = _partial_ratio(norm(el["text"]), norm(part)) >= 85
            r["found"] = r["in_header_footer_part"] or _partial_ratio(
                norm(el["text"]), norm(inv["text"])) >= 85
            if el.get("page_number"):
                r["page_field"] = inv["page_field"]
            truth_numbers += numbers(el["text"])
        elif t == "table":
            r.update(_table_match(el["rows"], inv["tables"]))
            truth_numbers += [n for row in el["rows"] for c in row for n in numbers(c)]
        elif t == "formula":
            r["found"] = None  # counted below
        elif t in ("chart", "logo", "stamp"):
            pictures_needed += 1
            r["found"] = None
        elif t == "infographic_cards":
            txt = norm(inv["text"])
            got = sum(1 for num, label in el["cards"] if norm(num) in txt and norm(label) in txt)
            r["found"] = got / len(el["cards"])
            truth_numbers += [n for num, _ in el["cards"] for n in numbers(num)]
        res["elements"].append(r)
        if r.get("found") is False or r.get("found") == 0.0:
            res["misses"].append(f"missing {t}: {el.get('text', '')[:50]}")
        for flag in ("kept_as_heading", "kept_as_list", "in_header_footer_part", "page_field"):
            if r.get(flag) is False and r.get("found"):
                res["misses"].append(f"{t} lost its {flag.replace('_', ' ')}: {el.get('text', '')[:40]}")
        if t == "table" and r.get("rows_reversed", 0) > 0:
            res["misses"].append(f"table columns reversed in {r['rows_reversed']:.0%} of rows")
    n_formula = sum(1 for e in truth["elements"] if e["type"] == "formula")
    res["formulas"] = {"expected": n_formula, "omml": inv["omml"]}
    if n_formula and inv["omml"] < n_formula:
        res["misses"].append(f"equations: {inv['omml']} real of {n_formula}")
    res["pictures"] = {"expected": pictures_needed, "found": inv["images"],
                       "native_charts": inv["native_charts"]}
    if inv["images"] + inv["native_charts"] < pictures_needed:
        res["misses"].append(f"pictures/charts: {inv['images'] + inv['native_charts']} of {pictures_needed}")
    got = list(inv["numbers"])
    missing = []
    for n in truth_numbers:
        if n in got:
            got.remove(n)
        else:
            missing.append(n)
    res["numbers"] = {"expected": len(truth_numbers), "missing": missing,
                      "recall": round(1 - len(missing) / max(1, len(truth_numbers)), 3)}
    if missing:
        res["misses"].append(f"numbers missing or changed: {missing[:8]}")
    return res


# ── rendering ──────────────────────────────────────────────────────────────
def render_pages(docx_path: Path, dpi: int = 150) -> list[Image.Image]:
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["soffice", f"-env:UserInstallation=file://{tmp}/u", "--headless",
                        "--convert-to", "pdf", "--outdir", tmp, str(docx_path)],
                       check=True, capture_output=True, timeout=240)
        pdf = Path(tmp) / (docx_path.stem + ".pdf")
        doc = pymupdf.open(pdf)
        return [Image.open(BytesIO(p.get_pixmap(dpi=dpi).tobytes("png"))).convert("RGB")
                for p in doc]


# ── VLM judge (reference-free) ─────────────────────────────────────────────
JUDGE_PROMPT = """You check a document conversion. LEFT: the original page. RIGHT: the page
rebuilt as an editable Word file. List every difference that matters to a reader who
wants the Word file to be the same document:
- missing or extra text, headings, list items, header/footer, page numbers
- any changed number, date or code (even one digit)
- tables: missing rows/cells, merged cells lost, columns in a different order
- equations missing or turned into broken text
- pictures, logos, stamps, charts missing
- elements in a clearly different place or order
- a title or heading shown as ordinary body text (or body text shown as a heading)
Ignore font face, exact spacing, colors and line breaks inside a paragraph.
Return only JSON: {"differences": [{"kind": "missing|extra|number|text|table|equation|picture|order|header_footer",
"what": "short description quoting the original", "severity": "major|minor"}], "verdict": "same|close|different"}"""


def side_by_side(src: Image.Image, out: Image.Image, height: int = 1600) -> bytes:
    def fit(im):
        im = im.copy()
        im.thumbnail((10_000, height))
        return im

    a, b = fit(src), fit(out)
    canvas = Image.new("RGB", (a.width + b.width + 30, max(a.height, b.height)), "white")
    canvas.paste(a, (0, 0))
    canvas.paste(b, (a.width + 30, 0))
    for y in range(0, canvas.height, 2):
        canvas.putpixel((a.width + 15, y), (255, 0, 0))
    buf = BytesIO()
    canvas.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def judge(src: Image.Image, out: Image.Image | None, model: str) -> dict:
    if out is None:
        return {"differences": [{"kind": "missing", "what": "whole page missing", "severity": "major"}],
                "verdict": "different"}
    url = f"http://{os.environ['OMNI_IP']}:20128/v1/chat/completions"
    img = base64.b64encode(side_by_side(src, out)).decode()
    body = {"model": model, "temperature": 0.01, "max_tokens": 3000, "messages": [
        {"role": "user", "content": [
            {"type": "text", "text": JUDGE_PROMPT},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + img}}]}]}
    r = httpx.post(url, json=body, headers={"Authorization": f"Bearer {os.environ['OMNI_KEY']}"},
                   timeout=300)
    r.raise_for_status()
    text = r.json()["choices"][0]["message"]["content"] or ""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else {"differences": [], "verdict": "unparsed", "raw": text[:300]}
    except json.JSONDecodeError:
        return {"differences": [], "verdict": "unparsed", "raw": text[:300]}
