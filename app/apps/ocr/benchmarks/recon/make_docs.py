"""
Build synthetic source Word documents whose content is known exactly.

Each document is written from a spec (list of blocks); the spec is saved as
truth.json next to source.docx, and LibreOffice renders source.pdf plus one
PNG per page. Equations are real OMML (ai-toolkit's latex_to_omml), charts
are pictures drawn from known data, RTL paragraphs and tables are real bidi.

usage (prod venv, from <ai-toolkit worktree>/app): make_docs.py <out_dir>
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pymupdf
from docx import Document
from docx.enum.section import WD_ORIENT  # ruff: ignore[unused-import]
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

sys.path.insert(0, os.getcwd())
from apps.ocr.document_intelligence.latex_omml import latex_to_omml

FONT = "Vazirmatn"  # tables, captions and English text
# Fonts by role, as Persian office documents use them. Size and bold are set
# for both scripts: Word and LibreOffice draw Persian runs with szCs/bCs, so
# setting only sz/b left every Persian title at 11pt regular (2026-10-30).
FA_BODY_FONT = "B Nazanin"
FA_TITLE_FONT = "B Titr"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "ocr-bench" / "recon"


# ── low-level helpers ──────────────────────────────────────────────────────
def _rtl_para(p, rtl: bool, font: str = FONT, size: int | None = None,
              bold: bool = False) -> None:
    ppr = p._p.get_or_add_pPr()
    if rtl:
        ppr.append(OxmlElement("w:bidi"))
    for r in p.runs:
        rpr = r._r.get_or_add_rPr()
        fonts = OxmlElement("w:rFonts")
        for k in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            fonts.set(qn(k), font)
        rpr.append(fonts)
        if bold:
            rpr.append(OxmlElement("w:b"))
            rpr.append(OxmlElement("w:bCs"))
        if size:
            for tag in ("w:sz", "w:szCs"):
                el = OxmlElement(tag)
                el.set(qn("w:val"), str(size * 2))
                rpr.append(el)
        if rtl:
            rpr.append(OxmlElement("w:rtl"))


def role_font(rtl: bool, size: int, bold: bool) -> str:
    """The font a document of this kind uses for a run of this size and weight."""
    if not rtl:
        return FONT
    return FA_TITLE_FONT if bold and size >= 13 else FA_BODY_FONT


def para(doc_or_cell, text: str, rtl: bool, size: int = 11, bold: bool = False,
         style: str | None = None):
    p = doc_or_cell.add_paragraph(style=style) if style else doc_or_cell.add_paragraph()
    p.add_run(text)
    _rtl_para(p, rtl, role_font(rtl, size, bold), size, bold)
    return p


def table(doc, rows: list[list[str]], rtl: bool, merge: list[tuple] = (), shade_header=True,
          col_cm: float | None = None):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    if col_cm:
        t.autofit = False
        for row in t.rows:
            for c in row.cells:
                c.width = Cm(col_cm)
    if rtl:
        t._tbl.tblPr.append(OxmlElement("w:bidiVisual"))
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.paragraphs[0].text = ""
            r = cell.paragraphs[0].add_run(val)
            r.font.size = Pt(10)
            r.bold = i == 0
            _rtl_para(cell.paragraphs[0], rtl)
            if i == 0 and shade_header:
                cell._tc.get_or_add_tcPr().append(
                    parse_xml(f'<w:shd {nsdecls("w")} w:fill="D9E2F3"/>'))
    for (r0, c0, r1, c1) in merge:
        t.cell(r0, c0).merge(t.cell(r1, c1))
    return t


def equation(doc, latex: str) -> None:
    p = doc.add_paragraph()
    p._p.append(parse_xml(f"<m:oMathPara {nsdecls('m')}>{latex_to_omml(latex)}</m:oMathPara>"))


def picture(doc, png: bytes, width_cm: float) -> None:
    doc.add_picture(BytesIO(png), width=Cm(width_cm))


def bar_chart(labels, values, title) -> bytes:
    fig, ax = plt.subplots(figsize=(5, 2.6), dpi=150)
    ax.bar(labels, values, color="#4472C4")
    for i, v in enumerate(values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=8)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def logo_png(text: str, color: str) -> bytes:
    fig, ax = plt.subplots(figsize=(1.6, 0.8), dpi=150)
    ax.set_axis_off()
    ax.add_patch(plt.Circle((0.2, 0.5), 0.18, color=color))
    ax.text(0.45, 0.5, text, fontsize=12, va="center", color=color, weight="bold")
    ax.set_xlim(0, 1.6)
    ax.set_ylim(0, 1)
    buf = BytesIO()
    fig.savefig(buf, format="png", transparent=False)
    plt.close(fig)
    return buf.getvalue()


def header_footer(doc, header: str, footer: str, rtl: bool) -> None:
    sec = doc.sections[0]
    hp = sec.header.paragraphs[0]
    hp.text = header
    _rtl_para(hp, rtl)
    fp = sec.footer.paragraphs[0]
    fp.text = footer + " "
    _rtl_para(fp, rtl)
    # page number field
    run = fp.add_run()
    for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            fc = OxmlElement("w:fldChar")
            fc.set(qn("w:fldCharType"), tag)
            run._r.append(fc)
        else:
            it = OxmlElement("w:instrText")
            it.text = text
            run._r.append(it)


def two_columns(doc) -> None:
    cols = doc.sections[0]._sectPr.xpath("./w:cols")
    col = cols[0] if cols else OxmlElement("w:cols")
    col.set(qn("w:num"), "2")
    col.set(qn("w:space"), "720")
    if not cols:
        doc.sections[0]._sectPr.append(col)


# ── documents ──────────────────────────────────────────────────────────────
def doc_fa_report():
    d, truth = Document(), []
    header_footer(d, "شرکت داده‌پردازان آرکان — گزارش داخلی", "صفحه", True)
    truth += [{"type": "header", "text": "شرکت داده‌پردازان آرکان — گزارش داخلی"},
              {"type": "footer", "text": "صفحه", "page_number": True}]
    t = "گزارش عملکرد فصل تابستان ۱۴۰۴"
    para(d, t, True, 18, True); truth.append({"type": "title", "text": t})
    body = ("در این فصل حجم سفارش‌ها نسبت به فصل قبل ۱۴٫۲ درصد رشد داشت و میانگین زمان تحویل "
            "از ۳٫۴ روز به ۲٫۹ روز کاهش یافت. هزینه‌ی هر سفارش ۴۱۲٬۰۰۰ ریال ثبت شد.")
    para(d, body, True); truth.append({"type": "paragraph", "text": body})
    h = "شاخص‌های کلیدی"
    para(d, h, True, 14, True); truth.append({"type": "heading", "text": h})
    rows = [["شاخص", "بهار", "تابستان", "تغییر"],
            ["سفارش‌های ارسال‌شده", "۴۸٬۲۱۰", "۵۵٬۰۰۴", "+۱۴٫۱٪"],
            ["تحویل به‌موقع", "۹۲٫۳٪", "۹۴٫۸٪", "+۲٫۵"],
            ["نرخ مرجوعی", "۳٫۱٪", "۲٫۶٪", "-۰٫۵"],
            ["هزینه‌ی هر سفارش (ریال)", "۴۳۸٬۵۰۰", "۴۱۲٬۰۰۰", "-۶٫۰٪"]]
    table(d, rows, True); truth.append({"type": "table", "rows": rows, "rtl": True})
    chart_vals = [120, 340, 275, 410]
    png = bar_chart(["Q1", "Q2", "Q3", "Q4"], chart_vals, "Orders (thousand)")
    picture(d, png, 12); truth.append({"type": "chart", "data": dict(zip(["Q1", "Q2", "Q3", "Q4"], chart_vals))})
    cap = "نمودار ۱: سفارش‌ها به تفکیک فصل (هزار)"
    para(d, cap, True, 9); truth.append({"type": "caption", "text": cap})
    for item in ["افتتاح دو انبار جدید در شیراز و تبریز", "کاهش ۸ درصدی هزینه‌ی حمل",
                 "راه‌اندازی پیگیری لحظه‌ای مرسوله"]:
        para(d, item, True, style="List Bullet"); truth.append({"type": "list_item", "text": item})
    return d, truth


def doc_fa_math():
    d, truth = Document(), []
    t = "جزوه‌ی ریاضی ۲ — معادله‌ی درجه دوم"
    para(d, t, True, 16, True); truth.append({"type": "title", "text": t})
    p1 = "ریشه‌های معادله‌ی درجه دوم با ضرایب حقیقی از رابطه‌ی زیر به دست می‌آیند:"
    para(d, p1, True); truth.append({"type": "paragraph", "text": p1})
    for latex in [r"x=\frac{-b\pm\sqrt{b^{2}-4ac}}{2a}",
                  r"\int_{0}^{1} x^{2}\,dx=\frac{1}{3}",
                  r"\sum_{k=1}^{n} k=\frac{n(n+1)}{2}",
                  r"A=\begin{bmatrix}1 & 2\\3 & 4\end{bmatrix}"]:
        equation(d, latex); truth.append({"type": "formula", "latex": latex})
    p2 = "مثال: برای a=2 و b=-3 و c=1 دلتا برابر ۱ است و ریشه‌ها ۱ و ۰٫۵ هستند."
    para(d, p2, True); truth.append({"type": "paragraph", "text": p2})
    return d, truth


def doc_en_twocol():
    d, truth = Document(), []
    t = "Edge Caching for Low-Bandwidth Regions"
    para(d, t, False, 18, True); truth.append({"type": "title", "text": t})
    two_columns(d)
    paras = [
        ("heading", "1. Introduction"),
        ("paragraph", "Median page weight grew to 2.31 MB in 2025 while 38.6% of users in the "
                      "study region stayed below 1.5 Mbps. We measure a cache that cuts transfer by 41%."),
        ("heading", "2. Method"),
        ("paragraph", "We replayed 12,480 sessions against three cache sizes (64, 256 and 1024 MB) "
                      "and recorded hit ratio and p95 latency for each run."),
    ]
    for typ, text in paras:
        para(d, text, False, 13 if typ == "heading" else 10, typ == "heading")
        truth.append({"type": typ, "text": text})
    rows = [["Cache", "Hit ratio", "p95 (ms)"], ["64 MB", "0.42", "811"],
            ["256 MB", "0.67", "540"], ["1024 MB", "0.81", "377"]]
    table(d, rows, False, col_cm=2.4); truth.append({"type": "table", "rows": rows, "rtl": False})
    vals = [811, 540, 377]
    picture(d, bar_chart(["64", "256", "1024"], vals, "p95 latency (ms)"), 7.5)
    truth.append({"type": "chart", "data": dict(zip(["64", "256", "1024"], vals))})
    return d, truth


def doc_fa_letter():
    d, truth = Document(), []
    picture(d, logo_png("ARKAN", "#2F5597"), 3.5); truth.append({"type": "logo"})
    for text in ["شماره: ۱۴۰۴/۵۵۱/د", "تاریخ: ۱۴۰۴/۰۸/۰۷", "پیوست: ندارد"]:
        para(d, text, True, 10); truth.append({"type": "paragraph", "text": text})
    t = "موضوع: درخواست تمدید قرارداد پشتیبانی"
    para(d, t, True, 13, True); truth.append({"type": "heading", "text": t})
    body = ("احتراماً، با توجه به پایان مدت قرارداد شماره‌ی ۹۸-۲۲۱۰ در تاریخ ۱۴۰۴/۰۹/۳۰، خواهشمند است "
            "نسبت به تمدید آن برای مدت ۱۲ ماه با مبلغ ماهانه‌ی ۱۸۵٬۰۰۰٬۰۰۰ ریال اقدام فرمایید.")
    para(d, body, True); truth.append({"type": "paragraph", "text": body})
    rows = [["تهیه‌کننده", "تأییدکننده", "تصویب‌کننده"], ["مدیر فنی", "معاون مالی", "مدیرعامل"], ["", "", ""]]
    table(d, rows, True); truth.append({"type": "table", "rows": rows, "rtl": True})
    picture(d, logo_png("STAMP", "#C00000"), 3); truth.append({"type": "stamp"})
    return d, truth


def doc_en_finance():
    d, truth = Document(), []
    header_footer(d, "Northwind Ltd — Annual Accounts 2025", "Page", False)
    truth += [{"type": "header", "text": "Northwind Ltd — Annual Accounts 2025"},
              {"type": "footer", "text": "Page", "page_number": True}]
    t = "Statement of Profit or Loss"
    para(d, t, False, 16, True); truth.append({"type": "title", "text": t})
    rows = [["Line item", "2025", "2024"]]
    import random
    rnd = random.Random(7)
    items = ["Revenue", "Cost of sales", "Gross profit", "Distribution costs", "Administrative expenses",
             "Other income", "Operating profit", "Finance income", "Finance costs", "Profit before tax",
             "Income tax", "Profit for the year"]
    for k in range(3):
        for it in items:
            a, b = rnd.randint(1000, 99999), rnd.randint(1000, 99999)
            neg = it in ("Cost of sales", "Distribution costs", "Administrative expenses",
                         "Finance costs", "Income tax")
            fa = f"({a:,})" if neg else f"{a:,}"
            fb = f"({b:,})" if neg else f"{b:,}"
            rows.append([f"{it} {'' if k == 0 else f'— segment {k}'}".strip(), fa, fb])
    tbl = table(d, rows, False)
    trpr = tbl.rows[0]._tr.get_or_add_trPr()
    trpr.append(OxmlElement("w:tblHeader"))
    truth.append({"type": "table", "rows": rows, "rtl": False, "spans_pages": True})
    return d, truth


def doc_fa_infographic():
    d, truth = Document(), []
    t = "اینفوگرافی: مصرف آب در خانه"
    para(d, t, True, 20, True); truth.append({"type": "title", "text": t})
    cards = [["۳۸٪", "حمام و دوش"], ["۲۵٪", "سیفون"], ["۱۶٪", "شست‌وشوی ظرف"], ["۱۱٪", "لباسشویی"]]
    tbl = d.add_table(rows=2, cols=4)
    tbl._tbl.tblPr.append(OxmlElement("w:bidiVisual"))
    colors = ["2E75B6", "70AD47", "FFC000", "C00000"]
    for j, (num, label) in enumerate(cards):
        for i, (txt, size) in enumerate(((num, 28), (label, 11))):
            cell = tbl.cell(i, j)
            cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{colors[j]}"/>'))
            r = cell.paragraphs[0].add_run(txt)
            r.font.size = Pt(size)
            r.bold = True
            r.font.color.rgb = RGBColor(255, 255, 255)
            _rtl_para(cell.paragraphs[0], True)
    truth.append({"type": "infographic_cards", "cards": cards})
    vals = [38, 25, 16, 11, 10]
    picture(d, bar_chart(["Bath", "Toilet", "Dishes", "Laundry", "Other"], vals, "Share of use (%)"), 12)
    truth.append({"type": "chart", "data": dict(zip(["Bath", "Toilet", "Dishes", "Laundry", "Other"], vals))})
    tip = "با نصب سردوش کم‌مصرف تا ۴۰ لیتر در روز صرفه‌جویی کنید."
    para(d, tip, True, 12, True); truth.append({"type": "paragraph", "text": tip})
    return d, truth


DOCS = {"fa-report": doc_fa_report, "fa-math": doc_fa_math, "en-twocol": doc_en_twocol,
        "fa-letter": doc_fa_letter, "en-finance": doc_en_finance, "fa-infographic": doc_fa_infographic}


def add_text_styles(doc, truth: list[dict]) -> None:
    """Add font, size (pt) and bold to every text element of truth, from the document."""
    runs = {}
    for paragraph in doc.paragraphs:
        rpr = paragraph.runs[0]._r.rPr if paragraph.runs else None
        if rpr is None:
            continue
        fonts = rpr.find(qn("w:rFonts"))
        size = rpr.find(qn("w:szCs"))
        runs[paragraph.text] = {
            "font": fonts.get(qn("w:cs")) if fonts is not None else None,
            "size": int(size.get(qn("w:val"))) / 2 if size is not None else None,
            "bold": rpr.find(qn("w:bCs")) is not None,
        }
    for el in truth:
        if el["type"] in ("title", "heading", "paragraph", "caption", "list_item"):
            el.update(runs.get(el.get("text"), {}))


def render(docx_path: Path) -> list[Path]:
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir",
                    str(docx_path.parent), str(docx_path)], check=True, capture_output=True,
                   timeout=180)
    pdf = docx_path.with_suffix(".pdf")
    pages = []
    doc = pymupdf.open(pdf)
    for i, page in enumerate(doc):
        p = docx_path.parent / f"{docx_path.stem}-p{i + 1}.png"
        page.get_pixmap(dpi=150).save(p)
        pages.append(p)
    return pages


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, build in DOCS.items():
        folder = OUT / name
        folder.mkdir(exist_ok=True)
        doc, truth = build()
        add_text_styles(doc, truth)
        doc.save(folder / "source.docx")
        pages = render(folder / "source.docx")
        (folder / "truth.json").write_text(json.dumps(
            {"elements": truth, "pages": len(pages)}, ensure_ascii=False, indent=1))
        print(name, len(truth), "elements,", len(pages), "pages")


if __name__ == "__main__":
    main()
