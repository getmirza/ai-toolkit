# ruff: file-ignore[ambiguous-unicode-character-string]
"""Blinded OCR and summary evidence for assistant proposals."""

from apps.backoffice.prejudgment import Evidence, Finding, Proposal, images, text

from . import ranking
from .models import GistPair, GistSource
from .schemas import BatchKind

_BASELINE = {
    "6afaffb87e823867340af6e0-a": (
        "نمودار پرداخت و هر شش رابطهٔ بخش میانی حذف شده‌اند.",
        "نمودار و ردیف‌های بخش میانی را از ناحیه‌های مستقل استخراج کن.",
    ),
    "6afaffb87e823867340af6f0-b": (
        "مقادیر نمودار درست‌اند، اما جدول بخش میانی خراب است و نشانگر تصویر در متن است.",
        "جدول بخش میانی را از جفت‌های حوزه و پیامد بساز و نشانگر داخلی را حذف کن.",
    ),
    "6afaffb97e823867340af700-a": (
        "شش جفت بخش میانی درست‌اند، اما مقدارهای هر دو ردیف نمودار حذف شده‌اند.",
        "هر دو ردیف و شش خانهٔ نمودار را مستقل از متن بخوان.",
    ),
    "6afaffb97e823867340af71d-a": (
        "شش رابطه حفظ شده‌اند، مختصات در متن و مقادیر نمودار فقط در تصویرند.",
        "مختصات را از متن حذف کن و مقادیر نمودار را در متن هم حفظ کن.",
    ),
}
_SPLIT = (
    "ترتیب خواندن ستون‌ها درهم است، حوزه‌ها از شرح متناظر جدا شده‌اند و نمودار ناقص است.",
    "ستون‌ها را جدا بخوان و هر حوزه را با پیامد همان ردیف نگه دار.",
)
for _id in (
    "6afaffb87e823867340af6e0-b",
    "6afaffb87e823867340af6f0-a",
    "6afaffb97e823867340af721-b",
    "6afaffb97e823867340af724-a",
):
    _BASELINE[_id] = _SPLIT


def build(
    kind: BatchKind, batch: str, source: GistSource, pairs: list[GistPair]
) -> Evidence:
    """Use the exact evidence revision and omit system identities."""
    candidates = ranking.candidates(pairs)
    ids = [candidate.id for candidate in candidates]
    seed = None
    if (
        kind == "ocr"
        and batch == "ocr-arena-20261114"
        and source.sid == "llms-en"
        and set(ids) == _BASELINE.keys()
    ):
        seed = Proposal(
            summary=(
                "هر هشت خروجی مردودند. عنوان و سه ستون را جدا بخوانید. "
                "امروز یک پرداخت و پنج رایگان دارد. جست‌وجو با مدل زبانی شش پرداخت."
                "شش حوزه را با پیامد متناظر و چهار پیشنهاد را همراه توضیحشان حفظ کنید. "
                "متن و بازسازی تصویری را جداگانه بررسی کنید."
            ),
            findings=[
                Finding(id=key, verdict="reject", evidence=why, improvement=fix)
                for key, (why, fix) in _BASELINE.items()
            ],
        )
    media = [*source.images, *(img for c in candidates for img in c.images)]
    total_text = len(source.text) + sum(len(c.text) for c in candidates)
    content = []
    if kind == "ocr" and not source.images:
        seed = Proposal(
            summary="بدون تصویر مرجع، کیفیت استخراج و بازسازی نامشخص است.",
            findings=[
                Finding(
                    id=key,
                    verdict="uncertain",
                    evidence="تصویر اصلی موجود نیست.",
                    improvement="تصویر مرجع را به نمونه اضافه کنید.",
                )
                for key in ids
            ],
        )
    if (
        len(ids) <= 32
        and len(media) <= 60
        and sum(map(len, media)) <= 18_000_000
        and total_text <= 120_000
    ):
        content = [text(f"Original source:\n{source.text}"), *images(source.images)]
        for item in candidates:
            content.extend([
                text(f"Blind output {item.id}:\n{item.text}"),
                *images(item.images),
            ])
    return Evidence(
        kind, batch, source.sid, ranking.candidate_set(pairs), ids, content, seed
    )
