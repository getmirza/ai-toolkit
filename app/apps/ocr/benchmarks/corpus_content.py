"""
Fixed synthetic corpus content for the OCR benchmark.

Each item is defined as structured data; the same data produces both the
rendered PDF and the ground-truth text/markdown, so ground truth is exact by
construction. Persian text uses Vazirmatn (OFL); Latin falls back to DejaVu.
"""

from __future__ import annotations

from typing import Any

# Block kinds: heading1/2/3, paragraph, bullet_list, numbered_list, table,
# footer. Tables are lists of rows of cell strings; first row is the header.

EN_DIGITAL_REPORT_PAGES: list[list[dict[str, Any]]] = [
    [
        {"kind": "heading1", "text": "Quarterly Operations Report"},
        {
            "kind": "paragraph",
            "text": (
                "This report summarizes the operational performance of the "
                "fulfillment network for the second quarter. Overall volume grew "
                "by 14 percent while the average handling time dropped from 3.4 "
                "to 2.9 hours across regional hubs."
            ),
        },
        {"kind": "heading2", "text": "Key Metrics"},
        {
            "kind": "table",
            "rows": [
                ["Metric", "Q1", "Q2", "Change"],
                ["Orders shipped", "48,210", "55,004", "+14.1%"],
                ["On-time delivery", "92.3%", "94.8%", "+2.5 pts"],
                ["Return rate", "3.1%", "2.6%", "-0.5 pts"],
                ["Cost per order", "$4.12", "$3.87", "-6.1%"],
            ],
        },
        {"kind": "heading2", "text": "Regional Highlights"},
        {
            "kind": "bullet_list",
            "items": [
                "The northern hub exceeded its capacity plan by 8 percent.",
                "Two new cross-dock facilities came online in April.",
                "Carrier on-time performance improved for the third quarter in a row.",
            ],
        },
        {
            "kind": "paragraph",
            "text": (
                "Customer satisfaction surveys returned a net promoter score of "
                "61, up from 57 in the previous quarter. Support tickets per "
                "thousand orders fell from 12.4 to 10.9."
            ),
        },
        {"kind": "footer", "text": "Page 1 of 2 - Confidential"},
    ],
    [
        {"kind": "heading1", "text": "Risk Register and Mitigations"},
        {
            "kind": "paragraph",
            "text": (
                "The register below tracks the top operational risks for the "
                "next quarter. Each risk is reviewed weekly by the operations "
                "council and assigned a named owner."
            ),
        },
        {
            "kind": "table",
            "rows": [
                ["Risk", "Likelihood", "Impact", "Owner"],
                ["Carrier capacity shortfall", "Medium", "High", "A. Reyes"],
                ["Warehouse staffing gap", "High", "Medium", "M. Chen"],
                ["Peak-season demand spike", "Medium", "Medium", "L. Ortiz"],
            ],
        },
        {"kind": "heading2", "text": "Mitigation Plan"},
        {
            "kind": "numbered_list",
            "items": [
                "Secure standby carrier contracts before the peak window.",
                "Cross-train 40 warehouse associates across two shifts.",
                "Pre-stage packaging supplies at the two new cross-docks.",
            ],
        },
        {
            "kind": "paragraph",
            "text": (
                "Budget variance for mitigation activities is projected at 2.3 "
                "percent of quarterly operating expense, within the approved "
                "contingency envelope."
            ),
        },
        {"kind": "footer", "text": "Page 2 of 2 - Confidential"},
    ],
]

FA_DIGITAL_MEDICAL_PAGES: list[list[dict[str, Any]]] = [
    [
        {"kind": "heading1", "text": "گزارش ویزیت اولیه"},
        {
            "kind": "paragraph",
            "text": (
                "بیمار خانمی ۴۲ ساله است که با شکایت خستگی مزمن و سردرد "
                "مقطعی مراجعه کرده است. علائم از حدود سه ماه پیش آغاز شده و "
                "به‌تدریج تشدید شده است. سابقه فشار خون در خانواده درجه یک "
                "گزارش شده است."
            ),
        },
        {"kind": "heading2", "text": "معاینه بالینی"},
        {
            "kind": "paragraph",
            "text": (
                "فشار خون ۱۲۵ بر ۸۰ میلی‌متر جیوه و نبض ۷۸ ضربه در دقیقه و "
                "منظم ثبت شد. شاخص توده بدنی ۲۶٫۴ محاسبه گردید. در معاینه "
                "قلب و ریه شواهدی از ناهنجاری مشاهده نشد. آزمایش HbA1c برابر "
                "۵٫۹ درصد گزارش شده است."
            ),
        },
        {"kind": "heading2", "text": "داروهای فعلی"},
        {
            "kind": "bullet_list",
            "items": [
                "لوزارتان ۲۵ میلی‌گرم، روزانه یک قرص",
                "متفورمین ۵۰۰ میلی‌گرم، دو بار در روز",
                "قرص مکمل ویتامین D، هفته‌ای یک بار",
            ],
        },
        {"kind": "footer", "text": "صفحه ۱ از ۲ - پرونده شماره ۴۵۲۱"},
    ],
    [
        {"kind": "heading1", "text": "نتایج آزمایش‌ها و برنامه درمان"},
        {
            "kind": "table",
            "rows": [
                ["آزمایش", "نتیجه", "دامنه مرجع"],
                ["هموگلوبین", "۱۳٫۲", "۱۲ تا ۱۵"],
                ["قند خون ناشتا", "۱۰۸", "۷۰ تا ۱۰۰"],
                ["TSH", "۲٫۱", "۰٫۴ تا ۴٫۰"],
                ["کلسترول بد LDL", "۱۱۹", "کمتر از ۱۰۰"],
            ],
        },
        {"kind": "heading2", "text": "برنامه پیگیری"},
        {
            "kind": "numbered_list",
            "items": [
                "کنترل مجدد فشار خون پس از دو هفته",
                "آزمایش قند خون دوماهه در آزمایشگاه طرف قرارداد",
                "ارجاع به برنامه تغذیه در صورت عدم پاسخ کافی",
            ],
        },
        {
            "kind": "paragraph",
            "text": (
                "بیمار توصیه شد روزانه حداقل سی دقیقه پیاده‌روی کند و مصرف "
                "نمک را به کمتر از پنج گرم در روز کاهش دهد. MRI مغز در صورت "
                "ادامه سردرد درخواست خواهد شد."
            ),
        },
        {"kind": "footer", "text": "صفحه ۲ از ۲ - پرونده شماره ۴۵۲۱"},
    ],
]

FA_SCAN_CLINIC_PAGES: list[list[dict[str, Any]]] = [
    [
        {"kind": "heading1", "text": "نامه ارجاع به متخصص داخلی"},
        {
            "kind": "paragraph",
            "text": (
                "بدین‌وسیله خانم مریم رضایی ۵۶ ساله با سابقه دیابت نوع دو و "
                "کم‌کاری تیروئید جهت بررسی ادامه افت وزن بی‌دلیل به خدمت "
                "جنابعالی ارجاع می‌گردد. وزن بیمار در شش ماه گذشته ۸ کیلوگرم "
                "کاهش یافته است."
            ),
        },
        {
            "kind": "paragraph",
            "text": (
                "در آخرین آزمایش، قند خون ناشتا ۱۳۴ و هموگلوبین A1c برابر "
                "۷٫۸ درصد گزارش شده است. TSH بیمار ۵٫۶ و تحت لووتیروکسین "
                "۱۰۰ میکروگرم روزانه است. فشار خون امروز ۱۳۵ بر ۸۵ ثبت شد."
            ),
        },
        {
            "kind": "paragraph",
            "text": (
                "خواهشمند است پس از معاینه، نظر مساعد در مورد ادامه روند "
                "درمان فعلی یا تنظیم دوز داروها اعلام گردد."
            ),
        },
        {"kind": "footer", "text": "دکتر سعید کاظمی - متخصص پزشکی داخلی"},
    ],
]

FA_TABLE_INVOICE_PAGES: list[list[dict[str, Any]]] = [
    [
        {"kind": "heading1", "text": "صورت‌حساب خدمات آبان ۱۴۰۴"},
        {
            "kind": "paragraph",
            "text": (
                "مشخصات مشترک: شرکت مهندسی آرکان، شناسه ملی ۱۴۰۰۳۵۵۲۱۸۷، "
                "نشانی: تهران، خیابان ولیعصر، پلاک ۲۱۴۰"
            ),
        },
        {
            "kind": "table",
            "rows": [
                ["شرح خدمات", "تعداد", "بهای واحد (تومان)", "مبلغ (تومان)"],
                ["طراحی صفحات داشبورد", "۳", "۱۸٬۰۰۰٬۰۰۰", "۵۴٬۰۰۰٬۰۰۰"],
                ["پشتیبانی ماهانه سرور", "۱", "۹٬۵۰۰٬۰۰۰", "۹٬۵۰۰٬۰۰۰"],
                ["سئو و بهینه‌سازی", "۲", "۷٬۲۰۰٬۰۰۰", "۱۴٬۴۰۰٬۰۰۰"],
            ],
        },
        {
            "kind": "table",
            "rows": [
                ["جمع کل", "۷۷٬۹۰۰٬۰۰۰"],
                ["مالیات بر ارزش افزوده (۱۰٪)", "۷٬۷۹۰٬۰۰۰"],
                ["مبلغ قابل پرداخت", "۸۵٬۶۹۰٬۰۰۰"],
            ],
        },
        {
            "kind": "paragraph",
            "text": (
                "مهلت پرداخت تا ۳۰ آبان ۱۴۰۴ است. شماره پیگیری این "
                "صورت‌حساب ۹۹-۱۲۳۴۵ می‌باشد."
            ),
        },
        {"kind": "footer", "text": "امضای واحد مالی: M. Ahmadi"},
    ],
]

FA_MULTICOL_NEWS_PAGES: list[list[dict[str, Any]]] = [
    [
        {"kind": "heading1", "text": "خبرنامه فناوری - شماره ۴۲"},
        {"kind": "heading2", "text": "پردازنده‌های موبایلی جدید"},
        {
            "kind": "paragraph",
            "text": (
                "شرکت‌های بزرگ تراشه، نسل جدید پردازنده‌های موبایل را با "
                "فرآیند ۲ نانومتری معرفی کردند. مصرف انرژی تا ۲۵ درصد کاهش "
                "یافته و پردازش هوش مصنوعی روی دستگاه تا دو برابر سریع‌تر "
                "شده است."
            ),
        },
        {"kind": "heading2", "text": "بازار خودروهای برقی"},
        {
            "kind": "paragraph",
            "text": (
                "فروش جهانی خودروهای برقی در نیمه نخست امسال به ۹٫۲ میلیون "
                "دستگاه رسید. سهم چین از این بازار ۵۸ درصد است و اروپا با "
                "تأخیر در یارانه‌ها رشد کندتری را تجربه می‌کند."
            ),
        },
        {"kind": "heading2", "text": "استارتاپ‌های ایرانی"},
        {
            "kind": "paragraph",
            "text": (
                "سه استارتاپ ایرانی در حوزه سلامت دیجیتال موفق به جذب سرمایه "
                "شدند. بزرگ‌ترین دور، ۱۲ میلیون دلار برای پلتفرم نوبت‌دهی "
                "هوشمند بود که در ۱۹ شهر فعال است."
            ),
        },
        {"kind": "heading2", "text": "تقویم رویدادها"},
        {
            "kind": "bullet_list",
            "items": [
                "همایش ملی هوش مصنوعی، ۱۲ آذر، تهران",
                "نمایشگاه الکامپ، ۲۰ آبان، دائمی علوم",
                "کارگاه امنیت وب، ۵ آذر، آنلاین",
            ],
        },
    ],
]

EN_MULTICOL_PAPER_PAGES: list[list[dict[str, Any]]] = [
    [
        {"kind": "heading1", "text": "Efficient Retrieval for Low-Resource Languages"},
        {
            "kind": "paragraph",
            "text": (
                "Abstract. We study dense retrieval for low-resource languages "
                "under a strict token budget. We introduce a distilled encoder "
                "that matches 96 percent of teacher quality on Persian and "
                "Amharic benchmarks while running 3.1x faster on CPU."
            ),
        },
        {"kind": "heading2", "text": "Introduction"},
        {
            "kind": "paragraph",
            "text": (
                "Dense retrievers dominate high-resource benchmarks, yet their "
                "cost limits adoption for low-resource collections. Our "
                "approach distills a multilingual teacher into a compact "
                "student with vocabulary pruning and layer sharing."
            ),
        },
        {"kind": "heading2", "text": "Results"},
        {
            "kind": "table",
            "rows": [
                ["Model", "nDCG@10", "Latency (ms)"],
                ["Teacher (1.2B)", "0.512", "41"],
                ["Student (Ours)", "0.491", "13"],
                ["BM25 baseline", "0.402", "4"],
            ],
        },
        {
            "kind": "paragraph",
            "text": (
                "Ablations show vocabulary pruning contributes most of the "
                "speedup, while layer sharing preserves cross-lingual transfer."
            ),
        },
    ],
]

FA_COMPLEX_MIXED_PAGES: list[list[dict[str, Any]]] = [
    [
        {"kind": "heading1", "text": "دستورالعمل نگهداری تجهیزات اتاق سرور"},
        {
            "kind": "paragraph",
            "text": (
                "این دستورالعمل برای اپراتورهای شیفت دوم و سوم تدوین شده "
                "است و جایگزین نسخه ۳٫۱ سال گذشته می‌شود. مدل‌های تحت "
                "پوشش: DL380 Gen10 و R750xs."
            ),
        },
        {"kind": "heading2", "text": "بازدیدهای دوره‌ای"},
        {
            "kind": "table",
            "rows": [
                ["فعالیت", "تواتر", "مسئول"],
                ["بررسی دمای ورودی", "هر ۱۲ ساعت", "اپراتور شیفت"],
                ["تعویض فیلتر", "هر ۹۰ روز", "تیم نگهداری"],
                ["تست UPS", "هر ۳۰ روز", "تیم برق"],
            ],
        },
        {"kind": "heading2", "text": "مراحل خاموش‌کاری اضطراری"},
        {
            "kind": "numbered_list",
            "items": [
                "قطع تغذیه رک‌های A3 و A4 از پنل اصلی",
                "فعال‌سازی خروج اضطراری تهویه",
                "ثبت رویداد در دفتر ثبت و اطلاع به سرپرست",
            ],
        },
        {
            "kind": "paragraph",
            "text": (
                "در صورت مشاهده دمای بالای ۲۸ درجه سلسیوس به مدت بیش از "
                "پنج دقیقه، فرآیند P0 را فعال کنید."
            ),
        },
        {"kind": "footer", "text": "سند داخلی - نسخه ۳٫۲ - محرمانه"},
    ],
]

SYNTHETIC_ITEMS: list[dict[str, Any]] = [
    {
        "id": "en-digital-report",
        "kind": "digital_text",
        "language": "en",
        "pages": EN_DIGITAL_REPORT_PAGES,
    },
    {
        "id": "fa-digital-medical",
        "kind": "digital_text",
        "language": "fa",
        "pages": FA_DIGITAL_MEDICAL_PAGES,
    },
    {
        "id": "fa-scan-clinic",
        "kind": "scanned",
        "language": "fa",
        "pages": FA_SCAN_CLINIC_PAGES,
    },
    {
        "id": "fa-table-invoice",
        "kind": "tables",
        "language": "fa",
        "pages": FA_TABLE_INVOICE_PAGES,
    },
    {
        "id": "fa-multicol-news",
        "kind": "multi_column",
        "language": "fa",
        "pages": FA_MULTICOL_NEWS_PAGES,
    },
    {
        "id": "en-multicol-paper",
        "kind": "multi_column",
        "language": "en",
        "pages": EN_MULTICOL_PAPER_PAGES,
    },
    {
        "id": "fa-complex-mixed",
        "kind": "complex_layout",
        "language": "fa",
        "pages": FA_COMPLEX_MIXED_PAGES,
    },
]
