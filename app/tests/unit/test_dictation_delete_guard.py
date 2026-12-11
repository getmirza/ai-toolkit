"""The cleanup guard lets a spoken delete command do its work (owner, 7 Dec 2026) but still stops silent loss."""

import pytest

from apps.dictation.services import kept_enough_words, short_cleanup_ok

ALLOWED_SHORT = [
    # (what was said, what the cleanup returned)
    (
        "امروز رفتم بازار این جمله رو پاک کن فردا میرم تهران",
        "امروز رفتم بازار. فردا میرم تهران.",
    ),
    (
        "سلام وقت بخیر قیمت رو بنویس حذفش کن بعد بگو فردا میام",
        "سلام، وقت بخیر. بعد بگو فردا میام.",
    ),
    ("جلسه ساعت پنج است ولش کن ساعت شش است", "جلسه ساعت شش است."),
    ("جلسه ساعت پنج است بی‌خیال ساعت شش است", "جلسه ساعت شش است."),
    # two separate deletions, each with its own command
    ("الف ب ج این رو پاک کن د ه و اینم حذف کن ز", "الف ب ج د ه ز"),
    # the command dropped with a fresh paragraph still works (format commands are unchanged)
    (
        "فصل اول تمام شد پاراگراف جدید فصل دوم شروع شد",
        "فصل اول تمام شد\n\nفصل دوم شروع شد",
    ),
    # diacritics on the preceding word keep exact newline span offsets (F7)
    (
        "فصل اول تمام شد لطفاً پاراگراف جدید فصل دوم شروع شد",
        "فصل اول تمام شد لطفاً\n\nفصل دوم شروع شد",
    ),
    # script and number conversions with zero matching tokens must still pass
    ("ای پی آی", "API"),
    ("بیست و پنج", "۲۵"),
]

REJECTED_SHORT = [
    # words lost without any command
    (
        "امروز رفتم بازار و کلی خرید کردم فردا میرم تهران",
        "امروز رفتم بازار فردا میرم تهران",
    ),
    # «پاک کن» is an eraser here, not a command (including ZWNJ «پاک‌کن» and expanded prefixes)
    ("برای مدرسه یه پاک کن بخر و دفتر", "برای مدرسه دفتر"),
    ("امروز پاک‌کن خریدم و مداد و دفتر", "امروز دفتر"),
    ("دیروز تخته پاک کن و ماژیک خریدم", "دیروز ماژیک خریدم"),
    ("امروز شیشه پاک کن و دستمال خریدم", "امروز دستمال خریدم"),
    ("دیروز دو تا پاک کن آبی خریدم", "دیروز خریدم"),
    # a command in one place does not excuse a loss in another
    ("الف ب ج پاک کن د ه کلمه مهم و ز", "الف ب ج ه ز"),
    # post-command drop cap (+4 words after command end) (F5)
    ("الف ب ج پاک کن د ه و ز ح ط ی ک ل م", "الف ب ج"),
    # pure replace hallucination with zero matched words cannot be excused (F5)
    ("امروز به دفتر رفتم و همه چیز را چک کردم بیخیال", "اوکی"),
    # An order to the reader, and «بیخیال» as something said: content, no command.
    (
        "علی جان فایل‌های قدیمی رو از سرور پاک کن بعد به من خبر بده",
        "بعد به من خبر بده.",
    ),
    (
        "دیروز با رضا حرف زدم گفت امضا نمی‌کنه منم گفتم بیخیال فردا میرم دفترشون",
        "فردا میرم دفترشون.",
    ),
]


@pytest.mark.parametrize(("said", "cleaned"), ALLOWED_SHORT)
def test_executed_commands_are_allowed(said: str, cleaned: str) -> None:
    assert short_cleanup_ok(said, cleaned)


@pytest.mark.parametrize(("said", "cleaned"), REJECTED_SHORT)
def test_silent_loss_is_still_rejected(said: str, cleaned: str) -> None:
    assert not short_cleanup_ok(said, cleaned)


def test_long_text_and_part_parity_for_delete_commands() -> None:
    # F2: >= 20-word chunk / dictation where a delete command drops > 40% of the words
    dropped_clause = " ".join(f"اضافه{i}" for i in range(1, 22))
    said = (
        f"سلام مهندس فردا ساعت ده جلسه داریم {dropped_clause} این رو پاک کن لطفاً آماده باشید"
    )
    cleaned = "سلام مهندس، فردا ساعت ده جلسه داریم. لطفاً آماده باشید."
    assert kept_enough_words(said, cleaned)

    # Parity with client: format commands + delete command together, or heavy format commands alone
    with_format = (
        "سلام برای این مطلب دو تا موضوع داره یکی اینکه ببینیم چراییش رو چه شکلی می‌خوایم مطرح بکنیم "
        "پاراگراف دوم بنویس که چیستی موضوع رو هم باید باز کنیم یک پاراگراف سوم هم بذار چگونگیش رو هم بحث کنیم "
        "این جمله اضافه رو پاک کن"
    )
    with_format_clean = (
        "سلام، برای این مطلب دو تا موضوع داره.\n"
        "۱. اینکه ببینیم چراییش رو چه شکلی می‌خوایم مطرح بکنیم.\n"
        "۲. «چیستی» موضوع رو هم باید باز کنیم.\n"
        "۳. چگونگیش رو هم بحث کنیم."
    )
    assert kept_enough_words(with_format, with_format_clean)

    # Parity with client: >= 60% cut at end or missing middle fifth must still be rejected
    paras = [
        "سلام مهندس وقت بخیر می‌خواستم درباره جلسه دیروز با تیم فروش یک گزارش کوتاه بدهم که در جریان باشید.",
        "اول اینکه مشتری اصفهانی قرارداد سالانه را امضا کرد و پیش‌پرداخت را همین هفته به حساب شرکت واریز می‌کند.",
        "دوم اینکه انبار تبریز هنوز بارنامه‌های ماه قبل را نفرستاده و حسابداری نمی‌تواند صورت‌وضعیت پاییز را ببندد.",
        "سوم اینکه برای نمایشگاه بهمن غرفه بزرگ‌تر گرفتیم ولی هزینه طراحی و چاپ بروشور هنوز تایید نگرفته است.",
        "در آخر هم لطفاً تا پنجشنبه نظرتان را درباره استخدام دو کارشناس پشتیبانی جدید برای شیفت شب خبر بدهید ممنون.",
    ]
    full_text = " ".join(paras)
    assert kept_enough_words(full_text, full_text)
    full_words = full_text.split()
    assert not kept_enough_words(
        full_text, " ".join(full_words[: int(len(full_words) * 0.65)])
    )
    assert not kept_enough_words(
        full_text, " ".join(full_words[: int(len(full_words) * 0.90)])
    )
    assert not kept_enough_words(full_text, " ".join(paras[:2] + paras[3:]))

    # R1: kept cluster before silent drop cannot leap backward across a single kept bridge
    dropped_mid = " ".join(f"مهم{i}" for i in range(1, 31))
    bridge_input = (
        f"بخش اول محفوظ است {dropped_mid} پل اضافه۱ اضافه۲ اضافه۳ اضافه۴ اضافه۵ پاک کن"
    )
    assert not kept_enough_words(bridge_input, "بخش اول محفوظ است پل")

    # F1 parity: deleting > 40% to a 1-word hallucination or without a delete command still fails
    assert not kept_enough_words(said, "اوکی")
    assert not kept_enough_words(
        " ".join(f"کلمه{i}" for i in range(1, 30)), "سلام خوبی"
    )
    assert not kept_enough_words(
        "امروز جلسه داریم "
        + " ".join(f"مهم{i}" for i in range(1, 25))
        + " فردا پاک‌کن بخر",
        "امروز جلسه داریم",
    )


def test_a_delete_command_does_not_reach_far_back() -> None:
    said = " ".join(f"مهم{i}" for i in range(60)) + " این جمله رو پاک کن"
    assert not kept_enough_words(said, " ".join(f"مهم{i}" for i in range(10)))


def test_a_lost_sentence_inside_a_long_part_is_refused() -> None:
    words = [f"کلمه{i}" for i in range(180)]
    cut = words[:72] + words[90:]
    assert not kept_enough_words(" ".join(words), " ".join(cut))
