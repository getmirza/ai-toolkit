"""A foreign word the recogniser cut across scripts, put together again."""

import pytest

from apps.dictation import services

# Owner's dictation, 30 Dec 2026: both models repaired it, the guard threw the
# repair away and the broken words reached the screen.
SOURCE = (
    "اروین یالوم می‌گه که یکی از ترس‌های exist. آنسیالیست انسان، همین. ترس از «پوچی» هست."
)


@pytest.mark.parametrize(
    "good",
    [
        "اروین یالوم می‌گه که یکی از ترس‌های اگزیستانسیالیست انسان، همین ترس از «پوچی» هست.",
        "اروین یالوم می‌گه که یکی از ترس‌های existentialist انسان همین. ترس از «پوچی» هست.",
    ],
)
def test_split_foreign_word_may_be_joined(good: str) -> None:
    assert services.part_failure(SOURCE, good, {}) is None


@pytest.mark.parametrize(
    ("said", "bad"),
    [
        # A real word beside it still may not go.
        (SOURCE, "اروین یالوم می‌گه که یکی از ترس‌های اگزیستانسیالیست انسان، ترس از «پوچی» هست."),
        ("فایل exist نه بفرست", "فایل اگزیست بفرست"),
        ("این test شنبه است", "این تست است"),
        ("برای meeting فردا بیا", "برای میتینگ بیا"),
        ("یک file و پوشه بده", "یک فایل بده"),
        ("کلاس yoga تعطیل شد", "کلاس یوگا شد"),
        # A short word is not a suffix.
        ("لطفا download دو فایل", "لطفا downloaded فایل"),
        ("کار رو commit دو", "کار رو committed"),
        ("گوشی samsung سی تا", "گوشی samsungs تا"),
        ("این comment از کاربر", "این comments کاربر"),
        ("این design رو بده", "این دیزاینر بده"),
        ("یه pipeline نه خط", "یه پایپلاینه خط"),
        # Another word in its place is no repair.
        ("ترس‌های exist آنسیالیست انسان", "ترس‌های بزرگ انسان"),
    ],
)
def test_other_words_are_still_kept(said: str, bad: str) -> None:
    assert services.part_failure(said, bad, {}) is not None
