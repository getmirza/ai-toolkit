"""Spoken structure commands in dictation cleanup (owner, 2026-12-11)."""

import pytest

from apps.dictation.services import short_cleanup_ok


@pytest.mark.parametrize(
    ("spoken", "cleaned"),
    [
        ("سلام اینتر فردا می‌بینمت", "سلام\nفردا می‌بینمت."),
        (
            "این بخش اول پاراگراف بعدی هم بنویس که بخش دوم",
            "این بخش اول.\n\nبخش دوم.",
        ),
        ("سلام نقطه سر خط فردا می‌بینمت", "سلام.\nفردا می‌بینمت."),
        ("خرید شماره یک نون شماره دو شیر", "خرید:\n۱. نون\n۲. شیر"),
        ("خرید یک نون دو شیر", "خرید:\n۱. نون\n۲. شیر"),
        ("اِم سلام خط بعدی خوبی", "سلام\nخوبی؟"),
        (
            "ساعت ده جلسه داریم دوباره میگم ساعت یازده جلسه داریم",
            "ساعت یازده جلسه داریم.",
        ),
    ],
)
def test_an_executed_command_is_not_a_lost_word(spoken: str, cleaned: str) -> None:
    assert short_cleanup_ok(spoken, cleaned)


@pytest.mark.parametrize(
    ("spoken", "cleaned"),
    [
        # No line break where the words went: they were content.
        ("دکمه‌ی اینتر کار نمی‌کنه", "دکمه‌ی کار نمی‌کنه."),
        ("خط بعدی مترو خرابه", "مترو خرابه."),
        # A line break elsewhere does not excuse a drop.
        ("سلام رفیق اینتر فردا می‌بینمت حتما", "سلام\nرفیق فردا می‌بینمت."),
    ],
)
def test_a_dropped_word_without_its_break_is_refused(spoken: str, cleaned: str) -> None:
    assert not short_cleanup_ok(spoken, cleaned)
