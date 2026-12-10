"""
A meeting's live text becomes its final text: the calculation (compose.py).

Owner decision 2026-11-15. Production case that day: a 74-minute meeting had
six live links (five dropped by the network); the live text covered 4347 of
4421 s, and the whole file was still sent to the provider again. Now only the
stretches the links missed are transcribed from the file.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from apps.transcribe import compose
from apps.transcribe.compose import Cut, Link, Word

pytestmark = pytest.mark.unit


def link(
    link_id: str,
    start_ms: int,
    to_ms: float,
    words: list[tuple[str, float, float]],
    *,
    clean: bool = True,
    from_ms: float = 0,
) -> Link:
    return Link(link_id, start_ms, from_ms, to_ms, clean, words)


def texts(words: list[Word]) -> list[str]:
    return [word.text.strip() for word in words]


def test_a_word_cut_where_a_link_stops_mid_recording_is_left_to_the_file() -> None:
    # The app gave up on a slow link mid-word ("kta" of "ketab") and opened another.
    planned = compose.plan(
        [
            link("a", 0, 50_000, [(" one", 1000, 1500), (" kta", 49_700, 50_000)]),
            link("b", 52_000, 48_000, [(" ab", 0, 200), (" two", 3000, 3500)]),
        ],
        100_000,
        reported_ms=100_000,
    )

    assert planned.reason is None
    assert texts(planned.words) == ["one", "two"]
    merged = compose.merge(
        planned, [Word(" ketab", 49_700, 50_300), Word(" and", 52_000, 52_200)]
    )
    assert texts(merged) == ["one", "ketab", "and", "two"]


# --- words ---------------------------------------------------------------------


def test_pieces_of_one_word_are_joined_and_markers_are_dropped() -> None:
    pieces = [
        ("sa", 0, 100),
        ("lam", 100, 200),
        (".", 200, 210),
        (" do", 300, 400),
        ("st", 400, 500),
        ("<end>", 500, 500),
    ]

    words = compose.whole_words(pieces, shift_ms=1000)

    assert words == [Word(" salam.", 1000, 1210), Word(" dost", 1300, 1500)]
    assert compose.text_of(words) == "salam. dost"


def test_pieces_that_end_with_a_space_are_separate_words() -> None:
    words = compose.whole_words([("one ", 0, 10), ("two ", 20, 30)])

    assert texts(words) == ["one", "two"]


# --- coverage and gaps -----------------------------------------------------------


def test_one_clean_link_over_the_whole_file_needs_no_file_audio() -> None:
    plan = compose.plan(
        [link("a", 0, 60_000, [(" hello", 1000, 1500)])], 60_000, reported_ms=60_000
    )

    assert plan.reason is None
    assert plan.cuts == []
    assert plan.uncovered_ms == 0
    assert plan.coverage_pct == pytest.approx(100.0)


def test_the_time_between_two_links_is_a_gap_cut_with_padding() -> None:
    # Link a ends cleanly at 100 s; link b starts at 110 s.
    links = [
        link("a", 0, 100_000, [(" a", 99_000, 99_500)]),
        link("b", 110_000, 90_000, [(" b", 500, 900)]),
    ]

    plan = compose.plan(links, 200_000, reported_ms=200_000)

    assert plan.reason is None
    assert plan.gaps == 1
    assert plan.uncovered_ms == 10_000
    assert plan.cuts == [Cut(98_500, 111_500)]
    assert plan.coverage_pct == pytest.approx(95.0)


def test_a_dropped_link_loses_its_last_second_to_the_file() -> None:
    # The link was cut by the network at 50 s: the word being said then may be
    # cut too, so the file gives the last second.
    links = [
        link(
            "a",
            0,
            50_000,
            [(" kept", 48_000, 48_400), (" cut", 49_400, 49_900)],
            clean=False,
        ),
        link("b", 50_000, 50_000, [(" next", 100, 400)]),
    ]

    plan = compose.plan(links, 100_000, reported_ms=100_000)

    assert texts(plan.words) == ["kept", "next"]
    assert plan.uncovered_ms == 1000
    assert plan.cuts == [Cut(47_500, 51_500)]


def test_gaps_under_300_ms_are_not_transcribed() -> None:
    links = [
        link("a", 0, 50_000, [(" a", 0, 100)]),
        link("b", 50_200, 49_800, [(" b", 0, 100)]),
    ]

    plan = compose.plan(links, 100_000, reported_ms=100_000)

    assert plan.cuts == []
    assert plan.uncovered_ms == 0


def test_cuts_that_touch_after_padding_are_one_cut() -> None:
    links = [
        link("a", 0, 10_000, [(" a", 0, 100)]),
        link("b", 12_000, 2000, [(" b", 0, 100)]),
        link("c", 16_000, 84_000, [(" c", 0, 100)]),
    ]

    plan = compose.plan(links, 100_000, reported_ms=100_000)

    assert plan.gaps == 2
    assert plan.cuts == [Cut(8500, 17_500)]


def test_audio_before_the_first_link_and_after_the_last_is_a_gap() -> None:
    plan = compose.plan(
        [link("a", 5000, 80_000, [(" a", 0, 100)])], 100_000, reported_ms=100_000
    )

    assert plan.cuts == [Cut(0, 6500), Cut(83_500, 100_000)]
    assert plan.uncovered_ms == 20_000


def test_only_the_part_soniox_served_is_covered() -> None:
    # The backup provider took over at 30 s of the link: no word times after.
    plan = compose.plan(
        [link("a", 0, 30_000, [(" a", 0, 100)], clean=False)],
        35_000,
        reported_ms=35_000,
    )

    assert plan.uncovered_ms == 6000  # 29 s (one second trimmed) to 35 s


def test_links_that_overlap_a_little_do_not_repeat_words() -> None:
    # The second link's start is 500 ms early: the word in the overlap is
    # placed by time and belongs to the first link only.
    links = [
        link("a", 0, 10_000, [(" one", 9000, 9400), (" two", 9600, 9900)]),
        link("b", 9500, 10_500, [(" two", 150, 400), (" three", 700, 1000)]),
    ]

    plan = compose.plan(links, 20_000, reported_ms=20_000)

    assert texts(plan.words) == ["one", "two", "three"]


# --- doubt: the whole file -------------------------------------------------------


@pytest.mark.parametrize(
    ("links", "duration_ms", "reported_ms", "reason"),
    [
        ([], 60_000, 60_000, "no_link"),
        # A link with audio but no words at all.
        ([link("a", 0, 60_000, [])], 60_000, 60_000, "no_link"),
        # The app's file is not this file.
        ([link("a", 0, 60_000, [(" a", 0, 9)])], 60_000, 63_000, "length_mismatch"),
        ([link("a", 0, 60_000, [(" a", 0, 9)])], 60_000, None, "length_mismatch"),
        # 30 % of the file has no live text.
        ([link("a", 0, 70_000, [(" a", 0, 9)])], 100_000, 100_000, "uncovered"),
        # The links claim the same audio twice.
        (
            [
                link("a", 0, 60_000, [(" a", 0, 9)]),
                link("b", 30_000, 30_000, [(" b", 0, 9)]),
            ],
            60_000,
            60_000,
            "links_overlap",
        ),
        # A link that would end after the file does.
        ([link("a", 0, 70_000, [(" a", 0, 9)])], 60_000, 60_000, "link_past_end"),
        ([link("a", 0, 0, [])], 0, 0, "no_audio"),
    ],
)
def test_doubt_means_the_whole_file(
    links: list[Link], duration_ms: int, reported_ms: float | None, reason: str
) -> None:
    assert compose.plan(links, duration_ms, reported_ms=reported_ms).reason == reason


def test_exactly_a_quarter_uncovered_is_still_composed() -> None:
    plan = compose.plan(
        [link("a", 0, 75_000, [(" a", 0, 9)])], 100_000, reported_ms=100_000
    )

    assert plan.reason is None


def test_more_than_30_gaps_an_hour_means_the_whole_file() -> None:
    # A link every 100 s that covers 99 s: 36 gaps in an hour, 1 % uncovered.
    many = [link(f"l{i}", i * 100_000, 99_000, [(" w", 0, 9)]) for i in range(36)]
    few = [link(f"l{i}", i * 150_000, 149_000, [(" w", 0, 9)]) for i in range(24)]

    assert compose.plan(many, 3_600_000, reported_ms=3_600_000).reason == (
        "too_many_gaps"
    )
    assert compose.plan(few, 3_600_000, reported_ms=3_600_000).reason is None


def test_a_short_recording_may_have_a_few_gaps() -> None:
    # Five gaps in five minutes is 60 an hour, yet only five seams.
    five = [link(f"l{i}", i * 60_000, 59_000, [(" w", 0, 9)]) for i in range(5)]
    six = [link(f"l{i}", i * 50_000, 49_000, [(" w", 0, 9)]) for i in range(6)]

    assert compose.plan(five, 300_000, reported_ms=300_000).reason is None
    assert compose.plan(six, 300_000, reported_ms=300_000).reason == "too_many_gaps"


def test_the_limits_are_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(compose.Settings, "compose_max_uncovered_ratio", 0.5)

    plan = compose.plan(
        [link("a", 0, 70_000, [(" a", 0, 9)])], 100_000, reported_ms=100_000
    )

    assert plan.reason is None


# --- the gap recording and the merge ---------------------------------------------


def test_gap_words_move_from_the_gap_recording_to_file_time() -> None:
    # Two cuts joined with 1 s of silence: 13 s, silence, 5 s.
    placed = [(Cut(98_500, 111_500), 0.0), (Cut(200_000, 205_000), 14_000.0)]
    pieces = [
        (" first", 2000, 2400),  # in the first cut
        (" noise", 13_200, 13_600),  # in the silence between the cuts
        (" second", 15_000, 15_500),  # one second into the second cut
    ]

    words = compose.gap_words(pieces, placed)

    assert words == [
        Word(" first", 100_500, 100_900),
        Word(" second", 201_000, 201_500),
    ]


def test_a_word_is_not_joined_across_two_cuts() -> None:
    placed = [(Cut(0, 1000), 0.0), (Cut(5000, 6000), 2000.0)]
    pieces = [(" end", 800, 990), ("start", 2010, 2300)]

    assert texts(compose.gap_words(pieces, placed)) == ["end", "start"]


def test_merge_keeps_live_words_and_adds_only_the_gap() -> None:
    links = [
        link("a", 0, 100_000, [(" one", 98_000, 98_400), (" two", 99_000, 99_400)]),
        link("b", 110_000, 90_000, [(" five", 200, 600), (" six", 900, 1300)]),
    ]
    plan = compose.plan(links, 200_000, reported_ms=200_000)
    from_file = [
        # The padding repeats live words: the live words win.
        Word(" TWO", 99_050, 99_450),
        Word(" three", 101_000, 101_400),
        Word(" four", 108_000, 108_400),
        Word(" FIVE", 110_250, 110_650),
    ]

    merged = compose.merge(plan, from_file)

    assert compose.text_of(merged) == "one two three four five six"


def test_a_word_at_a_seam_is_neither_lost_nor_repeated() -> None:
    # The live link was cut at 50 s. Its last kept word ends at 48.4 s; the
    # file hears the next word a little earlier than the trimmed end (49 s).
    links = [
        link(
            "a",
            0,
            50_000,
            [(" kept", 48_000, 48_400), (" bro", 48_700, 49_500)],
            clean=False,
        ),
        link("b", 60_000, 40_000, [(" after", 500, 900)]),
    ]
    plan = compose.plan(links, 100_000, reported_ms=100_000)
    from_file = [
        Word(" kept", 48_010, 48_390),  # the same word: dropped
        Word(" broken", 48_600, 49_300),  # middle before 49 s, still kept
        Word(" gap", 55_000, 55_400),
        Word(" after", 60_480, 60_910),  # the same word: dropped
    ]

    merged = compose.merge(plan, from_file)

    assert compose.text_of(merged) == "kept broken gap after"


# --- who is composed -------------------------------------------------------------


def _task(user_id: str, meta_data: object) -> SimpleNamespace:
    return SimpleNamespace(user_id=user_id, meta_data=meta_data)


ASKED = {"compose": {"duration_ms": 1000, "links": []}}


@pytest.mark.parametrize(
    ("mode", "allowed", "meta", "expected"),
    [
        ("off", [], ASKED, False),  # the default: nobody
        ("on", [], ASKED, True),
        ("off", ["u-1"], ASKED, True),  # on for one account only
        ("off", ["u-2"], ASKED, False),
        ("on", [], {}, False),  # an old app never asks
        ("on", [], None, False),
        ("on", [], {"compose": True}, False),
    ],
)
def test_compose_runs_only_when_asked_and_switched_on(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    allowed: list[str],
    meta: object,
    expected: bool,
) -> None:
    monkeypatch.setattr(compose.Settings, "compose_mode", mode)
    monkeypatch.setattr(compose.Settings, "compose_user_ids", allowed)

    assert compose.enabled_for(_task("u-1", meta)) is expected


def test_compose_is_off_by_default() -> None:
    assert compose.Settings.compose_mode == "off"
    assert compose.Settings.compose_user_ids == []
