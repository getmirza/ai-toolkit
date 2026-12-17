"""
The keyboard's final rewrite is a semantic edit of one whole dictation (owner, 17 Dec 2026).

After the stop the complete text is one unit: a later sentence can correct,
cancel or organise an earlier one. Until then a dictation was cut into
900-character parts cleaned during speech, the prompt asked for "the
smallest edits", and the output guard handed the raw text back for a right
answer: «سلام، اممم، می‌خواستم بگم، می‌خواستم بگم فردا جلسه داریم.» cleaned to
«سلام، می‌خواستم بگم فردا جلسه داریم.» was refused as "dropped words".
These tests pin the plumbing: one call for the whole text, the cleanup
started at the stop, and a guard that accepts the edits the owner listed
while it still refuses a summary, an invented text and a silent loss.
What the models themselves write is measured with the real models (the
eval of 17 Dec 2026 in this change's commit message), not here.
"""

from __future__ import annotations

import asyncio
import dataclasses

import pytest
import pytest_asyncio

from apps.dictation import fast_cleanup, services
from apps.dictation.schemas import MAX_CLEANUP_CHARS
from utils.integrations import openrouter as or_client

KB_FIRST = "direct:cerebras/inkling-2-small"
KB_SECOND = "direct:cerebras/gpt-oss-120b"

# The owner's five examples: (what was said, the text that must be written).
OWNER_EXAMPLES = [
    (
        "سلام، اممم، می‌خواستم بگم، می‌خواستم بگم فردا جلسه داریم.",
        "سلام، می‌خواستم بگم فردا جلسه داریم.",
    ),
    (
        "جلسه فردا ساعت سه، نه ببخشید ساعت چهار برگزار می‌شه.",
        "جلسه فردا ساعت چهار برگزار می‌شه.",
    ),
    (
        "به علی بگو بیاد، نه اصلاً علی رو ول کن، به محمد بگو بیاد.",
        "به محمد بگو بیاد.",
    ),
    (
        "سه تا کار داریم. یک بررسی لاگ‌ها، دو اصلاح باگ‌ها، سه انتشار نسخه جدید.",
        "سه تا کار داریم:\n\n۱. بررسی لاگ‌ها\n۲. اصلاح باگ‌ها\n۳. انتشار نسخه جدید",
    ),
    ("خیلی ممنونم ازت، اموجی قلب.", "خیلی ممنونم ازت ❤️"),
]

# More edits of the same kinds, as the production models wrote them (17 Dec 2026).
ACCEPTED = [
    # bullets: the spoken command goes, each item gets its line
    (
        "برای سفر این‌ها رو بردار بولت پاسپورت بولت شارژر بولت کاپشن",
        "برای سفر این‌ها رو بردار:\n\n• پاسپورت\n• شارژر\n• کاپشن",
    ),
    (
        "لیست خرید امروز: بولت پوینت شیر، بولت پوینت نون، بولت پوینت تخم‌مرغ.",
        "لیست خرید امروز:\n\n• شیر\n• نون\n• تخم‌مرغ",
    ),
    (
        "things to pack bullet passport bullet charger bullet a warm jacket",
        "Things to pack:\n\n• passport\n• charger\n• a warm jacket",
    ),
    # spoken bullets written as a list on one line
    (
        "کارهای امروز مورد بعدی جواب ایمیل‌ها مورد بعدی جلسه با تیم فروش مورد بعدی پرداخت قبض‌ها",
        "کارهای امروز: جواب ایمیل‌ها، جلسه با تیم فروش، پرداخت قبض‌ها",
    ),
    # the spoken labels of a list go into its numbers
    (
        "خرید امروز اینتر اول شیر اینتر دوم نون اینتر سوم تخم‌مرغ",
        "خرید امروز:\n\n۱. شیر\n۲. نون\n۳. تخم‌مرغ",
    ),
    # commands and a correction of a number in one short text
    (
        "سلام اینتر ببخشید ساعت سه نه چهار جلسه داریم پاراگراف جدید من من فردا نیستم",
        "سلام\n\nساعت چهار جلسه داریم.\n\nمن فردا نیستم.",
    ),
    # a delete command whose pointer opens the sentence
    ("سلام علی جان. این پیام فقط تست بود. پاک کن", "سلام علی جان."),
    # a statement taken back
    (
        "فردا بریم رستوران، نه اصلاً ولش کن، فردا خونه غذا درست می‌کنیم.",
        "فردا خونه غذا درست می‌کنیم.",
    ),
    (
        "به سارا بگو گزارش رو بفرسته. نه اصلاً سارا رو بیخیال، به رضا بگو گزارش رو بفرسته.",
        "به رضا بگو گزارش رو بفرسته.",
    ),
    (
        "Let's meet on Monday. Actually never mind, let's meet on Wednesday at ten.",
        "Let's meet on Wednesday at ten.",
    ),
    # two corrections in one short text
    (
        "ساعت سه نه ببخشید ساعت چهار بیا و به علی نه منظورم رضا هم بگو",
        "ساعت چهار بیا و به رضا هم بگو.",
    ),
    # hesitation sounds of any length, a restart around one, English too
    (
        "um so I think we should uh we should ship the the new version on Friday",
        "I think we should ship the new version on Friday.",
    ),
    (
        "من فردا با تیم backend جلسه دارم اممم و باید API جدید رو review کنیم",
        "من فردا با تیم backend جلسه دارم و باید API جدید رو review کنیم.",
    ),
]

# What the guard must still stop: (what was said, a wrong answer).
REFUSED = [
    # «بیخیال» inside reported speech takes nothing back
    (
        "دیروز با رضا حرف زدم گفت امضا نمی‌کنه منم گفتم بیخیال فردا میرم دفترشون",
        "فردا میرم دفترشون.",
    ),
    # a contrast is not a correction
    ("شنبه نه، یکشنبه بیا", "یکشنبه بیا"),
    # the introducing sentence of a list was lost
    (
        "سه تا کار داریم. یک بررسی لاگ‌ها، دو اصلاح باگ‌ها، سه انتشار نسخه جدید.",
        "۱. بررسی لاگ‌ها\n۲. اصلاح باگ‌ها\n۳. انتشار نسخه جدید",
    ),
    # a bullet command dropped without a list
    ("برای سفر بولت پاسپورت بردار", "برای سفر بردار"),
    # a list label dropped without a list
    ("اول شیر بخر دوم نون بخر", "شیر بخر نون بخر"),
    # a contrast of days is no correction of a number
    ("جلسه شنبه نه یکشنبه برگزار می‌شه", "جلسه یکشنبه برگزار می‌شه"),
    # two Persian words are not an English word that stands in their place
    ("فردا با مدیر فروش جلسه دارم", "فردا با boss جلسه دارم"),
    # a real word dropped next to nothing that takes it back
    ("فردا با مدیر جلسه دارم", "فردا جلسه دارم"),
]

LONG = (
    "سلام آقای کریمی وقتتون بخیر می‌خواستم درباره‌ی پروژه‌ی فروشگاه یه گزارش کوتاه بدم "
    "ما تو این دو هفته بیشتر روی بخش پرداخت کار کردیم و الان درگاه بانکی وصل شده "
    "فکر می‌کنم مشکل تراکنش‌ها تا سه‌شنبه نه ببخشید تا چهارشنبه حل بشه "
    "در مورد بودجه هم می‌خواستم بگم که باید یه سرور جدید بخریم اصلاً ولش کن اینو بعداً تو جلسه می‌گم "
    "در مورد زمان‌بندی هم ما هنوز رو همون برنامه‌ایم و نسخه‌ی اول آخر ماه آماده‌ی انتشار می‌شه "
    "اگه سؤالی بود در خدمتم ممنون از وقتتون"
)
LONG_EDITED = (
    "سلام آقای کریمی، وقتتون بخیر.\n\n"
    "می‌خواستم درباره‌ی پروژه‌ی فروشگاه یه گزارش کوتاه بدم. ما تو این دو هفته بیشتر روی "
    "بخش پرداخت کار کردیم و الان درگاه بانکی وصل شده. فکر می‌کنم مشکل تراکنش‌ها تا "
    "چهارشنبه حل بشه.\n\n"
    "در مورد زمان‌بندی هم ما هنوز رو همون برنامه‌ایم و نسخه‌ی اول آخر ماه آماده‌ی انتشار "
    "می‌شه.\n\nاگه سؤالی بود در خدمتم.\n\nممنون از وقتتون"
)


@pytest.mark.unit
class TestGuardAcceptsSemanticEdits:
    @pytest.mark.parametrize(("said", "written"), OWNER_EXAMPLES)
    def test_the_owners_examples_pass(self, said: str, written: str) -> None:
        assert services.part_failure(said, written, {}) is None

    @pytest.mark.parametrize(("said", "written"), ACCEPTED)
    def test_lists_backtracking_and_fillers_pass(self, said: str, written: str) -> None:
        assert services.part_failure(said, written, {}) is None

    def test_a_statement_taken_back_in_a_long_dictation_passes(self) -> None:
        # The budget sentence (19 words) is gone whole: with «اصلاً ولش کن» in it
        # that is the speaker's edit, not a lost sentence.
        assert "سرور" not in LONG_EDITED
        assert services.part_failure(LONG, LONG_EDITED, {}) is None

    def test_a_phrase_said_twice_in_a_long_dictation_passes(self) -> None:
        said = (
            "خب بچه‌ها خلاصه‌ی جلسه‌ی امروز رو می‌گم که همه در جریان باشن "
            "هفته‌ی پیش دو بار قطعی داشتیم که هر دو بار به خاطر پر شدن دیسک بود "
            "قرار شد یه هشدار بذاریم که قرار شد یه هشدار بذاریم که وقتی دیسک پر شد خبر بده "
            "مسئول این کار هم رضاست و تا آخر هفته انجامش می‌ده"
        )
        written = said.replace("قرار شد یه هشدار بذاریم که ", "", 1) + "."
        assert services.part_failure(said, written, {}) is None

    @pytest.mark.parametrize(
        "word", ["ام", "اممم", "آآآ", "اووم", "هممم", "umm", "uhh", "hmm"]
    )
    def test_a_drawn_out_hesitation_sound_may_go(self, word: str) -> None:
        assert services.short_cleanup_ok(f"فردا {word} جلسه داریم", "فردا جلسه داریم.")

    @pytest.mark.parametrize("word", ["هم", "ما", "اما", "him"])
    def test_a_real_word_is_no_hesitation_sound(self, word: str) -> None:
        assert not services._is_filler(word)


@pytest.mark.unit
class TestGuardStillRefuses:
    @pytest.mark.parametrize(("said", "written"), REFUSED)
    def test_a_silent_loss(self, said: str, written: str) -> None:
        assert services.part_failure(said, written, {}) == services.CLEANUP_DROPPED

    def test_a_sentence_lost_from_a_long_dictation(self) -> None:
        lost = (
            "در مورد زمان‌بندی هم ما هنوز رو همون برنامه‌ایم و نسخه‌ی اول آخر ماه "
            "آماده‌ی انتشار می‌شه"
        )
        written = LONG.replace(lost, "")
        assert written != LONG
        assert services.part_failure(LONG, written, {}) == services.CLEANUP_SHORT

    def test_a_summary_of_a_long_dictation(self) -> None:
        summary = (
            "سلام آقای کریمی، گزارش پروژه: درگاه وصل شده و نسخه‌ی اول آخر ماه میاد."
        )
        assert services.part_failure(LONG, summary, {}) == services.CLEANUP_SHORT

    def test_text_the_person_did_not_say(self) -> None:
        said = "things to pack bullet passport bullet charger bullet a warm jacket"
        written = (
            "Things to pack:\n\n• passport\n• charger\n• a warm jacket\n\n"
            "Wait, I need to correct that. The bullet markers were spoken words."
        )
        assert services.part_failure(said, written, {}) == services.CLEANUP_ADDED

    def test_an_answer_to_the_dictation_instead_of_its_text(self) -> None:
        said = "یه متن کوتاه بنویس درباره‌ی فواید ورزش صبحگاهی"
        written = (
            said + ".\n\nورزش صبحگاهی انرژی روز را بیشتر می‌کند، خواب را بهتر "
            "می‌کند و تمرکز را بالا می‌برد."
        )
        assert services.part_failure(said, written, {}) == services.CLEANUP_ADDED

    def test_half_spaces_and_a_few_repaired_words_are_not_new_text(self) -> None:
        said = "میخوام کتابها رو فردا به کتابخونه پس بدم چون مهلتش تموم میشه"
        written = "می‌خوام کتاب‌ها رو فردا به کتابخونه پس بدم، چون مهلتش تموم می‌شه."
        assert not services.added_too_much(said, written)

    def test_an_apology_is_no_cue_to_drop_what_follows_it(self) -> None:
        said = "ببخشید که دیر جواب دادم این هفته خیلی سرم شلوغ بود " + LONG
        assert services.part_failure(said, LONG, {}) == services.CLEANUP_SHORT

    def test_a_cue_at_the_start_of_a_short_loss(self) -> None:
        said = "ببخشید که دیر جواب دادم سرم شلوغ بود فردا میام دفتر"
        written = "فردا میام دفتر."
        assert services.part_failure(said, written, {}) == services.CLEANUP_DROPPED

    def test_a_list_does_not_excuse_a_number_lost_elsewhere(self) -> None:
        said = (
            "بودجه سه میلیون تومنه و دو تا کار داریم یک خرید سرور دو تمدید دامنه"
        )
        kept = "بودجه سه میلیون تومنه و دو تا کار داریم:\n\n۱. خرید سرور\n۲. تمدید دامنه"
        assert services.part_failure(said, kept, {}) is None
        lost = kept.replace("سه میلیون", "میلیون")
        assert services.part_failure(said, lost, {}) == services.CLEANUP_DROPPED

    @pytest.mark.parametrize(
        ("said", "written"),
        [
            (
                "پول ریکوئست رو مرج کن بعد دیپلوی کن روی استیجینگ",
                "pull request رو merge کن، بعد deploy کن روی staging.",
            ),
            (
                "برنچ فیچر رو ریبیس کن روی مین و پوش کن بعد پایپلاین رو چک کن",
                "branch feature رو rebase کن روی main و push کن، بعد pipeline رو چک کن.",
            ),
        ],
    )
    def test_spoken_tech_words_written_in_latin_are_not_new(
        self, said: str, written: str
    ) -> None:
        assert not services.added_too_much(said, written)
        assert services.part_failure(said, written, {}) is None

    def test_latin_words_that_sound_like_nothing_said_are_new(self) -> None:
        said = "پول ریکوئست رو مرج کن بعد دیپلوی کن روی استیجینگ"
        written = "please review the changes carefully before the weekend"
        assert services.added_too_much(said, written)

    def test_many_new_words_in_a_long_dictation(self) -> None:
        note = " توجه کنید که این گزارش را دستیار هوشمند با دقت کامل مرتب کرده و هیچ نکته‌ای جا نمانده است"
        assert services._new_words(LONG, LONG + note) > services.MAX_NEW_WORDS_LONG
        assert services.added_too_much(LONG, LONG + note)
        assert services.part_failure(LONG, LONG + note, {}) is not None

    @pytest.mark.parametrize(
        ("said", "written"),
        [
            ("جلسه فردا ساعت چهار برگزار می‌شه", "جلسه فردا ساعت ۵ برگزار می‌شه."),
            ("جلسه فردا ساعت چهار برگزار می‌شه", "جلسه فردا ساعت پنج برگزار می‌شه."),
            ("قیمتش صد و بیست تومنه", "قیمتش ۱۳۰ تومنه."),
            ("we need three servers", "We need 4 servers."),
        ],
    )
    def test_a_number_nobody_said(self, said: str, written: str) -> None:
        assert services.invented_number(said, written)
        assert services.part_failure(said, written, {}) is not None

    @pytest.mark.parametrize(
        ("said", "written"),
        [
            *OWNER_EXAMPLES,
            ("ساعت سه، نه ببخشید چهار بیا", "ساعت چهار بیا."),
            ("قیمتش صد و بیست و پنج تومنه", "قیمتش ۱۲۵ تومنه."),
            ("پنجشنبه ساعت ده بیا", "پنج‌شنبه ساعت ۱۰ بیا."),
            ("دوتا نون بخر", "دو تا نون بخر."),
            ("we have three jobs one logs two bugs three release", "We have three jobs:\n\n1. logs\n2. bugs\n3. release"),
            ("برای سفر بولت پاسپورت بولت شارژر", "برای سفر:\n\n• پاسپورت\n• شارژر"),
        ],
    )
    def test_numbers_that_were_said(self, said: str, written: str) -> None:
        assert not services.invented_number(said, written)

    def test_a_refused_answer_gives_the_raw_text_back(self) -> None:
        assert services.CLEANUP_ADDED in services.RAW_TEXT_ERRORS


@pytest.mark.unit
class TestEndMarker:
    @pytest.mark.parametrize("marker", ["end", "<end>", "[end]", " END.", "<END> "])
    def test_every_form_of_the_marker_goes(self, marker: str) -> None:
        text = f"داری تایپ می‌کنی؟{marker}"
        assert services.END_MARKER.sub("", text).strip() == "داری تایپ می‌کنی؟"

    def test_a_word_that_only_ends_so_stays(self) -> None:
        text = "see you at the weekend"
        assert services.END_MARKER.sub("", text) == text


@pytest.mark.unit
class TestLayout:
    def test_spaces_at_line_ends_go(self) -> None:
        assert services.tidy_layout("کارها:  \n\n۱. خرید  \n۲. نظافت \n") == (
            "کارها:\n\n۱. خرید\n۲. نظافت"
        )

    def test_list_numbers_follow_the_script_of_the_text(self) -> None:
        assert services.tidy_layout("کارها:\n\n1. خرید\n2. deploy") == (
            "کارها:\n\n۱. خرید\n۲. deploy"
        )
        assert services.tidy_layout("Three things:\n\n۱. docs\n۲. login bug") == (
            "Three things:\n\n1. docs\n2. login bug"
        )

    def test_no_other_number_changes(self) -> None:
        text = "ساعت 10 میام. 2026 سال خوبیه.\nقیمتش 1.5 میلیونه"
        assert services.tidy_layout(text) == text


def _answer(text: str, model: str) -> dict:
    return {
        "model": model,
        "chain_model": model,
        "usage": {"prompt_tokens": 1000, "completion_tokens": 100},
        "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
    }


def _content(body: dict) -> str:
    user = body["messages"][1]["content"]
    return user.split("---\n", 1)[1].rsplit("\n---", 1)[0].strip()


@pytest_asyncio.fixture
async def calls(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Answer each model call with its own text; return the calls."""
    got: list[dict] = []

    async def model(body: dict, **_: object) -> dict:
        got.append(body)
        await asyncio.sleep(0.02)
        return _answer(_content(body), body["model"])

    or_client.MODEL_COOLDOWNS.reset()
    fast_cleanup.CACHE.clear()
    monkeypatch.setattr(or_client, "complete_chat_json", model)
    yield got
    fast_cleanup.CACHE.clear()
    or_client.MODEL_COOLDOWNS.reset()


# The owner's dictation of 17 Dec 2026 had 1039 characters and was cut in two.
SENTENCE = "این یک جمله‌ی آزمایشی درباره‌ی جلسه‌ی فردا و گزارش ماهانه است. "
DICTATION = (SENTENCE * 17).strip()


@pytest.mark.unit
class TestOneUnit:
    def test_the_shipped_block_takes_the_whole_dictation(self) -> None:
        config = fast_cleanup.load_config()
        assert config.part_chars >= MAX_CLEANUP_CHARS
        longest = (SENTENCE * 200)[:MAX_CLEANUP_CHARS]
        assert fast_cleanup.split_parts(longest, config.part_chars) == [longest]

    async def test_a_1000_character_dictation_is_one_call(
        self, calls: list[dict]
    ) -> None:
        assert 1000 < len(DICTATION) < 1100
        outcome = await fast_cleanup.clean_text("u1", DICTATION, [])
        assert outcome.total == outcome.cleaned == 1
        assert [_content(body) for body in calls] == [DICTATION]
        assert outcome.text == DICTATION

    async def test_nothing_is_cleaned_while_the_person_speaks(
        self, calls: list[dict]
    ) -> None:
        cleaner = fast_cleanup.Precleaner("u1", [])
        text = ""
        for _ in range(17):
            text += SENTENCE
            assert cleaner.feed(text) == 0
        await asyncio.sleep(0.05)
        assert calls == []

    async def test_the_whole_text_starts_at_the_stop_and_serves_the_request(
        self, calls: list[dict]
    ) -> None:
        cleaner = fast_cleanup.Precleaner("u1", [])
        assert cleaner.feed(DICTATION, stopped=True) == 1
        assert cleaner.feed(DICTATION, stopped=True) == 0
        await asyncio.sleep(0.05)
        outcome = await fast_cleanup.clean_text("u1", DICTATION, [])
        assert outcome.precleaned == outcome.cleaned == 1
        assert [_content(body) for body in calls] == [DICTATION]

    async def test_final_words_after_the_stop_replace_the_started_cleanup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        asked: list[str] = []
        stopped: list[str] = []

        async def model(body: dict, **_: object) -> dict:
            text = _content(body)
            asked.append(text)
            try:
                await asyncio.sleep(0.2)
            except asyncio.CancelledError:
                stopped.append(text)
                raise
            return _answer(text, body["model"])

        fast_cleanup.CACHE.clear()
        monkeypatch.setattr(or_client, "complete_chat_json", model)
        cleaner = fast_cleanup.Precleaner("u1", [])
        cleaner.feed("سلام فردا", stopped=True)
        await asyncio.sleep(0.02)
        cleaner.feed("سلام فردا میام.", stopped=True)
        await asyncio.sleep(0.02)
        assert stopped == ["سلام فردا"]
        outcome = await fast_cleanup.clean_text("u1", "سلام فردا میام.", [])
        assert outcome.precleaned == 1
        assert asked == ["سلام فردا", "سلام فردا میام."]
        fast_cleanup.CACHE.clear()

    async def test_the_cleanup_started_at_the_stop_asks_the_next_model_as_fast(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 14 Dec 2026: a cleanup started before the request waited 4 s for its
        # second model, was "late" at the 2 s budget and the text stayed raw.
        asked: list[str] = []

        async def model(body: dict, **_: object) -> dict:
            asked.append(body["model"])
            await asyncio.sleep(5 if body["model"] == KB_FIRST else 0.02)
            return _answer(_content(body), body["model"])

        config = dataclasses.replace(
            fast_cleanup.load_config(), hedge_s=0.1, budget_s=0.6, attempt_s={"*": 0.6}
        )
        fast_cleanup.CACHE.clear()
        or_client.MODEL_COOLDOWNS.reset()
        monkeypatch.setattr(fast_cleanup, "load_config", lambda: config)
        monkeypatch.setattr(or_client, "complete_chat_json", model)
        fast_cleanup.Precleaner("u1", []).feed("سلام فردا میام.", stopped=True)
        outcome = await fast_cleanup.clean_text("u1", "سلام فردا میام.", [])
        assert outcome.precleaned == outcome.cleaned == 1
        assert asked == [KB_FIRST, KB_SECOND]
        assert outcome.parts[0].meta["chain_model"] == KB_SECOND
        fast_cleanup.CACHE.clear()
        or_client.MODEL_COOLDOWNS.reset()


@pytest.mark.unit
class TestTimeAndRoomByLength:
    def test_a_short_text_keeps_the_plain_budget(self) -> None:
        config = fast_cleanup.load_config()
        assert fast_cleanup.sized(config, 1000) is config
        assert config.budget_s <= 2.0

    def test_a_long_text_gets_more_time(self) -> None:
        config = fast_cleanup.load_config()
        assert config.budget_per_1000_chars_s > 0
        long = fast_cleanup.sized(config, MAX_CLEANUP_CHARS)
        extra = config.budget_per_1000_chars_s * (MAX_CLEANUP_CHARS - 1000) / 1000
        assert long.budget_s == pytest.approx(config.budget_s + extra)
        assert long.attempt_s["*"] == pytest.approx(config.attempt_s["*"] + extra)
        # The keyboard's whole wait stays far under the 10 s of the old path.
        assert long.budget_s <= 6.0
        assert long.hedge_s == config.hedge_s

    def test_the_answer_has_room_for_the_text(self) -> None:
        config = fast_cleanup.load_config()
        assert fast_cleanup.answer_tokens(config, 100) == config.max_tokens
        assert (
            fast_cleanup.answer_tokens(config, MAX_CLEANUP_CHARS) >= MAX_CLEANUP_CHARS
        )

    async def test_the_call_asks_for_that_room(self, calls: list[dict]) -> None:
        await fast_cleanup.clean_text("u1", DICTATION, [])
        config = fast_cleanup.load_config()
        assert calls[0]["max_tokens"] == fast_cleanup.answer_tokens(
            config, len(DICTATION)
        )


@pytest.mark.unit
class TestPrompt:
    def test_the_prompt_carries_the_owners_rules(self) -> None:
        system, user = fast_cleanup._render("سلام", [])
        assert "smallest edits" not in system
        assert "Read the whole dictation first" in system
        for said, written in OWNER_EXAMPLES:
            assert said in system
            for line in written.split("\n"):
                assert line in system
        assert "• " in system
        assert "سلام" in user
