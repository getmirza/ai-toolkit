"""Unit tests for chunking and the HTTP contract (model calls are stubbed)."""

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

import server

SR = server.SAMPLE_RATE


def test_short_audio_is_one_chunk() -> None:
    audio = np.ones(10 * SR, dtype=np.float32)
    assert server.split_points(audio) == [(0, 10 * SR)]


def test_long_audio_chunks_cover_everything_within_limits() -> None:
    rng = np.random.default_rng(0)
    audio = rng.normal(size=95 * SR).astype(np.float32)
    ranges = server.split_points(audio)
    assert ranges[0][0] == 0 and ranges[-1][1] == len(audio)
    for (_, end), (start, _) in zip(ranges, ranges[1:]):
        assert end == start
    for start, end in ranges:
        assert end - start <= server.CHUNK_MAX_SECONDS * SR


def test_cut_lands_on_silence() -> None:
    audio = np.ones(40 * SR, dtype=np.float32)
    audio[25 * SR : 25 * SR + SR // 2] = 0.0  # half a second of silence at 25 s
    (first, _), (second, _) = server.split_points(audio)[:2]
    assert 25 * SR <= second <= 25 * SR + SR // 2
    assert first == 0


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(server, "recognizer", lambda: None)
    words = [{"word": "سلام", "start": 0.1, "end": 0.6}, {"word": "دنیا", "start": 0.6, "end": 1.2}]
    monkeypatch.setattr(
        server, "transcribe_bytes", lambda data, language="fa": ("سلام دنیا", 1.5, words, "fa")
    )
    with TestClient(server.app) as test_client:
        yield test_client


def test_transcriptions_returns_openai_shape(client: TestClient) -> None:
    resp = client.post(
        "/audio/transcriptions",
        data={"model": "shenava-rizeh-v1.5", "language": "fa"},
        files={"file": ("a.ogg", b"OggS")},
    )
    assert resp.status_code == 200
    assert resp.json()["text"] == "سلام دنیا"
    assert resp.json()["language"] == "fa"
    assert resp.json()["model"] == server.MODEL_NAME


def test_empty_file_is_rejected(client: TestClient) -> None:
    resp = client.post("/audio/transcriptions", files={"file": ("a.ogg", b"")})
    assert resp.status_code == 400


def test_undecodable_file_is_400(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(_: bytes, language: str = "fa") -> tuple[str, float, list, str]:
        raise ValueError("ffmpeg could not decode the input")

    monkeypatch.setattr(server, "transcribe_bytes", broken)
    resp = client.post("/audio/transcriptions", files={"file": ("a.ogg", b"junk")})
    assert resp.status_code == 400


def test_words_only_when_asked(client: TestClient) -> None:
    plain = client.post("/audio/transcriptions", files={"file": ("a.ogg", b"OggS")})
    timed = client.post(
        "/audio/transcriptions",
        data={"timestamp_granularities[]": "word"},
        files={"file": ("a.ogg", b"OggS")},
    )

    assert "words" not in plain.json()
    assert timed.json()["words"][1] == {"word": "دنیا", "start": 0.6, "end": 1.2}


def test_tokens_join_into_words_at_leading_spaces() -> None:
    result = type(
        "R", (), {"tokens": [" سل", "ام", " دن", "یا"], "timestamps": [0.0, 0.08, 0.5, 0.58]}
    )()

    words = server.chunk_words(result, offset_seconds=10.0)

    assert [w["word"] for w in words] == ["سلام", "دنیا"]
    assert (words[0]["start"], words[1]["start"]) == (10.0, 10.5)
    assert words[1]["end"] == 10.66  # last token start + one 80 ms frame


def test_word_lasts_until_the_next_one_but_not_across_a_pause() -> None:
    words = [
        {"word": "یک", "start": 0.0, "end": 0.08},
        {"word": "دو", "start": 0.3, "end": 0.38},
        {"word": "سه", "start": 5.0, "end": 5.08},
    ]

    closed = server.close_word_gaps(words)

    assert closed[0]["end"] == 0.3  # touches the next word
    assert closed[1]["end"] == 0.98  # pause: at most 0.6 s after its last token


# --- language choice (votes come from Whisper; see choose_language) ---


@pytest.mark.parametrize(
    ("votes", "expected"),
    [
        (["fa"], "fa"),
        (["ar", "fa", "fa"], "fa"),  # persian-long-01 with Whisper tiny
        (["en", "fa", "fa"], "fa"),
        (["en", "en", "en"], "en"),  # the X video that came out as "است است"
        (["en"], "en"),
        (["ar"], "fa"),  # a short Persian clip heard as Arabic stays Persian
        (["fr"], "fa"),  # the 23 s Persian clip Whisper small heard as French
        (["ar", "ar", "ar"], "ar"),
        (["ar", "ar", "tr"], "ar"),
        (["ar", "tr", "de"], "fa"),  # no agreement: keep the old behaviour
        (["en", "de", "fr"], "fa"),
        ([], "fa"),
    ],
)
def test_choose_language(votes: list[str], expected: str) -> None:
    assert server.choose_language(votes) == expected


@pytest.mark.parametrize(
    ("text", "seconds", "expected"),
    [
        ("", 31, True),  # the English model on a Persian voice note
        ("Jesus, honey along.", 3, False),
        ("one two three", 60, True),
        (" ".join(["word"] * 300), 171, False),
    ],
)
def test_too_little_english(text: str, seconds: float, expected: bool) -> None:
    assert server.too_little_english(text, seconds) is expected


def test_short_audio_has_one_language_window() -> None:
    assert len(server.lid_windows(np.zeros(40 * SR, dtype=np.float32))) == 1


def test_long_audio_has_three_language_windows() -> None:
    windows = server.lid_windows(np.zeros(600 * SR, dtype=np.float32))
    assert [len(w) for w in windows] == [29 * SR] * 3


@pytest.fixture
def models(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[str]]:
    """Stub decoding and the three models; record which recognizer ran."""
    ran: dict[str, list[str]] = {"model": [], "votes": ["en", "en", "en"]}
    monkeypatch.setattr(server, "decode_audio", lambda data: np.zeros(100 * SR, dtype=np.float32))
    monkeypatch.setattr(server, "english_available", lambda: True)
    monkeypatch.setattr(server, "detector_available", lambda: True)
    monkeypatch.setattr(server, "detect_votes", lambda audio: list(ran["votes"]))

    english = " ".join(["hello"] * 300)

    def fake_samples(audio: np.ndarray, language: str = "fa") -> tuple[str, list]:
        ran["model"].append(language)
        return (ran.get("english", english) if language == "en" else "سلام"), []

    monkeypatch.setattr(server, "transcribe_samples", fake_samples)
    monkeypatch.setattr(server, "recognizer", lambda: None)
    monkeypatch.setattr(server, "english_recognizer", lambda: None)
    monkeypatch.setattr(server, "language_detector", lambda: None)
    return ran


def test_auto_sends_english_to_the_english_model(models: dict[str, list[str]]) -> None:
    with TestClient(server.app) as client:
        resp = client.post("/audio/transcriptions", data={"language": "auto"}, files={"file": ("a.ogg", b"OggS")})
    assert resp.status_code == 200
    assert resp.json()["language"] == "en"
    assert resp.json()["model"] == server.EN_MODEL_NAME
    assert models["model"] == ["en"]


def test_auto_refuses_another_language_without_transcribing(models: dict[str, list[str]]) -> None:
    models["votes"] = ["ar", "ar", "ar"]
    with TestClient(server.app) as client:
        resp = client.post("/audio/transcriptions", data={"language": "auto"}, files={"file": ("a.ogg", b"OggS")})
    assert resp.status_code == 422
    assert resp.json()["detail"] == {"code": "unsupported_language", "language": "ar", "seconds": 100.0}
    assert models["model"] == []


def test_default_language_is_persian_without_a_check(models: dict[str, list[str]]) -> None:
    models["votes"] = ["en", "en", "en"]
    with TestClient(server.app) as client:
        resp = client.post("/audio/transcriptions", files={"file": ("a.ogg", b"OggS")})
    assert resp.json()["language"] == "fa"
    assert models["model"] == ["fa"]


def test_auto_without_english_model_falls_back_to_persian(
    models: dict[str, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server, "english_available", lambda: False)
    with TestClient(server.app) as client:
        resp = client.post("/audio/transcriptions", data={"language": "auto"}, files={"file": ("a.ogg", b"OggS")})
    assert resp.json()["language"] == "fa"


def test_english_that_writes_nothing_is_redone_in_persian(models: dict) -> None:
    models["english"] = ""  # what the English model gives for Persian speech
    with TestClient(server.app) as client:
        resp = client.post("/audio/transcriptions", data={"language": "auto"}, files={"file": ("a.ogg", b"OggS")})
    assert resp.json()["language"] == "fa"
    assert resp.json()["text"] == "سلام"
    assert models["model"] == ["en", "fa"]


def test_one_window_of_another_language_stays_persian(models: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "decode_audio", lambda data: np.zeros(23 * SR, dtype=np.float32))
    models["votes"] = ["fr"]
    with TestClient(server.app) as client:
        resp = client.post("/audio/transcriptions", data={"language": "auto"}, files={"file": ("a.ogg", b"OggS")})
    assert resp.status_code == 200
    assert resp.json()["language"] == "fa"


@pytest.mark.parametrize("seconds", [0, 0.5])
def test_no_language_check_on_empty_or_tiny_audio(monkeypatch: pytest.MonkeyPatch, seconds: float) -> None:
    """sherpa-onnx segfaults on empty input; the check must not even start."""

    def explode() -> None:
        raise AssertionError("detector must not be used")

    monkeypatch.setattr(server, "language_detector", explode)
    assert server.detect_votes(np.zeros(int(seconds * SR), dtype=np.float32)) == []


def test_a_few_milliseconds_at_the_end_are_not_decoded(monkeypatch: pytest.MonkeyPatch) -> None:
    """A split can leave a sliver; near-empty input can crash sherpa-onnx."""
    seen: list[int] = []

    class Stream:
        result = type("R", (), {"text": "x", "tokens": [], "timestamps": []})()

        def accept_waveform(self, rate: int, samples: np.ndarray) -> None:
            seen.append(len(samples))

    model = type("M", (), {"create_stream": lambda self: Stream(), "decode_stream": lambda self, s: None})()
    monkeypatch.setattr(server, "english_recognizer", lambda: model)
    monkeypatch.setattr(server, "split_points", lambda audio: [(0, 30 * SR), (30 * SR, 30 * SR + 100)])
    server.transcribe_samples(np.zeros(30 * SR + 100, dtype=np.float32), "en")
    assert seen == [30 * SR]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_a_phone_recording_with_its_index_at_the_end_is_decoded(tmp_path: Path) -> None:
    # 2026-10-31: a 30-minute phone .m4a decoded as 0 seconds from a pipe.
    path = tmp_path / "phone.m4a"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi",
         "-i", "sine=frequency=440:duration=3", "-c:a", "aac", str(path)],
        check=True,
    )  # fmt: skip
    data = path.read_bytes()
    assert data.find(b"moov") > data.find(b"mdat")  # index after the audio

    audio = server.decode_audio(data)

    assert abs(len(audio) / server.SAMPLE_RATE - 3) < 0.2


def test_input_that_decodes_to_nothing_is_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    done = SimpleNamespace(returncode=0, stdout=b"", stderr=b"")
    monkeypatch.setattr(server.subprocess, "run", lambda *_, **__: done)

    with pytest.raises(ValueError, match="no audio"):
        server.decode_audio(b"not really audio")


def test_persian_goes_whole_to_the_worker_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    """tinyasr cuts at pauses itself: Persian audio is not chunked here."""
    seen: list[int] = []

    class Pool:
        def transcribe(self, audio: np.ndarray) -> tuple[str, list]:
            seen.append(len(audio))
            return "سلام", [{"word": "سلام", "start": 0.0, "end": 0.5}]

    monkeypatch.setattr(server, "recognizer", lambda: Pool())
    text, words = server.transcribe_samples(np.zeros(100 * SR, dtype=np.float32))
    assert (text, seen, words[0]["word"]) == ("سلام", [100 * SR], "سلام")
    assert words[0]["end"] == 0.5


def test_persian_sliver_is_not_sent_to_the_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "recognizer", lambda: pytest.fail("worker must not run"))
    assert server.transcribe_samples(np.zeros(100, dtype=np.float32)) == ("", [])


# --- language=any: Telegram TinyASR packs ---

REAL_RUN_TINY = server.run_tiny


@pytest.fixture
def packs(models: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict:
    """Two packs on disk, and a language check that answers ``models["lid"]``."""
    for name in ("ar", "nl-sv-no-da-is-af", "en-ru-uk", "ku"):
        (tmp_path / f"{name}.tzf").touch()
    monkeypatch.setattr(server, "TINY_DIR", tmp_path)
    models["lid"] = [["ar", 0.99]]
    monkeypatch.setattr(
        server, "run_tiny", lambda args, clips, timeout=0: [{"speech": 9.0, "top": [top]} for top in models["lid"]]
    )
    return models


def _post_any() -> object:
    with TestClient(server.app) as client:
        return client.post("/audio/transcriptions", data={"language": "auto", "any_language": "true"}, files={"file": ("a.ogg", b"OggS")})


@pytest.mark.parametrize(("speech", "sure", "expected"), [(1.4, 0.94, None), (8.6, 0.67, None), (8.6, 0.8, "az")])
def test_a_short_or_doubtful_clip_is_left_to_whisper(
    monkeypatch: pytest.MonkeyPatch, speech: float, sure: float, expected: str | None
) -> None:
    """2026-12-31: 1.4 s of Persian was heard as Azerbaijani at 0.94, Kurdish as Amharic at 0.67."""
    monkeypatch.setattr(server, "run_tiny", lambda *_: [{"speech": speech, "top": [["az", sure]]}])
    assert server.tiny_language(np.zeros(server.SAMPLE_RATE * 5, dtype=np.float32)) == expected


def test_any_writes_arabic_that_auto_refuses(packs: dict) -> None:
    """2026-12-31: a 99 s Arabic video was refused after the bot had promised its text."""
    packs["lid"] = [["ar", 0.99], ["ar", 0.95], ["ar", 0.97]]
    resp = _post_any()
    assert resp.status_code == 200
    assert (resp.json()["language"], resp.json()["model"]) == ("ar", "telegram-tinyasr-ar")
    assert packs["model"] == ["ar"]


@pytest.mark.parametrize(
    ("lid", "whisper", "expected"),
    [
        ([["fa", 0.7], ["ar", 0.9], ["ar", 0.9]], ["ar"] * 3, "fa"),  # one Persian window decides
        ([["fa", 0.3], ["ar", 0.9], ["ar", 0.9]], ["ar"] * 3, "ar"),  # perhaps Persian: Whisper decides
        ([["hu", 0.4]], ["fa"], "fa"),  # not sure: the Whisper check decides
        ([["other", 0.9]] * 3, ["ar"] * 3, "ar"),  # Whisper names a language with a pack
        ([["en", 0.95]] * 3, ["fa"], "en"),  # English keeps its own model
        ([["ar", 0.9], ["ru", 0.9], ["ku-Sorani", 0.9]], ["fa"], "fa"),  # no agreement
    ],
)
def test_any_chooses_the_language(packs: dict, lid: list, whisper: list[str], expected: str) -> None:
    packs["lid"], packs["votes"] = lid, whisper
    resp = _post_any()
    assert resp.json()["language"] == expected
    assert packs["model"] == [expected]


def test_a_broken_language_check_leaves_persian_and_english_working(
    packs: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    worker = tmp_path / "worker"
    worker.write_text("#!/bin/sh\necho ready\necho not-json\n")
    worker.chmod(0o755)
    monkeypatch.setattr(server, "TINY_BIN", str(worker))
    monkeypatch.setattr(server, "run_tiny", REAL_RUN_TINY)
    packs["votes"] = ["en"] * 3
    failed = server.health()["language_check_failures"]
    assert _post_any().json()["language"] == "en"
    assert server.health()["language_check_failures"] == failed + 1


def test_worker_replies_are_read_in_order_and_a_missing_one_is_an_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    worker = tmp_path / "worker"
    worker.write_text("#!/bin/sh\necho ready\nwhile read -r f; do echo \"{\\\"text\\\": \\\"$(basename $f)\\\"}\"; done\n")
    worker.chmod(0o755)
    monkeypatch.setattr(server, "TINY_BIN", str(worker))
    clip = np.zeros(10, dtype=np.float32)
    assert [r["text"] for r in server.run_tiny([], [clip, clip])] == ["0.s16", "1.s16"]
    worker.write_text("#!/bin/sh\ncat >/dev/null\necho ready\n")
    with pytest.raises(RuntimeError, match="0 of 1 replies"):
        server.run_tiny([], [clip])


def test_any_refuses_a_language_without_a_pack(packs: dict) -> None:
    packs["lid"], packs["votes"] = [["sw", 0.9]] * 3, ["sw"] * 3
    resp = _post_any()
    assert resp.status_code == 422
    assert resp.json()["detail"]["language"] == "sw"


def test_auto_still_refuses_a_language_that_has_a_pack(packs: dict) -> None:
    """The paid economy tier relies on it to move the file to the standard model."""
    packs["votes"] = ["ar"] * 3
    with TestClient(server.app) as client:
        resp = client.post("/audio/transcriptions", data={"language": "auto"}, files={"file": ("a.ogg", b"OggS")})
    assert resp.status_code == 422


def test_pack_languages_come_from_the_file_names(packs: dict) -> None:
    found = server.tiny_packs()
    assert found["sv"].stem == found["nn"].stem == "nl-sv-no-da-is-af"
    assert {"ar", "ru", "uk", "ku-Sorani", "ku-Kurmanji"} <= set(found)
    assert "ku" not in found


# --- engine=telegram: only the packs, asked for by name ---


def _post_telegram(**data: str) -> object:
    with TestClient(server.app) as client:
        return client.post("/audio/transcriptions", data={"engine": "telegram", **data}, files={"file": ("a.ogg", b"OggS")})


@pytest.mark.parametrize(
    ("asked", "code"),
    [("ar", "ar"), ("AR", "ar"), ("ru-RU", "ru"), ("ckb", "ku-Sorani"), ("ku", "ku-Kurmanji"), ("en", "en"), ("nb", "no")],
)
def test_telegram_writes_the_named_language(packs: dict, monkeypatch: pytest.MonkeyPatch, asked: str, code: str) -> None:
    monkeypatch.setattr(server, "transcribe_tiny", lambda audio, language: (language, []))
    body = _post_telegram(language=asked).json()
    assert (body["text"], body["language"], body["model"]) == (code, code, f"telegram-tinyasr-{code}")


def test_telegram_hears_the_language_when_none_is_named(packs: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "transcribe_tiny", lambda audio, language: (language, []))
    assert _post_telegram(language="auto").json()["language"] == "ar"


def test_telegram_takes_the_likeliest_language_not_persian(packs: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "transcribe_tiny", lambda audio, language: (language, []))
    packs["lid"], packs["votes"] = [["ru", 0.4]], ["fa"]
    assert _post_telegram(language="auto").json()["language"] == "ru"


def test_telegram_refuses_when_the_likeliest_language_has_no_pack(packs: dict) -> None:
    packs["lid"] = [["ca", 0.4], ["ru", 0.2]]
    resp = _post_telegram(language="auto")
    assert (resp.status_code, resp.json()["detail"]["language"]) == (422, "ca")


def test_telegram_refuses_a_language_without_a_pack(packs: dict) -> None:
    resp = _post_telegram(language="sw")
    assert (resp.status_code, resp.json()["detail"]["language"]) == (422, "sw")


def test_languages_lists_every_pack_language(packs: dict, tmp_path: Path) -> None:
    (tmp_path / "en-fa.tzf").touch()
    with TestClient(server.app) as client:
        rows = {row["id"]: row["pack"] for row in client.get("/languages").json()["data"]}
    assert rows["ar"] == "ar"
    assert rows["en"] == rows["fa"] == "en-fa"
    assert set(rows) == set(server.tiny_packs())


def test_the_persian_and_english_packs_change_nothing_for_the_other_callers(packs: dict, tmp_path: Path) -> None:
    (tmp_path / "en-fa.tzf").touch()
    packs["lid"] = [["fa", 0.95]] * 3
    body = _post_any().json()
    assert (body["language"], body["model"]) == ("fa", server.MODEL_NAME)
