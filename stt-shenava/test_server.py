"""Unit tests for chunking and the HTTP contract (model calls are stubbed)."""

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
    monkeypatch.setattr(server, "transcribe_bytes", lambda data: ("سلام دنیا", 1.5, words))
    with TestClient(server.app) as test_client:
        yield test_client


def test_transcriptions_returns_openai_shape(client: TestClient) -> None:
    resp = client.post(
        "/audio/transcriptions",
        data={"model": "shenava-koochik-v1.0", "language": "fa"},
        files={"file": ("a.ogg", b"OggS")},
    )
    assert resp.status_code == 200
    assert resp.json()["text"] == "سلام دنیا"


def test_empty_file_is_rejected(client: TestClient) -> None:
    resp = client.post("/audio/transcriptions", files={"file": ("a.ogg", b"")})
    assert resp.status_code == 400


def test_undecodable_file_is_400(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(_: bytes) -> tuple[str, float, list]:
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
