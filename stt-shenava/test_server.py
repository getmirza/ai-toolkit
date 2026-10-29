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
    monkeypatch.setattr(server, "transcribe_bytes", lambda data: ("سلام دنیا", 1.5))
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
    def broken(_: bytes) -> tuple[str, float]:
        raise ValueError("ffmpeg could not decode the input")

    monkeypatch.setattr(server, "transcribe_bytes", broken)
    resp = client.post("/audio/transcriptions", files={"file": ("a.ogg", b"junk")})
    assert resp.status_code == 400
