"""Unit tests for speaker numbering and the HTTP contract (the model is stubbed)."""

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

import server


def test_speakers_are_numbered_by_first_appearance_and_sorted() -> None:
    raw = [
        {"Start": 5.0, "End": 9.0, "Speaker": 0},
        {"Start": 0.0, "End": 5.0, "Speaker": 3},
        {"Start": 9.0, "End": 12.0, "Speaker": 3},
    ]

    assert server.number_speakers(raw) == [
        {"start": 0.0, "end": 5.0, "speaker": 1},
        {"start": 5.0, "end": 9.0, "speaker": 2},
        {"start": 9.0, "end": 12.0, "speaker": 1},
    ]


def test_empty_turns_are_dropped() -> None:
    raw = [{"Start": 3.0, "End": 3.0, "Speaker": 0}]

    assert server.number_speakers(raw) == []


def test_very_short_audio_has_no_turns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "decode_audio", lambda _: np.zeros(1000, dtype=np.float32))

    assert server.diarize_bytes(b"x") == ([], 1000 / server.SAMPLE_RATE)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(server, "load_model", lambda: (None, None))
    turns = [
        {"start": 0.0, "end": 4.0, "speaker": 1},
        {"start": 4.0, "end": 7.5, "speaker": 2},
    ]
    monkeypatch.setattr(server, "diarize_bytes", lambda data: (turns, 7.5))
    with TestClient(server.app) as test_client:
        yield test_client


def test_diarize_returns_turns(client: TestClient) -> None:
    resp = client.post("/diarize", files={"file": ("a.ogg", b"OggS")})

    assert resp.status_code == 200
    body = resp.json()
    assert body["num_speakers"] == 2
    assert body["duration"] == 7.5
    assert body["turns"][1] == {"start": 4.0, "end": 7.5, "speaker": 2}


def test_empty_file_is_rejected(client: TestClient) -> None:
    resp = client.post("/diarize", files={"file": ("a.ogg", b"")})

    assert resp.status_code == 400


def test_undecodable_file_is_400(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(_: bytes) -> tuple[list, float]:
        raise ValueError("ffmpeg could not decode the input")

    monkeypatch.setattr(server, "diarize_bytes", broken)
    resp = client.post("/diarize", files={"file": ("a.ogg", b"junk")})

    assert resp.status_code == 400


def test_health_reports_settings(client: TestClient) -> None:
    body = client.get("/health").json()

    assert body["status"] == "ok"
    assert body["model"] == server.MODEL_NAME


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
