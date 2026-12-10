"""
A completed TTS task must serialise to JSON (blocking create, GET by id).

Raw audio bytes are not UTF-8; before the fix FastAPI raised and the
blocking create returned 500 after the usage was already charged.
"""

import base64
import json

from apps.texttospeech.schemas import TextToSpeechTaskSchema

AUDIO = b"\xff\xfb\x90\x00\x00\x81\xfe"  # mp3-like, not valid UTF-8


def _task(data: bytes | None) -> TextToSpeechTaskSchema:
    return TextToSpeechTaskSchema(
        user_id="u", tenant_id="t", text="سلام", result_data=data
    )


def test_json_dump_encodes_audio_as_base64() -> None:
    dumped = _task(AUDIO).model_dump(mode="json")
    json.dumps(dumped)
    assert base64.b64decode(dumped["result_data"]) == AUDIO


def test_python_dump_keeps_raw_bytes_for_storage() -> None:
    assert _task(AUDIO).model_dump()["result_data"] == AUDIO


def test_json_dump_without_audio() -> None:
    assert _task(None).model_dump(mode="json")["result_data"] is None
