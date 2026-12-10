"""
Audio task responses must serialize to JSON (GlitchTip AI-TOOLKIT-35).

``POST /text-to-speech?blocking=true`` returns the finished task, whose
``result_data`` holds raw MP3 bytes. Pydantic's default JSON mode decodes bytes
as UTF-8, so the response crashed with a 500 after the audio was made and paid.
"""

import base64

import pytest
from fastapi.encoders import jsonable_encoder

from apps.texttospeech.schemas import TextToSpeechTaskSchema
from apps.voicemorph.schemas import VoiceMorphTaskSchema

# MP3 frame header: 0xFF 0xFB is not valid UTF-8.
AUDIO = b"ID3\x04\x00\x00\x00\x00\x00\x00\xff\xfb\x90\x64\x00" * 4


@pytest.mark.parametrize(
    "task",
    [
        TextToSpeechTaskSchema(
            user_id="u", tenant_id="t", text="سلام", result_data=AUDIO
        ),
        VoiceMorphTaskSchema(
            user_id="u", tenant_id="t", audio_url="https://x/a.mp3", result_data=AUDIO
        ),
    ],
    ids=["tts", "voicemorph"],
)
def test_result_data_serializes_as_base64(task) -> None:
    """The JSON response carries the audio as base64 instead of crashing."""
    dumped = task.model_dump(mode="json")
    assert base64.b64decode(dumped["result_data"]) == AUDIO
    task.model_dump_json()  # the path FastAPI's response serializer takes
    assert base64.b64decode(jsonable_encoder(task)["result_data"]) == AUDIO


def test_result_data_stays_bytes_for_storage() -> None:
    """Python-mode dumps (what Mongo stores) keep the raw bytes."""
    task = TextToSpeechTaskSchema(
        user_id="u", tenant_id="t", text="سلام", result_data=AUDIO
    )
    assert task.model_dump()["result_data"] == AUDIO
