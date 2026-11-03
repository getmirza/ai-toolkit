"""Base64 / data-URL inputs are stored in Media, never in the task document."""

import base64
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from apps.ocr.models import OcrTask
from apps.transcribe import chunker_ffmpeg
from apps.transcribe.models import TranscribeTask
from utils import content_cache, inline_source, task_routes

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("db")]

AUDIO = b"RIFF" + bytes(range(256)) * 400
DATA_URL = f"data:audio/wav;base64,{base64.b64encode(AUDIO).decode()}"
REFERENCE = "media:file-123"


@pytest.fixture
def owner():
    return {"tenant_id": "tenant", "user_id": str(uuid4()), "workspace_id": "ws"}


@pytest.fixture
def media(monkeypatch):
    """Fake Media: upload remembers the bytes, download returns them."""
    stored: dict[str, bytes] = {}

    async def upload(file, **kwargs):
        stored["file-123"] = file.getvalue()
        stored["kwargs"] = kwargs
        return SimpleNamespace(storage_uri=REFERENCE)

    async def download(uri):
        assert uri == REFERENCE
        return stored["file-123"]

    monkeypatch.setattr(inline_source, "upload_file_durable", upload)
    for module in (
        "apps.transcribe.schemas",
        "apps.ocr.schemas",
        "apps.transcribe.chunker_ffmpeg",
    ):
        monkeypatch.setattr(f"{module}.download_by_storage_uri", download)
    return stored


async def test_offload_stores_bytes_and_returns_reference(media):
    result = await inline_source.offload_data_url(
        DATA_URL, user_id="u", workspace_id="w"
    )

    assert result == REFERENCE
    assert media["file-123"] == AUDIO
    assert media["kwargs"]["content_type"] == "audio/wav"
    assert media["kwargs"]["workspace_id"] == "w"


async def test_offload_keeps_data_url_when_media_is_down(monkeypatch):
    monkeypatch.setattr(
        inline_source, "upload_file_durable", AsyncMock(side_effect=OSError("down"))
    )
    assert await inline_source.offload_data_url(DATA_URL, user_id="u") == DATA_URL


async def test_offload_keeps_undecodable_payload():
    assert await inline_source.offload_data_url("data:a/b;base64,@@@", user_id="u") == (
        "data:a/b;base64,@@@"
    )


@pytest.mark.parametrize("model", [TranscribeTask, OcrTask])
async def test_create_stores_only_the_reference(monkeypatch, media, owner, model):
    monkeypatch.setattr(task_routes.auth, "authorize_create_on_behalf", AsyncMock())
    monkeypatch.setattr(task_routes, "require_tenant_id", lambda _u: owner["tenant_id"])
    monkeypatch.setattr(task_routes, "require_user_id", lambda _u: owner["user_id"])
    monkeypatch.setattr(
        content_cache, "reuse_or_register", AsyncMock(return_value=False)
    )
    monkeypatch.setattr(model, "emit_signals", AsyncMock())
    router = SimpleNamespace(model=model, get_user=AsyncMock(return_value=object()))
    data = SimpleNamespace(
        user_id=None,
        workspace_id="ws",
        model_dump=lambda exclude_none=True: {"file_url": DATA_URL},
    )
    background = SimpleNamespace(add_task=lambda *a, **k: None)

    item = await task_routes.create_and_start_task(router, None, data, background)

    assert item.file_url == REFERENCE
    saved = await model.find_one({"uid": item.uid})
    assert saved.file_url == REFERENCE
    assert media["kwargs"]["user_id"] == owner["user_id"]


async def test_other_models_keep_their_input(monkeypatch, owner):
    """Only tasks that opt in are changed."""
    upload = AsyncMock()
    monkeypatch.setattr(inline_source, "upload_file_durable", upload)
    monkeypatch.setattr(task_routes.auth, "authorize_create_on_behalf", AsyncMock())
    monkeypatch.setattr(task_routes, "require_tenant_id", lambda _u: owner["tenant_id"])
    monkeypatch.setattr(task_routes, "require_user_id", lambda _u: owner["user_id"])
    monkeypatch.setattr(
        content_cache, "reuse_or_register", AsyncMock(return_value=False)
    )
    created = {}

    async def create_item(values):
        created.update(values)
        return SimpleNamespace(start_processing=AsyncMock())

    model = SimpleNamespace(create_item=create_item, model_fields={})
    router = SimpleNamespace(model=model, get_user=AsyncMock(return_value=object()))
    data = SimpleNamespace(
        user_id=None,
        workspace_id=None,
        model_dump=lambda exclude_none=True: {"file_url": DATA_URL},
    )
    await task_routes.create_and_start_task(
        router, None, data, SimpleNamespace(add_task=lambda *a, **k: None)
    )
    assert created["file_url"] == DATA_URL
    upload.assert_not_called()


@pytest.mark.parametrize("model", [TranscribeTask, OcrTask])
async def test_legacy_data_url_is_redacted_on_every_output(owner, model):
    task = await model.create_item({**owner, "file_url": DATA_URL})

    placeholder = inline_source.redact_file_url(DATA_URL)
    assert placeholder.startswith("data-url-omitted (")
    # API responses are JSON-mode dumps.
    assert task.model_dump(mode="json")["file_url"] == placeholder
    assert json.loads(task.model_dump_json())["file_url"] == placeholder
    # Webhook payload: the raw file is left out altogether.
    webhook = task.model_dump(exclude=task.webhook_exclude_fields)
    assert "file_url" not in webhook
    assert DATA_URL[:80] not in json.dumps(webhook, default=str)
    assert DATA_URL not in repr(task)


async def test_redaction_does_not_change_what_is_stored(owner):
    """The guard is output-only: a legacy row is still processable and intact."""
    task = await TranscribeTask.create_item({**owner, "file_url": DATA_URL})
    saved = await TranscribeTask.find_one({"uid": task.uid})

    assert saved.file_url == DATA_URL
    assert (await saved.file_content()).getvalue() == AUDIO


@pytest.mark.parametrize("model", [TranscribeTask, OcrTask])
async def test_task_reads_bytes_from_the_reference(media, owner, model):
    media["file-123"] = AUDIO
    task = await model.create_item({**owner, "file_url": REFERENCE})

    assert (await task.file_content()).getvalue() == AUDIO
    assert task.model_dump(mode="json")["file_url"] == REFERENCE
    assert "file_url" in task.model_dump(exclude=task.webhook_exclude_fields)


async def test_chunker_reads_the_reference(media, tmp_path):
    media["file-123"] = AUDIO
    target = tmp_path / "source.audio"

    await chunker_ffmpeg._download_audio(REFERENCE, target)

    assert target.read_bytes() == AUDIO


async def test_cache_key_is_the_same_for_inline_and_reference(owner):
    """Inline sources are outside the URL cache; the reference must stay there."""
    inline = await TranscribeTask.create_item({**owner, "file_url": DATA_URL})
    stored = await TranscribeTask.create_item({**owner, "file_url": REFERENCE})
    ocr = await OcrTask.create_item({**owner, "file_url": REFERENCE})

    assert await content_cache.cache_key(inline) is None
    assert await content_cache.cache_key(stored) is None
    assert await content_cache.cache_key(ocr) is None
