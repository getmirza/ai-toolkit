"""Back-office blind listening test: samples, audio, per-admin ratings, export."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import httpx
import pytest
from usso import UserData

from apps.backoffice import listening
from apps.backoffice.models import BackofficeAudit
from server.config import Settings
from tests.unit.backoffice_support import (
    READ_SCOPE,
    UPDATE_SCOPE,
    api_key,
    as_caller,
    db,
    human,
)

pytestmark = pytest.mark.unit

RUN = "full-20261112"
MP3 = b"ID3\x04fake-mp3-bytes"
FORM = (
    "sample_id,reference_text,naturalness_1_to_5,intelligibility_1_to_5,notes\n"
    "S001,سلام دنیا,,,\n"
    'S002,"متن، با ویرگول",,,\n'
    "S003,سوم,,,\n"
)


@pytest.fixture
def listen_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "listening"
    run = root / RUN
    run.mkdir(parents=True)
    (run / "listening_form.csv").write_text(FORM, encoding="utf-8")
    for sid in ("S001", "S002", "S003"):
        (run / f"{sid}.mp3").write_bytes(MP3)
    # Things that must never be served or listed.
    (run / "S999.mp3").write_bytes(b"not in the form")
    (run / "key.json").write_text('{"S001": "engine-secret"}', encoding="utf-8")
    (root / "secret.txt").write_text("outside the run", encoding="utf-8")
    monkeypatch.setattr(Settings, "backoffice_listening_dir", str(root))
    return root


def _put(client: httpx.AsyncClient, sid: str, **body: object):
    return client.put(f"/backoffice/listening/{RUN}/ratings/{sid}", json=body)


@pytest.mark.usefixtures("cleanup")
class TestFeatureOff:
    async def test_unset_directory_lists_nothing(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(Settings, "backoffice_listening_dir", None)
        with as_caller(human(READ_SCOPE)):
            response = await client.get("/backoffice/listening")
        assert response.json() == {"configured": False, "items": []}

    async def test_unset_directory_has_no_run_or_audio(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(Settings, "backoffice_listening_dir", None)
        with as_caller(human(READ_SCOPE, UPDATE_SCOPE)):
            run = await client.get(f"/backoffice/listening/{RUN}")
            audio = await client.get(f"/backoffice/listening/{RUN}/audio/S001")
            rate = await _put(client, "S001", naturalness=3)
        assert (run.status_code, audio.status_code, rate.status_code) == (404,) * 3


@pytest.mark.usefixtures("cleanup", "listen_root")
class TestReading:
    async def test_lists_runs_with_zero_progress(
        self, client: httpx.AsyncClient
    ) -> None:
        with as_caller(human(READ_SCOPE)):
            body = (await client.get("/backoffice/listening")).json()
        assert body["configured"] is True
        assert body["items"] == [{"run_id": RUN, "total": 3, "done": 0}]

    async def test_run_returns_samples_without_engine_or_key_data(
        self, client: httpx.AsyncClient
    ) -> None:
        with as_caller(human(READ_SCOPE)):
            response = await client.get(f"/backoffice/listening/{RUN}")
        body = response.json()
        assert [s["sample_id"] for s in body["samples"]] == ["S001", "S002", "S003"]
        assert body["samples"][1]["text"] == "متن، با ویرگول"
        assert set(body["samples"][0]) == {
            "sample_id",
            "text",
            "naturalness",
            "intelligibility",
            "note",
            "verdict",
            "best",
        }
        assert "engine" not in response.text
        assert "secret" not in response.text
        assert "key.json" not in response.text

    async def test_unknown_run_is_404(self, client: httpx.AsyncClient) -> None:
        with as_caller(human(READ_SCOPE)):
            response = await client.get("/backoffice/listening/nope")
        assert response.status_code == 404

    async def test_unsafe_run_name_is_404(self, client: httpx.AsyncClient) -> None:
        with as_caller(human(READ_SCOPE)):
            response = await client.get("/backoffice/listening/..%2f..")
        assert response.status_code == 404


@pytest.mark.usefixtures("cleanup", "listen_root")
class TestAudio:
    async def test_streams_the_mp3(self, client: httpx.AsyncClient) -> None:
        with as_caller(human(READ_SCOPE)):
            response = await client.get(f"/backoffice/listening/{RUN}/audio/S001")
        assert response.status_code == 200
        assert response.content == MP3
        assert response.headers["content-type"] == "audio/mpeg"
        assert "private" in response.headers["cache-control"]

    @pytest.mark.parametrize(
        "sample_id", ["S999", "S004", "key", "..%2fsecret", "%2e%2e%2f%2e%2e%2fetc"]
    )
    async def test_sample_not_in_form_is_404(
        self, client: httpx.AsyncClient, sample_id: str
    ) -> None:
        with as_caller(human(READ_SCOPE)):
            response = await client.get(
                f"/backoffice/listening/{RUN}/audio/{sample_id}"
            )
        assert response.status_code == 404

    async def test_symlink_out_of_the_run_is_404(
        self, client: httpx.AsyncClient, listen_root: Path
    ) -> None:
        link = listen_root / RUN / "S002.mp3"
        link.unlink()
        link.symlink_to(listen_root / "secret.txt")
        with as_caller(human(READ_SCOPE)):
            response = await client.get(f"/backoffice/listening/{RUN}/audio/S002")
        assert response.status_code == 404

    async def test_api_key_is_refused(self, client: httpx.AsyncClient) -> None:
        with as_caller(api_key("admin:ai/*")):
            response = await client.get(f"/backoffice/listening/{RUN}/audio/S001")
        assert response.status_code == 403
        assert "human_required" in response.text


@pytest.mark.usefixtures("cleanup", "listen_root")
class TestRatings:
    async def test_read_scope_cannot_rate(self, client: httpx.AsyncClient) -> None:
        with as_caller(human(READ_SCOPE)):
            response = await _put(client, "S001", naturalness=3)
        assert response.status_code == 403

    async def test_api_key_cannot_rate(self, client: httpx.AsyncClient) -> None:
        with as_caller(api_key("admin:ai/*")):
            response = await _put(client, "S001", naturalness=3)
        assert response.status_code == 403
        assert "human_required" in response.text

    async def test_other_tenant_is_refused_everywhere(
        self, client: httpx.AsyncClient
    ) -> None:
        stranger = UserData(
            sub="bo-stranger",
            tenant_id="someone-else",
            scopes=["admin:ai/*"],
            token_type="access",
        )
        with as_caller(stranger):
            listed = await client.get("/backoffice/listening")
            audio = await client.get(f"/backoffice/listening/{RUN}/audio/S001")
            rate = await _put(client, "S001", naturalness=3)
            export = await client.get(f"/backoffice/listening/{RUN}/export")
        assert [r.status_code for r in (listed, audio, rate, export)] == [403] * 4

    async def test_saves_and_returns_the_rating(
        self, client: httpx.AsyncClient
    ) -> None:
        with as_caller(human(UPDATE_SCOPE, READ_SCOPE)):
            saved = await _put(
                client, "S001", naturalness=4, intelligibility=5, note="عدد غلط"
            )
            body = (await client.get(f"/backoffice/listening/{RUN}")).json()
        assert saved.status_code == 200
        first = body["samples"][0]
        assert (first["naturalness"], first["intelligibility"]) == (4, 5)
        assert first["note"] == "عدد غلط"
        assert body["done"] == 1
        assert body["total"] == 3

    async def test_one_click_verdict_counts_as_done_and_keeps_old_scores(
        self, client: httpx.AsyncClient
    ) -> None:
        with as_caller(human(UPDATE_SCOPE, READ_SCOPE)):
            await _put(client, "S001", naturalness=2, intelligibility=3)
            saved = await _put(
                client,
                "S001",
                naturalness=2,
                intelligibility=3,
                verdict="good",
                best=True,
            )
            await _put(client, "S002", verdict="reject")
            body = (await client.get(f"/backoffice/listening/{RUN}")).json()
            progress = (await client.get("/backoffice/listening")).json()
        assert saved.json()["verdict"] == "good" and saved.json()["best"] is True
        first, second, third = body["samples"]
        assert (first["naturalness"], first["intelligibility"]) == (2, 3)
        assert (first["verdict"], first["best"]) == ("good", True)
        assert (second["verdict"], second["best"]) == ("reject", False)
        assert (third["verdict"], third["best"]) == (None, False)
        assert body["done"] == 2
        assert progress["items"][0]["done"] == 2

    @pytest.mark.parametrize("verdict", ["great", "", 1])
    async def test_unknown_verdict_is_422(
        self, client: httpx.AsyncClient, verdict: object
    ) -> None:
        with as_caller(human(UPDATE_SCOPE)):
            response = await _put(client, "S001", verdict=verdict)
        assert response.status_code == 422

    async def test_rating_twice_keeps_one_row_with_latest_values(
        self, client: httpx.AsyncClient
    ) -> None:
        user = human(UPDATE_SCOPE, READ_SCOPE)
        with as_caller(user):
            await _put(client, "S001", naturalness=2, intelligibility=2)
            await _put(client, "S001", naturalness=5, intelligibility=None)
            body = (await client.get(f"/backoffice/listening/{RUN}")).json()
        rows = await db()["backoffice_listening_ratings"].count_documents({
            "admin_user_id": user.sub,
            "run_id": RUN,
            "sample_id": "S001",
        })
        assert rows == 1
        first = body["samples"][0]
        assert (first["naturalness"], first["intelligibility"]) == (5, None)
        assert body["done"] == 0

    @pytest.mark.parametrize(
        "body",
        [
            {"naturalness": 0},
            {"naturalness": 6},
            {"intelligibility": -1},
            {"intelligibility": 2.5},
            {"note": "x" * 501},
        ],
    )
    async def test_out_of_range_is_422(
        self, client: httpx.AsyncClient, body: dict[str, object]
    ) -> None:
        with as_caller(human(UPDATE_SCOPE)):
            response = await _put(client, "S001", **body)
        assert response.status_code == 422

    async def test_unknown_sample_is_404_and_stores_nothing(
        self, client: httpx.AsyncClient
    ) -> None:
        user = human(UPDATE_SCOPE)
        with as_caller(user):
            response = await _put(client, "S999", naturalness=3)
        assert response.status_code == 404
        assert (
            await db()["backoffice_listening_ratings"].count_documents({
                "admin_user_id": user.sub
            })
            == 0
        )

    async def test_each_admin_sees_only_own_ratings(
        self, client: httpx.AsyncClient
    ) -> None:
        with as_caller(human(UPDATE_SCOPE)):
            await _put(client, "S001", naturalness=1, intelligibility=1)
        with as_caller(human(READ_SCOPE)):
            body = (await client.get(f"/backoffice/listening/{RUN}")).json()
            progress = (await client.get("/backoffice/listening")).json()
        assert body["samples"][0]["naturalness"] is None
        assert progress["items"][0]["done"] == 0

    async def test_rating_writes_an_audit_row(self, client: httpx.AsyncClient) -> None:
        user = human(UPDATE_SCOPE)
        with as_caller(user):
            await _put(client, "S002", naturalness=3, note="private words")
        rows = await BackofficeAudit.find({"admin_user_id": user.sub}).to_list()
        assert [r.action for r in rows] == ["rate_listening"]
        assert rows[0].target == f"listening:{RUN}:S002"
        assert "private words" not in rows[0].model_dump_json()


@pytest.mark.usefixtures("cleanup", "listen_root")
class TestExport:
    async def test_csv_has_one_row_per_sample_in_form_order(
        self, client: httpx.AsyncClient
    ) -> None:
        with as_caller(human(UPDATE_SCOPE, READ_SCOPE)):
            await _put(
                client, "S002", naturalness=3, intelligibility=4, note='a,"b"\nc'
            )
            await _put(client, "S003", verdict="ok", best=True)
            response = await client.get(f"/backoffice/listening/{RUN}/export")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/csv")
        assert "attachment" in response.headers["content-disposition"]
        assert response.headers["cache-control"] == "no-store"
        rows = list(csv.reader(io.StringIO(response.text)))
        assert rows[0] == [
            "sample_id",
            "naturalness_1_to_5",
            "intelligibility_1_to_5",
            "notes",
            "verdict",
            "best",
        ]
        assert rows[1:] == [
            ["S001", "", "", "", "", ""],
            ["S002", "3", "4", 'a,"b"\nc', "", ""],
            ["S003", "", "", "", "ok", "1"],
        ]
        assert "engine" not in response.text


class TestPathGuards:
    def test_audio_path_rejects_traversal_and_unlisted_ids(
        self, tmp_path: Path
    ) -> None:
        run = tmp_path / RUN
        run.mkdir()
        (run / "listening_form.csv").write_text(FORM, encoding="utf-8")
        (run / "S001.mp3").write_bytes(MP3)
        root = str(tmp_path)
        assert listening.audio_path(root, RUN, "S001") == (run / "S001.mp3").resolve()
        for run_id, sid in [("..", "S001"), (RUN, "../S001"), (RUN, "S004"), (RUN, "")]:
            assert listening.audio_path(root, run_id, sid) is None

    def test_form_ignores_unsafe_sample_ids(self, tmp_path: Path) -> None:
        run = tmp_path / RUN
        run.mkdir()
        (run / "listening_form.csv").write_text(
            "sample_id,reference_text\n../etc/passwd,x\nS001,ok\n", encoding="utf-8"
        )
        samples = listening.read_samples(str(tmp_path), RUN)
        assert [s["sample_id"] for s in samples or []] == ["S001"]
