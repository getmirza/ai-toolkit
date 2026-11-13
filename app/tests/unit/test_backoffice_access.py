"""Back-office authorization, audit trail and note validation."""

from __future__ import annotations

import httpx
import pytest
from usso import UserData

from apps.backoffice.models import BackofficeAudit
from tests.unit.backoffice_support import (
    ADMIN_SCOPE,
    READ_SCOPE,
    TENANT,
    UPDATE_SCOPE,
    api_key,
    as_caller,
    human,
    new_user,
    seed_insight,
    seed_task,
)

pytestmark = pytest.mark.unit
USER_SCOPE_CREATE = "create:ai/backoffice"


@pytest.mark.usefixtures("cleanup")
class TestAuthorization:
    async def test_no_token_is_401(self, client: httpx.AsyncClient) -> None:
        response = await client.get("/backoffice/summary")
        assert response.status_code == 401

    async def test_signed_in_without_scope_is_403(
        self, client: httpx.AsyncClient
    ) -> None:
        with as_caller(human()):
            response = await client.get("/backoffice/summary")
        assert response.status_code == 403
        assert "backoffice_forbidden" in response.text

    async def test_read_scope_views(self, client: httpx.AsyncClient) -> None:
        with as_caller(human(READ_SCOPE)):
            response = await client.get("/backoffice/summary")
        assert response.status_code == 200

    async def test_read_scope_cannot_write_notes(
        self, client: httpx.AsyncClient
    ) -> None:
        uid = await seed_task("TranscribeTask", new_user())
        with as_caller(human(READ_SCOPE)):
            response = await client.post(
                f"/backoffice/tasks/transcribe/{uid}/notes", json={"rating": 1}
            )
        assert response.status_code == 403

    async def test_create_scope_is_too_low_for_notes(
        self, client: httpx.AsyncClient
    ) -> None:
        uid = await seed_task("TranscribeTask", new_user())
        with as_caller(human(USER_SCOPE_CREATE)):
            response = await client.post(
                f"/backoffice/tasks/transcribe/{uid}/notes", json={"rating": 1}
            )
        assert response.status_code == 403

    async def test_update_scope_writes_notes(self, client: httpx.AsyncClient) -> None:
        uid = await seed_task("TranscribeTask", new_user())
        with as_caller(human(UPDATE_SCOPE)):
            response = await client.post(
                f"/backoffice/tasks/transcribe/{uid}/notes", json={"rating": 1}
            )
        assert response.status_code == 201

    async def test_admin_service_key_can_view(self, client: httpx.AsyncClient) -> None:
        with as_caller(api_key(ADMIN_SCOPE)):
            response = await client.get(
                "/backoffice/summary", headers={"x-api-key": "k"}
            )
        assert response.status_code == 200

    async def test_admin_service_key_cannot_reveal(
        self, client: httpx.AsyncClient
    ) -> None:
        user_id = new_user()
        with as_caller(api_key(ADMIN_SCOPE)):
            response = await client.post(
                f"/backoffice/users/{user_id}/reveal-contact",
                headers={"x-api-key": "k"},
            )
        assert response.status_code == 403
        assert "human_required" in response.text

    async def test_backoffice_scoped_api_key_cannot_reveal(
        self, client: httpx.AsyncClient
    ) -> None:
        with as_caller(api_key(READ_SCOPE)):
            response = await client.post(
                f"/backoffice/users/{new_user()}/reveal-contact",
                headers={"x-api-key": "k"},
            )
        assert response.status_code == 403

    async def test_admin_service_key_cannot_read_full_task(
        self, client: httpx.AsyncClient
    ) -> None:
        uid = await seed_task("OcrTask", new_user())
        with as_caller(api_key(ADMIN_SCOPE)):
            response = await client.get(
                f"/backoffice/tasks/ocr/{uid}", headers={"x-api-key": "k"}
            )
        assert response.status_code == 403
        assert "human_required" in response.text

    async def test_human_with_scope_can_reveal(self, client: httpx.AsyncClient) -> None:
        with as_caller(human(READ_SCOPE)):
            response = await client.post(
                f"/backoffice/users/{new_user()}/reveal-contact"
            )
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"


@pytest.mark.usefixtures("cleanup")
class TestAudit:
    async def test_task_view_is_audited_without_values(
        self, client: httpx.AsyncClient
    ) -> None:
        phone = "+989120000001"
        user_id = new_user()
        uid = await seed_task(
            "TranscribeTask",
            user_id,
            meta_data={"platform": "telegram", "phone_number": phone},
        )
        caller = human(READ_SCOPE)
        with as_caller(caller):
            response = await client.get(f"/backoffice/tasks/transcribe/{uid}")
        assert response.status_code == 200
        assert phone not in response.text
        row = await BackofficeAudit.find_one({"target": f"task:transcribe:{uid}"})
        assert row is not None
        assert row.action == "view_task"
        assert row.admin_user_id == caller.sub
        assert phone not in row.model_dump_json()

    async def test_reveal_is_audited_without_values(
        self, client: httpx.AsyncClient
    ) -> None:
        phone = "+989120000002"
        telegram_id = "424242424"
        user_id = new_user()
        await seed_insight(user_id, phone_number=phone, telegram_user_id=telegram_id)
        caller = human(READ_SCOPE)
        with as_caller(caller):
            response = await client.post(f"/backoffice/users/{user_id}/reveal-contact")
        assert response.status_code == 200
        assert response.json()["phone"] == phone
        row = await BackofficeAudit.find_one({
            "target": f"user:{user_id}",
            "action": "reveal_contact",
        })
        assert row is not None
        assert row.admin_user_id == caller.sub
        dumped = row.model_dump_json()
        assert phone not in dumped
        assert telegram_id not in dumped

    async def test_audit_list_returns_caller_rows(
        self, client: httpx.AsyncClient
    ) -> None:
        caller = human(READ_SCOPE)
        with as_caller(caller):
            await client.get("/backoffice/users")
            await client.get("/backoffice/users")
            response = await client.get(
                "/backoffice/audit",
                params={"admin_user_id": caller.sub, "limit": 1},
            )
        body = response.json()
        assert body["total"] == 2
        assert len(body["items"]) == 1
        assert body["items"][0]["action"] == "list_users"


@pytest.mark.usefixtures("cleanup")
class TestNotes:
    @pytest.mark.parametrize(
        "payload",
        [
            {"rating": 2},
            {"rating": 0.5},
            {},
            {"note": "   "},
            {"note": "x" * 2001},
            {"tags": [str(i) for i in range(11)]},
            {"tags": ["t" * 33]},
        ],
    )
    async def test_invalid_notes_are_422(
        self, client: httpx.AsyncClient, payload: dict
    ) -> None:
        uid = await seed_task("TranscribeTask", new_user())
        with as_caller(human(UPDATE_SCOPE)):
            response = await client.post(
                f"/backoffice/tasks/transcribe/{uid}/notes", json=payload
            )
        assert response.status_code == 422

    async def test_valid_note_is_stored_with_admin_and_time(
        self, client: httpx.AsyncClient
    ) -> None:
        uid = await seed_task("OcrTask", new_user())
        caller = human(UPDATE_SCOPE, READ_SCOPE)
        with as_caller(caller):
            created = await client.post(
                f"/backoffice/tasks/ocr/{uid}/notes",
                json={"rating": -1, "note": " wrong table ", "tags": ["table"]},
            )
            detail = await client.get(f"/backoffice/tasks/ocr/{uid}")
        assert created.status_code == 201
        body = created.json()
        assert body["admin_user_id"] == caller.sub
        assert body["note"] == "wrong table"
        assert body["created_at"]
        notes = detail.json()["admin_notes"]
        assert [n["rating"] for n in notes] == [-1]
        assert notes[0]["tags"] == ["table"]

    async def test_note_on_unknown_task_is_404(self, client: httpx.AsyncClient) -> None:
        with as_caller(human(UPDATE_SCOPE)):
            response = await client.post(
                "/backoffice/tasks/ocr/does-not-exist/notes", json={"rating": 1}
            )
        assert response.status_code == 404

    async def test_audit_list_filters_by_action(
        self, client: httpx.AsyncClient
    ) -> None:
        caller = human(READ_SCOPE)
        with as_caller(caller):
            await client.get("/backoffice/users")
            response = await client.get(
                "/backoffice/audit", params={"action": "reveal_contact"}
            )
        assert response.status_code == 200
        assert all(
            row["action"] == "reveal_contact" for row in response.json()["items"]
        )


@pytest.mark.usefixtures("cleanup")
class TestKeyOnBearer:
    """An API key sent as ``Authorization: Bearer`` (no x-api-key header)."""

    @pytest.fixture
    def key_on_bearer(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
        verify_response = {
            "sub": "bo-mirza-bot",
            "tenant_id": TENANT,
            "scopes": [ADMIN_SCOPE],
            "sub_type": "api_key",
            "amr": ["api_key"],
        }
        monkeypatch.setattr(
            "usso.auth.fetch_api_key_data",
            lambda url, key: UserData(**verify_response),
        )
        return {"Authorization": "Bearer uak-not-a-jwt"}

    async def test_bearer_key_cannot_reveal(
        self, client: httpx.AsyncClient, key_on_bearer: dict[str, str]
    ) -> None:
        response = await client.post(
            f"/backoffice/users/{new_user()}/reveal-contact", headers=key_on_bearer
        )
        assert response.status_code == 403
        assert "human_required" in response.text

    async def test_bearer_key_cannot_read_full_task(
        self, client: httpx.AsyncClient, key_on_bearer: dict[str, str]
    ) -> None:
        uid = await seed_task("OcrTask", new_user())
        response = await client.get(
            f"/backoffice/tasks/ocr/{uid}", headers=key_on_bearer
        )
        assert response.status_code == 403
        assert "human_required" in response.text

    async def test_bearer_key_with_nested_sub_type_is_not_a_person(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Verify response where the marker sits only inside ``claims``.
        nested = {
            "sub": "bo-svc",
            "tenant_id": TENANT,
            "scopes": [ADMIN_SCOPE],
            "claims": {"sub_type": "api_key"},
        }
        monkeypatch.setattr(
            "usso.auth.fetch_api_key_data", lambda url, key: UserData(**nested)
        )
        response = await client.post(
            f"/backoffice/users/{new_user()}/reveal-contact",
            headers={"Authorization": "Bearer uak-nested"},
        )
        assert response.status_code == 403

    async def test_bearer_key_marked_only_by_amr_is_not_a_person(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        amr_only = {
            "sub": "bo-svc",
            "tenant_id": TENANT,
            "scopes": [ADMIN_SCOPE],
            "amr": ["client_credentials"],
        }
        monkeypatch.setattr(
            "usso.auth.fetch_api_key_data", lambda url, key: UserData(**amr_only)
        )
        response = await client.post(
            f"/backoffice/users/{new_user()}/reveal-contact",
            headers={"Authorization": "Bearer uak-amr"},
        )
        assert response.status_code == 403

    async def test_a_person_with_a_jwt_is_still_allowed(
        self, client: httpx.AsyncClient
    ) -> None:
        with as_caller(human(READ_SCOPE)):
            response = await client.post(
                f"/backoffice/users/{new_user()}/reveal-contact"
            )
        assert response.status_code == 200


class TestTenantPin:
    async def test_other_tenant_is_refused(self, client: httpx.AsyncClient) -> None:
        other = UserData(
            sub="bo-other",
            tenant_id="someone-else",
            scopes=[READ_SCOPE],
            token_type="access",
        )
        with as_caller(other):
            response = await client.get("/backoffice/summary")
        assert response.status_code == 403
        assert "backoffice_tenant_forbidden" in response.text

    async def test_unset_tenant_fails_closed(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from server.config import Settings

        monkeypatch.setattr(Settings, "backoffice_tenant_id", None)
        with as_caller(human(READ_SCOPE)):
            response = await client.get("/backoffice/summary")
        assert response.status_code == 403
        assert "backoffice_tenant_forbidden" in response.text


class TestAccessProbe:
    """GET /backoffice/access only tells the menu if the caller may read."""

    async def test_permitted_person_is_allowed(self, client: httpx.AsyncClient) -> None:
        with as_caller(human(READ_SCOPE)):
            response = await client.get("/backoffice/access")
        assert response.status_code == 200
        assert response.json() == {"allowed": True}
        assert response.headers["cache-control"] == "no-store"

    async def test_no_scope_is_403(self, client: httpx.AsyncClient) -> None:
        with as_caller(human()):
            response = await client.get("/backoffice/access")
        assert response.status_code == 403
        assert "allowed" not in response.text

    async def test_other_tenant_is_403(self, client: httpx.AsyncClient) -> None:
        other = UserData(
            sub="bo-other",
            tenant_id="someone-else",
            scopes=[READ_SCOPE],
            token_type="access",
        )
        with as_caller(other):
            response = await client.get("/backoffice/access")
        assert response.status_code == 403

    @pytest.mark.parametrize("scope", [READ_SCOPE, ADMIN_SCOPE])
    async def test_api_key_is_403(self, client: httpx.AsyncClient, scope: str) -> None:
        with as_caller(api_key(scope)):
            response = await client.get(
                "/backoffice/access", headers={"x-api-key": "k"}
            )
        assert response.status_code == 403
        assert "human_required" in response.text

    async def test_no_token_is_401(self, client: httpx.AsyncClient) -> None:
        response = await client.get("/backoffice/access")
        assert response.status_code == 401

    async def test_writes_the_access_log_line(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from apps.backoffice import audit

        lines: list[str] = []
        monkeypatch.setattr(
            audit.logger,
            "info",
            lambda fmt, *args: lines.append(fmt % args),
        )
        caller = human(READ_SCOPE)
        with as_caller(caller):
            await client.get("/backoffice/access")
        assert len(lines) == 1
        assert "endpoint=access " in lines[0]
        assert f"admin={caller.sub} " in lines[0]

    async def test_writes_no_audit_row(self, client: httpx.AsyncClient) -> None:
        before = await BackofficeAudit.find_all().count()
        with as_caller(human(READ_SCOPE)):
            response = await client.get("/backoffice/access")
        assert response.status_code == 200
        assert await BackofficeAudit.find_all().count() == before
