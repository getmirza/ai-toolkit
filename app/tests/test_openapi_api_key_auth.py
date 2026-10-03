"""OpenAPI must let API clients enter USSO API keys in Swagger UI."""

from main import app


def effective_security(schema: dict, path: str, method: str) -> list[dict]:
    return schema["paths"][path][method].get("security", schema.get("security", []))


def test_openapi_documents_usso_api_key_authentication() -> None:
    schema = app.openapi()

    assert schema["components"]["securitySchemes"]["ApiKeyAuth"] == {
        "type": "apiKey",
        "in": "header",
        "name": "x-api-key",
    }
    assert schema["components"]["securitySchemes"]["BearerAuth"] == {
        "type": "http",
        "scheme": "bearer",
        "bearerFormat": "JWT",
    }
    assert schema["security"] == [
        {"ApiKeyAuth": []},
        {"BearerAuth": []},
    ]
    assert (
        effective_security(schema, "/api/ai/v1/artifacts", "post") == schema["security"]
    )
    assert effective_security(schema, "/api/ai/v1/health", "get") == []
    assert effective_security(schema, "/api/ai/v1/prompts/", "get") == []
    assert effective_security(schema, "/api/ai/v1/insights/events", "post") == [
        {"MirzaEventsKey": []}
    ]
    assert effective_security(
        schema, "/api/ai/v1/transcribes/{uid}/webhook", "post"
    ) == [{"TranscriptionWebhookToken": []}]
