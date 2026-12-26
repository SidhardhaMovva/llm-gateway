"""Tests for the OpenAI-shaped error body on the /v1 surface.

Clients parse failures as {"error": {"message", "type", "code",
"param"}}; FastAPI's default {"detail": ...} would leave them with
an empty error for every rejection the gateway raises itself. The
dashboard is the gateway's own interface and keeps the default body.
"""
import json

from fastapi.testclient import TestClient

from app import main
from app.errors import openai_error_response
from app.main import app

VALID = {"model": "gpt-4", "messages": [{"role": "user", "content": "Hi"}]}


def _body(response) -> dict:
    return json.loads(response.body)


def test_validation_error_names_the_offending_field():
    client = TestClient(app)
    resp = client.post("/v1/chat/completions", json={**VALID, "temperature": 5})
    assert resp.status_code == 422
    body = resp.json()
    assert "detail" not in body
    error = body["error"]
    assert error["type"] == "invalid_request_error"
    assert error["code"] == "invalid_request"
    assert error["param"] == "temperature"
    assert "temperature" in error["message"]


def test_unknown_v1_route_is_openai_shaped():
    client = TestClient(app)
    resp = client.post("/v1/embeddings", json={})
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "not_found"
    assert resp.json()["error"]["message"]


def test_wrong_method_on_chat_route_is_openai_shaped():
    client = TestClient(app)
    resp = client.get("/v1/chat/completions")
    assert resp.status_code == 405
    assert resp.json()["error"]["code"] == "method_not_allowed"


def test_dashboard_errors_keep_the_default_body(monkeypatch):
    monkeypatch.setenv("GATEWAY_ADMIN_KEY", "secret-admin-key")
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.get("/dashboard/usage")
    assert resp.status_code == 401
    assert resp.json() == {"detail": "Admin key required"}


def test_rate_limit_response_keeps_retry_after():
    resp = openai_error_response(
        429, "Rate limit exceeded", headers={"Retry-After": "17"}
    )
    assert resp.status_code == 429
    assert resp.headers["retry-after"] == "17"
    error = _body(resp)["error"]
    assert error["type"] == "rate_limit_error"
    assert error["code"] == "rate_limit_exceeded"
    assert error["message"] == "Rate limit exceeded"


def test_gateway_rejections_map_to_branchable_codes():
    cases = {
        401: ("authentication_error", "invalid_api_key"),
        402: ("billing_error", "daily_spend_cap_exceeded"),
        403: ("permission_error", "forbidden"),
        502: ("api_error", "provider_error"),
    }
    for status, (error_type, code) in cases.items():
        error = _body(openai_error_response(status, "nope"))["error"]
        assert (error["type"], error["code"]) == (error_type, code), status


def test_unhandled_error_is_shaped_and_leaks_nothing(monkeypatch):
    async def explode(request, body):
        raise RuntimeError("postgres://user:secret@db.internal/gateway")

    monkeypatch.setattr(main, "proxy_chat", explode)
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post("/v1/chat/completions", json=VALID)
    assert resp.status_code == 500
    error = resp.json()["error"]
    assert error["type"] == "api_error"
    assert "secret" not in error["message"]
    assert "postgres" not in resp.text
