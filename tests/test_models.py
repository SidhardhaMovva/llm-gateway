"""Tests for GET /v1/models and GET /v1/models/{model_id}.

The list answers for the calling tenant: a restricted tenant sees
its allowlist, an unrestricted tenant sees the known catalog, and
neither is offered a model the chat endpoint would reject. The
endpoints authenticate like chat; db access is monkeypatched away
by replacing authenticate_request in app.main.
"""
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app import main
from app.main import app
from app.model_catalog import (
    KNOWN_MODELS,
    get_model_for_tenant,
    list_models_for_tenant,
)
from app.security.api_keys import AuthenticatedTenant


# --- catalog rules ----------------------------------------------------------


def test_unrestricted_tenant_sees_the_known_catalog():
    for config in (None, {}, {"allowed_models": None}):
        entries = list_models_for_tenant(config)
        assert [e["id"] for e in entries] == list(KNOWN_MODELS)


def test_catalog_covers_both_providers_with_owners():
    entries = {e["id"]: e for e in list_models_for_tenant(None)}
    assert entries["gpt-4"]["owned_by"] == "openai"
    assert entries["claude-3-opus-20240229"]["owned_by"] == "anthropic"
    for entry in entries.values():
        assert entry["object"] == "model"
        assert entry["created"] == 0


def test_restricted_tenant_sees_exactly_its_allowlist():
    config = {"allowed_models": ["gpt-3.5-turbo", "claude-3-sonnet"]}
    entries = list_models_for_tenant(config)
    assert [e["id"] for e in entries] == ["gpt-3.5-turbo", "claude-3-sonnet"]


def test_allowlist_duplicates_are_listed_once():
    config = {"allowed_models": ["gpt-4", "gpt-4", "gpt-3.5-turbo"]}
    assert [e["id"] for e in list_models_for_tenant(config)] == [
        "gpt-4",
        "gpt-3.5-turbo",
    ]


def test_empty_allowlist_lists_no_models():
    assert list_models_for_tenant({"allowed_models": []}) == []


def test_retrieve_respects_the_allowlist_family_rule():
    config = {"allowed_models": ["claude-3-opus", "gpt-4"]}
    # A dated variant of a listed family is callable, so retrievable.
    entry = get_model_for_tenant(config, "claude-3-opus-20240229")
    assert entry["id"] == "claude-3-opus-20240229"
    # gpt-4 does not allow the gpt-4o family, here or on chat.
    assert get_model_for_tenant(config, "gpt-4o") is None
    assert get_model_for_tenant(config, "gpt-3.5-turbo") is None


def test_retrieve_unrestricted_is_the_catalog_only():
    assert get_model_for_tenant(None, "gpt-4")["id"] == "gpt-4"
    assert get_model_for_tenant(None, "some-unknown-model") is None


# --- endpoints --------------------------------------------------------------


def _patch_auth(monkeypatch, config):
    async def fake_authenticate(request):
        return AuthenticatedTenant(tenant_id="tenant-1", config=config)

    monkeypatch.setattr(main, "authenticate_request", fake_authenticate)


def test_list_endpoint_returns_openai_list_shape(monkeypatch):
    _patch_auth(monkeypatch, {"allowed_models": ["gpt-4"]})
    resp = TestClient(app).get("/v1/models")
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "list"
    assert [e["id"] for e in body["data"]] == ["gpt-4"]


def test_retrieve_endpoint_returns_the_model(monkeypatch):
    _patch_auth(monkeypatch, None)
    resp = TestClient(app).get("/v1/models/gpt-4")
    assert resp.status_code == 200
    assert resp.json() == {
        "id": "gpt-4",
        "object": "model",
        "created": 0,
        "owned_by": "openai",
    }


def test_retrieve_unknown_or_disallowed_model_is_a_shaped_404(monkeypatch):
    _patch_auth(monkeypatch, {"allowed_models": ["gpt-4"]})
    resp = TestClient(app).get("/v1/models/gpt-4o")
    assert resp.status_code == 404
    error = resp.json()["error"]
    assert error["code"] == "not_found"
    assert "gpt-4o" in error["message"]


def test_models_endpoints_require_authentication(monkeypatch):
    async def reject(request):
        raise HTTPException(status_code=401, detail="Invalid API key")

    monkeypatch.setattr(main, "authenticate_request", reject)
    client = TestClient(app)
    for path in ("/v1/models", "/v1/models/gpt-4"):
        resp = client.get(path)
        assert resp.status_code == 401, path
        assert resp.json()["error"]["code"] == "invalid_api_key", path
