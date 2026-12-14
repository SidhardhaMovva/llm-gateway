"""Tests for per-tenant API-key authentication.

Keys are stored as SHA-256 hashes and checked in app.security.api_keys;
the proxy runs authentication as step 0 of its pre-flight, before the
rate limit, so an unauthenticated caller never reaches a provider.
No network, no API keys, no Redis, no Postgres: db calls are monkeypatched.
"""
import hashlib
import subprocess
import sys
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app import db, proxy
from app.cache import semantic_cache
from app.providers import openai_provider
from app.security import api_keys


class FakeRequest:
    def __init__(self, headers=None):
        self.headers = dict(headers or {})


# --- hashing and header parsing -------------------------------------------


def test_hash_is_a_stable_sha256_hex_digest():
    assert api_keys.hash_api_key("secret-key") == hashlib.sha256(
        b"secret-key"
    ).hexdigest()
    assert len(api_keys.hash_api_key("secret-key")) == 64
    assert api_keys.hash_api_key("secret-key") != api_keys.hash_api_key("other-key")


def test_extract_bearer_token():
    assert (
        api_keys.extract_bearer_token(FakeRequest({"Authorization": "Bearer abc123"}))
        == "abc123"
    )
    # Scheme is case-insensitive; surrounding whitespace is trimmed.
    assert (
        api_keys.extract_bearer_token(FakeRequest({"Authorization": "bearer  abc123 "}))
        == "abc123"
    )
    assert api_keys.extract_bearer_token(FakeRequest({})) is None
    assert api_keys.extract_bearer_token(FakeRequest({"Authorization": "Basic abc"})) is None
    assert api_keys.extract_bearer_token(FakeRequest({"Authorization": "Bearer "})) is None


def test_cli_prints_the_hash():
    result = subprocess.run(
        [sys.executable, "-m", "app.security.api_keys", "my-key"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == hashlib.sha256(b"my-key").hexdigest()


# --- authenticate_request ---------------------------------------------------


def _patch_auth(monkeypatch, tenants_by_key=None, configs=None):
    """tenants_by_key: {key_hash: tenant_id}; configs: {tenant_id: config}."""

    async def fake_by_hash(key_hash):
        return (tenants_by_key or {}).get(key_hash)

    async def fake_config(tenant_id):
        return (configs or {}).get(tenant_id)

    monkeypatch.setattr(db, "get_tenant_id_by_api_key_hash", fake_by_hash)
    monkeypatch.setattr(db, "get_tenant_config", fake_config)


def test_header_only_tenant_without_a_key_still_works(monkeypatch, run):
    _patch_auth(monkeypatch, configs={"tenant-1": {"rate_limit_rpm": 60}})
    result = run(api_keys.authenticate_request(FakeRequest({"X-Tenant-ID": "tenant-1"})))
    assert result.tenant_id == "tenant-1"
    assert result.config == {"rate_limit_rpm": 60}


def test_missing_header_defaults_to_the_default_tenant(monkeypatch, run):
    _patch_auth(monkeypatch, configs={"default": None})
    result = run(api_keys.authenticate_request(FakeRequest({})))
    assert result.tenant_id == "default"


def test_keyed_tenant_rejects_a_request_without_a_key(monkeypatch, run):
    key_hash = api_keys.hash_api_key("tenant-key")
    _patch_auth(
        monkeypatch,
        configs={"tenant-1": {"rate_limit_rpm": 60, "api_key_hash": key_hash}},
    )
    with pytest.raises(HTTPException) as exc:
        run(api_keys.authenticate_request(FakeRequest({"X-Tenant-ID": "tenant-1"})))
    assert exc.value.status_code == 401


def test_valid_key_identifies_the_tenant_without_a_header(monkeypatch, run):
    _patch_auth(
        monkeypatch,
        tenants_by_key={api_keys.hash_api_key("tenant-key"): "tenant-1"},
        configs={"tenant-1": {"rate_limit_rpm": 60}},
    )
    result = run(
        api_keys.authenticate_request(FakeRequest({"Authorization": "Bearer tenant-key"}))
    )
    assert result.tenant_id == "tenant-1"


def test_valid_key_with_matching_header_is_accepted(monkeypatch, run):
    _patch_auth(
        monkeypatch,
        tenants_by_key={api_keys.hash_api_key("tenant-key"): "tenant-1"},
        configs={"tenant-1": {"rate_limit_rpm": 60}},
    )
    result = run(
        api_keys.authenticate_request(
            FakeRequest(
                {"Authorization": "Bearer tenant-key", "X-Tenant-ID": "tenant-1"}
            )
        )
    )
    assert result.tenant_id == "tenant-1"


def test_unknown_key_is_rejected(monkeypatch, run):
    _patch_auth(monkeypatch)
    with pytest.raises(HTTPException) as exc:
        run(
            api_keys.authenticate_request(
                FakeRequest({"Authorization": "Bearer nope"})
            )
        )
    assert exc.value.status_code == 401


def test_key_with_a_different_tenant_header_is_rejected(monkeypatch, run):
    _patch_auth(
        monkeypatch,
        tenants_by_key={api_keys.hash_api_key("tenant-key"): "tenant-1"},
        configs={"tenant-1": {"rate_limit_rpm": 60}},
    )
    with pytest.raises(HTTPException) as exc:
        run(
            api_keys.authenticate_request(
                FakeRequest(
                    {"Authorization": "Bearer tenant-key", "X-Tenant-ID": "tenant-2"}
                )
            )
        )
    assert exc.value.status_code == 401


# --- proxy level: auth runs before the provider call -----------------------


@pytest.fixture
def harness(monkeypatch):
    calls = {"openai": [], "audit": []}

    async def fake_rate_limit(tenant_id, limit_rpm):
        return True, 1

    async def fake_cache_get(prompt_text, **kwargs):
        return None

    async def fake_cache_set(prompt_text, response, **kwargs):
        pass

    async def fake_log_request(**kwargs):
        calls["audit"].append(kwargs)

    async def fake_openai_chat(**kwargs):
        calls["openai"].append(kwargs)
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            model_dump=lambda: {
                "id": "chatcmpl-fake",
                "object": "chat.completion",
                "choices": [{"message": {"content": "Hello"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    monkeypatch.setattr(proxy, "check_rate_limit", fake_rate_limit)
    monkeypatch.setattr(semantic_cache, "get_cached_response", fake_cache_get)
    monkeypatch.setattr(semantic_cache, "set_cached_response", fake_cache_set)
    monkeypatch.setattr(proxy, "log_request", fake_log_request)
    monkeypatch.setattr(openai_provider, "chat_completion", fake_openai_chat)
    return calls


def _body():
    return {"model": "gpt-4", "messages": [{"role": "user", "content": "Say hello"}]}


def test_proxy_rejects_keyed_tenant_without_a_key(harness, monkeypatch, run):
    key_hash = api_keys.hash_api_key("tenant-key")
    _patch_auth(
        monkeypatch,
        configs={"tenant-1": {"rate_limit_rpm": 60, "api_key_hash": key_hash}},
    )
    with pytest.raises(HTTPException) as exc:
        run(proxy.proxy_chat(FakeRequest({"X-Tenant-ID": "tenant-1"}), _body()))
    assert exc.value.status_code == 401
    assert harness["openai"] == []


def test_proxy_accepts_keyed_tenant_with_its_key(harness, monkeypatch, run):
    _patch_auth(
        monkeypatch,
        tenants_by_key={api_keys.hash_api_key("tenant-key"): "tenant-1"},
        configs={"tenant-1": {"rate_limit_rpm": 60}},
    )
    result = run(
        proxy.proxy_chat(
            FakeRequest({"Authorization": "Bearer tenant-key"}), _body()
        )
    )
    assert result["choices"][0]["message"]["content"] == "Hello"
    assert len(harness["openai"]) == 1
    assert harness["audit"][0]["tenant_id"] == "tenant-1"


def test_proxy_rejects_an_unknown_key_before_the_provider(harness, monkeypatch, run):
    _patch_auth(monkeypatch)
    with pytest.raises(HTTPException) as exc:
        run(
            proxy.proxy_chat(
                FakeRequest({"Authorization": "Bearer nope"}), _body()
            )
        )
    assert exc.value.status_code == 401
    assert harness["openai"] == []
