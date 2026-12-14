"""Tests for the per-tenant model allowlist.

tenant_config has carried an allowed_models column since the first
schema, but nothing enforced it: any tenant could call any model,
including expensive ones the operator never approved. The pre-flight
now rejects those requests with 403, and a provider failure never
falls back onto a model outside the tenant's allowlist.

No network, no API keys, no Redis, no Postgres: the proxy-level tests
reuse the same monkeypatched-harness pattern as test_proxy.py.
"""
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app import db, proxy
from app.cache import semantic_cache
from app.providers import openai_provider
from app.security.permissions import is_model_allowed

ALLOWED = ["gpt-4", "gpt-3.5-turbo", "claude-3-opus", "claude-3-sonnet"]


class FakeRequest:
    def __init__(self, tenant_id="tenant-1"):
        self.headers = {"X-Tenant-ID": tenant_id} if tenant_id else {}


def _body(model="gpt-4", content="Say hello"):
    return {"model": model, "messages": [{"role": "user", "content": content}]}


# ---------------------------------------------------------------------------
# is_model_allowed unit tests
# ---------------------------------------------------------------------------


def test_no_tenant_config_allows_any_model():
    assert is_model_allowed(None, "gpt-4o") is True


def test_config_without_a_list_allows_any_model():
    assert is_model_allowed({"tenant_id": "t1"}, "gpt-4o") is True
    assert is_model_allowed({"tenant_id": "t1", "allowed_models": None}, "gpt-4o") is True


def test_exact_match_is_allowed():
    assert is_model_allowed({"allowed_models": ALLOWED}, "gpt-4") is True


def test_dated_variant_of_an_allowed_model_is_allowed():
    assert is_model_allowed({"allowed_models": ALLOWED}, "claude-3-opus-20240229") is True
    assert is_model_allowed({"allowed_models": ALLOWED}, "gpt-3.5-turbo-0125") is True


def test_new_model_family_is_not_allowed_by_a_shorter_prefix():
    # gpt-4o is a different model from gpt-4, not a dated variant of it.
    assert is_model_allowed({"allowed_models": ALLOWED}, "gpt-4o") is False


def test_unlisted_model_is_not_allowed():
    assert is_model_allowed({"allowed_models": ALLOWED}, "claude-3-haiku-20240307") is False


def test_empty_allowlist_allows_nothing():
    assert is_model_allowed({"allowed_models": []}, "gpt-4") is False


# ---------------------------------------------------------------------------
# Proxy-level tests: the allowlist is enforced in the pre-flight
# ---------------------------------------------------------------------------


@pytest.fixture
def allowlist_harness(monkeypatch):
    """Patch every external dependency of proxy_chat; record the calls.

    allowed is a dict so a test can change the tenant's allowlist.
    """
    calls = {"openai": [], "audit": [], "cache_set": [], "streams": []}
    allowed = {"models": list(ALLOWED)}

    async def fake_tenant_config(tenant_id):
        config = {"tenant_id": tenant_id, "rate_limit_rpm": 60}
        if allowed["models"] is not None:
            config["allowed_models"] = allowed["models"]
        return config

    async def fake_rate_limit(tenant_id, limit_rpm):
        return True, 1

    async def fake_cache_get(prompt_text, **kwargs):
        return None

    async def fake_cache_set(prompt_text, response, **kwargs):
        calls["cache_set"].append((prompt_text, response))

    async def fake_log_request(**kwargs):
        calls["audit"].append(kwargs)

    def _openai_response():
        payload = {
            "id": "chatcmpl-fake",
            "object": "chat.completion",
            "model": "gpt-4",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            model_dump=lambda: payload,
        )

    async def fake_openai_chat(**kwargs):
        calls["openai"].append(kwargs)
        return _openai_response()

    async def fake_provider_stream(*args, **kwargs):
        calls["streams"].append(args)

        async def gen():
            yield {"choices": [{"delta": {"content": "hi"}}]}

        return gen()

    monkeypatch.setattr(db, "get_tenant_config", fake_tenant_config)
    monkeypatch.setattr(proxy, "check_rate_limit", fake_rate_limit)
    monkeypatch.setattr(semantic_cache, "get_cached_response", fake_cache_get)
    monkeypatch.setattr(semantic_cache, "set_cached_response", fake_cache_set)
    monkeypatch.setattr(proxy, "log_request", fake_log_request)
    monkeypatch.setattr(openai_provider, "chat_completion", fake_openai_chat)
    monkeypatch.setattr(proxy, "_call_provider_stream", fake_provider_stream)
    return calls, allowed


def test_allowed_model_request_proceeds(allowlist_harness, run):
    calls, _ = allowlist_harness
    result = run(proxy.proxy_chat(FakeRequest(), _body("gpt-4")))
    assert result["choices"][0]["message"]["content"] == "Hello"
    assert len(calls["openai"]) == 1


def test_disallowed_model_is_rejected_before_the_provider(allowlist_harness, run):
    calls, _ = allowlist_harness
    with pytest.raises(HTTPException) as exc:
        run(proxy.proxy_chat(FakeRequest(), _body("gpt-4o")))
    assert exc.value.status_code == 403
    assert "gpt-4o" in exc.value.detail
    assert calls["openai"] == []
    assert calls["audit"] == []
    assert calls["cache_set"] == []


def test_no_allowlist_configured_request_proceeds(allowlist_harness, run):
    calls, allowed = allowlist_harness
    allowed["models"] = None
    result = run(proxy.proxy_chat(FakeRequest(), _body("gpt-4o")))
    assert result["choices"][0]["message"]["content"] == "Hello"
    assert len(calls["openai"]) == 1


def test_disallowed_model_stream_is_rejected_before_opening(allowlist_harness, run):
    calls, _ = allowlist_harness
    with pytest.raises(HTTPException) as exc:
        run(proxy.open_chat_stream(FakeRequest(), _body("gpt-4o")))
    assert exc.value.status_code == 403
    assert calls["streams"] == []


def test_dated_variant_of_allowed_model_proceeds(allowlist_harness, run):
    calls, _ = allowlist_harness
    result = run(proxy.proxy_chat(FakeRequest(), _body("gpt-3.5-turbo-0125")))
    # A dated variant of an allowed model passes the allowlist; the
    # Anthropic dated-variant case is covered at the unit level.
    assert result["choices"][0]["message"]["content"] == "Hello"
    assert len(calls["openai"]) == 1


# ---------------------------------------------------------------------------
# Fallback gating: a failure never lands on a disallowed model
# ---------------------------------------------------------------------------


def test_fallback_to_an_allowed_model_still_works(allowlist_harness, run, monkeypatch):
    async def flaky_openai(**kwargs):
        allowlist_harness[0]["openai"].append(kwargs)
        if kwargs["model"] == "gpt-4":
            raise RuntimeError("primary down")
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            model_dump=lambda: {
                "id": "chatcmpl-fake",
                "object": "chat.completion",
                "model": "gpt-3.5-turbo",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello from fallback"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    monkeypatch.setattr(openai_provider, "chat_completion", flaky_openai)
    result = run(proxy.proxy_chat(FakeRequest(), _body("gpt-4")))
    assert result["choices"][0]["message"]["content"] == "Hello from fallback"
    assert [c["model"] for c in allowlist_harness[0]["openai"]] == ["gpt-4", "gpt-3.5-turbo"]


def test_fallback_to_a_disallowed_model_returns_502(allowlist_harness, run, monkeypatch):
    calls, allowed = allowlist_harness
    allowed["models"] = ["gpt-4"]

    async def flaky_openai(**kwargs):
        calls["openai"].append(kwargs)
        if kwargs["model"] == "gpt-4":
            raise RuntimeError("primary down")
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            model_dump=lambda: {"choices": [{"message": {"content": "should not reach here"}}]},
        )

    monkeypatch.setattr(openai_provider, "chat_completion", flaky_openai)
    with pytest.raises(HTTPException) as exc:
        run(proxy.proxy_chat(FakeRequest(), _body("gpt-4")))
    assert exc.value.status_code == 502
    # The fallback model was never attempted.
    assert [c["model"] for c in calls["openai"]] == ["gpt-4"]
    assert calls["cache_set"] == []
