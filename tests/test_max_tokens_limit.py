"""Tests for the per-tenant max_tokens cap.

A tenant can ask for an unbounded completion (max_tokens=100000) and
blow through the daily spend cap in a single call, so tenant_config
carries a max_tokens_limit: a per-request ceiling on completion tokens.
A request over the limit is rejected with 403 in the pre-flight, and a
request that omits max_tokens gets the limit applied as its value, so
the cap cannot be bypassed by leaving the field out.

No network, no API keys, no Redis, no Postgres: the proxy-level tests
reuse the same monkeypatched-harness pattern as test_proxy.py.
"""
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app import db, proxy
from app.cache import semantic_cache
from app.providers import openai_provider
from app.security.permissions import resolve_max_tokens


class FakeRequest:
    def __init__(self, tenant_id="tenant-1"):
        self.headers = {"X-Tenant-ID": tenant_id} if tenant_id else {}


def _body(model="gpt-4", content="Say hello", max_tokens=None):
    body = {"model": model, "messages": [{"role": "user", "content": content}]}
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    return body


# ---------------------------------------------------------------------------
# resolve_max_tokens unit tests
# ---------------------------------------------------------------------------


def test_no_tenant_config_passes_request_through():
    assert resolve_max_tokens(None, 500) == 500
    assert resolve_max_tokens(None, None) is None


def test_config_without_a_limit_passes_request_through():
    assert resolve_max_tokens({"tenant_id": "t1"}, 500) == 500
    assert resolve_max_tokens({"tenant_id": "t1", "max_tokens_limit": None}, None) is None


def test_request_at_or_below_the_limit_is_unchanged():
    assert resolve_max_tokens({"max_tokens_limit": 1000}, 1000) == 1000
    assert resolve_max_tokens({"max_tokens_limit": 1000}, 250) == 250


def test_request_over_the_limit_raises():
    with pytest.raises(ValueError) as exc:
        resolve_max_tokens({"max_tokens_limit": 1000}, 1001)
    assert "1001" in str(exc.value)
    assert "1000" in str(exc.value)


def test_request_without_max_tokens_gets_the_limit_applied():
    # Otherwise the cap could be bypassed by omitting the field and
    # letting the provider run to its own default.
    assert resolve_max_tokens({"max_tokens_limit": 1000}, None) == 1000


# ---------------------------------------------------------------------------
# Proxy-level tests: the cap is enforced in the pre-flight
# ---------------------------------------------------------------------------


@pytest.fixture
def cap_harness(monkeypatch):
    """Patch every external dependency of proxy_chat; record the calls.

    limit is a dict so a test can change the tenant's cap.
    """
    calls = {"openai": [], "audit": [], "cache_set": [], "streams": []}
    limit = {"max_tokens_limit": 1000}

    async def fake_tenant_config(tenant_id):
        config = {"tenant_id": tenant_id, "rate_limit_rpm": 60}
        if limit["max_tokens_limit"] is not None:
            config["max_tokens_limit"] = limit["max_tokens_limit"]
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
        calls["streams"].append((args, kwargs))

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
    return calls, limit


def test_request_over_the_limit_is_rejected_before_the_provider(cap_harness, run):
    calls, _ = cap_harness
    with pytest.raises(HTTPException) as exc:
        run(proxy.proxy_chat(FakeRequest(), _body(max_tokens=5000)))
    assert exc.value.status_code == 403
    assert "5000" in exc.value.detail
    assert calls["openai"] == []
    assert calls["audit"] == []
    assert calls["cache_set"] == []


def test_request_within_the_limit_reaches_the_provider_unchanged(cap_harness, run):
    calls, _ = cap_harness
    result = run(proxy.proxy_chat(FakeRequest(), _body(max_tokens=250)))
    assert result["choices"][0]["message"]["content"] == "Hello"
    assert len(calls["openai"]) == 1
    assert calls["openai"][0]["max_tokens"] == 250


def test_request_without_max_tokens_gets_the_limit_sent_to_the_provider(cap_harness, run):
    calls, _ = cap_harness
    result = run(proxy.proxy_chat(FakeRequest(), _body()))
    assert result["choices"][0]["message"]["content"] == "Hello"
    assert len(calls["openai"]) == 1
    assert calls["openai"][0]["max_tokens"] == 1000


def test_no_limit_configured_request_passes_through_unchanged(cap_harness, run):
    calls, limit = cap_harness
    limit["max_tokens_limit"] = None
    result = run(proxy.proxy_chat(FakeRequest(), _body(max_tokens=5000)))
    assert result["choices"][0]["message"]["content"] == "Hello"
    assert calls["openai"][0]["max_tokens"] == 5000


def test_over_limit_stream_is_rejected_before_opening(cap_harness, run):
    calls, _ = cap_harness
    with pytest.raises(HTTPException) as exc:
        run(proxy.open_chat_stream(FakeRequest(), _body(max_tokens=5000)))
    assert exc.value.status_code == 403
    assert calls["streams"] == []


def test_stream_without_max_tokens_gets_the_limit_sent_to_the_provider(cap_harness, run):
    calls, _ = cap_harness
    session = run(proxy.open_chat_stream(FakeRequest(), _body()))
    assert session.used_model == "gpt-4"
    assert len(calls["streams"]) == 1
    # _call_provider_stream is called positionally: provider, model,
    # messages, temperature, max_tokens, tools, tool_choice.
    assert calls["streams"][0][0][4] == 1000
