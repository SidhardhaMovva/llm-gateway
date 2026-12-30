"""Tests for the end-user identifier (`user` in the request body).

The audit log has carried a user_id column since the first schema, but
nothing ever filled it: the OpenAI `user` field was dropped at the API
boundary and every audit row wrote NULL, so a tenant could not tell
which of its own users drove usage. The identifier now validates in
the schema, reaches both providers (metadata.user_id on Anthropic),
and is recorded on every audit row: provider success, cache hit,
provider failure, and finished stream. It scopes nothing: tenant
isolation and the cache stay keyed by tenant.
"""
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from app import db, proxy
from app.cache import semantic_cache
from app.providers import anthropic_provider, openai_provider
from app.schemas import ChatRequest

VALID = {"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]}


# --- schema --------------------------------------------------------------

def test_user_is_kept_and_trimmed():
    assert ChatRequest(**VALID, user="  user-42 ").user == "user-42"


def test_blank_user_means_no_user():
    assert ChatRequest(**VALID, user="").user is None
    assert ChatRequest(**VALID, user="   ").user is None
    assert ChatRequest(**VALID).user is None


def test_user_longer_than_the_audit_column_is_rejected():
    with pytest.raises(ValidationError):
        ChatRequest(**VALID, user="x" * 256)
    assert ChatRequest(**VALID, user="x" * 255).user == "x" * 255


# --- providers -----------------------------------------------------------

class _FakeCreate:
    def __init__(self):
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(id="resp-1")


def test_openai_provider_forwards_user(monkeypatch, run):
    create = _FakeCreate()
    client = SimpleNamespace(chat=SimpleNamespace(completions=create))
    monkeypatch.setattr(openai_provider, "get_client", lambda: client)
    run(openai_provider.chat_completion("gpt-4", VALID["messages"], user="user-42"))
    assert create.calls[0]["user"] == "user-42"


def test_anthropic_provider_maps_user_to_metadata(monkeypatch, run):
    create = _FakeCreate()
    client = SimpleNamespace(messages=create)
    monkeypatch.setattr(anthropic_provider, "get_client", lambda: client)
    run(anthropic_provider.chat_completion(
        "claude-3-opus-20240229", VALID["messages"], user="user-42"
    ))
    assert create.calls[0]["metadata"] == {"user_id": "user-42"}
    assert "user" not in create.calls[0]


def test_providers_omit_unset_user(monkeypatch, run):
    create = _FakeCreate()
    client = SimpleNamespace(chat=SimpleNamespace(completions=create))
    monkeypatch.setattr(openai_provider, "get_client", lambda: client)
    run(openai_provider.chat_completion("gpt-4", VALID["messages"]))
    assert "user" not in create.calls[0]

    create = _FakeCreate()
    client = SimpleNamespace(messages=create)
    monkeypatch.setattr(anthropic_provider, "get_client", lambda: client)
    run(anthropic_provider.chat_completion(
        "claude-3-opus-20240229", VALID["messages"]
    ))
    assert "metadata" not in create.calls[0]


# --- proxy + audit -------------------------------------------------------

class FakeRequest:
    headers = {"X-Tenant-ID": "tenant-1"}


@pytest.fixture
def harness(monkeypatch):
    calls = {"openai": [], "audit": [], "cached": None, "fail": False}

    async def fake_config(tenant_id):
        return None

    async def fake_rate_limit(tenant_id, limit_rpm):
        return True, 1

    async def fake_cache_get(prompt_text, **kwargs):
        return calls["cached"]

    async def fake_cache_set(prompt_text, response, **kwargs):
        return None

    async def fake_log(**kwargs):
        calls["audit"].append(kwargs)

    async def fake_openai_chat(**kwargs):
        calls["openai"].append(kwargs)
        if calls["fail"]:
            raise RuntimeError("provider down")
        payload = {
            "id": "chatcmpl-fake",
            "choices": [{"message": {"role": "assistant", "content": "hi"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            model_dump=lambda: payload,
        )

    monkeypatch.setattr(db, "get_tenant_config", fake_config)
    monkeypatch.setattr(proxy, "check_rate_limit", fake_rate_limit)
    monkeypatch.setattr(semantic_cache, "get_cached_response", fake_cache_get)
    monkeypatch.setattr(semantic_cache, "set_cached_response", fake_cache_set)
    monkeypatch.setattr(proxy, "log_request", fake_log)
    monkeypatch.setattr(openai_provider, "chat_completion", fake_openai_chat)
    return calls


def test_user_reaches_provider_and_audit_row(harness, run):
    run(proxy.proxy_chat(FakeRequest(), {**VALID, "user": "user-42"}))
    assert harness["openai"][0]["user"] == "user-42"
    assert harness["audit"][0]["user_id"] == "user-42"


def test_cache_hit_audit_row_records_the_user(harness, run):
    harness["cached"] = {"id": "cached", "choices": []}
    result = run(proxy.proxy_chat(FakeRequest(), {**VALID, "user": "user-42"}))
    assert result["id"] == "cached"
    assert harness["openai"] == []
    assert harness["audit"][0]["cache_hit"] is True
    assert harness["audit"][0]["user_id"] == "user-42"


def test_provider_failure_audit_row_records_the_user(harness, run):
    harness["fail"] = True
    # gpt-3.5-turbo has no fallback model, so the failure is final.
    body = {**VALID, "model": "gpt-3.5-turbo", "user": "user-42"}
    with pytest.raises(HTTPException) as excinfo:
        run(proxy.proxy_chat(FakeRequest(), body))
    assert excinfo.value.status_code == 502
    assert harness["audit"][0]["user_id"] == "user-42"
    assert harness["audit"][0]["error_message"] == "provider down"


def test_request_without_user_audits_none(harness, run):
    run(proxy.proxy_chat(FakeRequest(), dict(VALID)))
    assert harness["openai"][0]["user"] is None
    assert harness["audit"][0]["user_id"] is None


def test_stream_records_the_user(harness, run, monkeypatch):
    async def fake_stream_chat(**kwargs):
        harness["openai"].append(kwargs)

        async def gen():
            yield SimpleNamespace(model_dump=lambda: {
                "id": "chatcmpl-stream",
                "choices": [{"delta": {"content": "hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2},
            })

        return gen()

    monkeypatch.setattr(openai_provider, "chat_completion", fake_stream_chat)

    async def collect():
        session = await proxy.open_chat_stream(
            FakeRequest(), {**VALID, "stream": True, "user": "user-42"}
        )
        return [line async for line in proxy.stream_chat_response(session)]

    lines = run(collect())
    assert lines[-1] == "data: [DONE]\n\n"
    assert harness["openai"][0]["user"] == "user-42"
    assert harness["audit"][0]["user_id"] == "user-42"
