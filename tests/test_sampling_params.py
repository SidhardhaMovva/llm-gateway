"""Tests for top_p / stop forwarding.

These controls used to be dropped at the API boundary, so a caller
asking for nucleus sampling or a stop sequence silently got the
provider defaults. They now validate in the schema, reach both
providers (stop_sequences on Anthropic), and skip the semantic cache,
whose stored answers were produced under the defaults.
"""
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app import db, proxy
from app.cache import semantic_cache
from app.providers import anthropic_provider, openai_provider
from app.schemas import ChatRequest

VALID = {"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]}


# --- schema --------------------------------------------------------------

def test_top_p_and_stop_are_kept_and_normalized():
    request = ChatRequest(**VALID, top_p=0.9, stop="END")
    assert request.top_p == 0.9
    assert request.stop == ["END"]
    assert ChatRequest(**VALID, stop=["a", "b"]).stop == ["a", "b"]


def test_empty_stop_means_no_stop():
    assert ChatRequest(**VALID, stop="").stop is None
    assert ChatRequest(**VALID, stop=[]).stop is None
    assert ChatRequest(**VALID).top_p is None
    assert ChatRequest(**VALID).stop is None


@pytest.mark.parametrize("top_p", [0.0, -0.1, 1.1])
def test_top_p_outside_range_is_rejected(top_p):
    with pytest.raises(ValidationError):
        ChatRequest(**VALID, top_p=top_p)


def test_top_p_upper_edge_is_allowed():
    assert ChatRequest(**VALID, top_p=1.0).top_p == 1.0


@pytest.mark.parametrize("stop", [["a", "b", "c", "d", "e"], ["a", ""]])
def test_invalid_stop_lists_are_rejected(stop):
    with pytest.raises(ValidationError):
        ChatRequest(**VALID, stop=stop)


# --- providers -----------------------------------------------------------

class _FakeCreate:
    def __init__(self):
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(id="resp-1")


def test_openai_provider_forwards_top_p_and_stop(monkeypatch, run):
    create = _FakeCreate()
    client = SimpleNamespace(chat=SimpleNamespace(completions=create))
    monkeypatch.setattr(openai_provider, "get_client", lambda: client)
    run(openai_provider.chat_completion(
        "gpt-4", VALID["messages"], top_p=0.9, stop=["END"]
    ))
    assert create.calls[0]["top_p"] == 0.9
    assert create.calls[0]["stop"] == ["END"]


def test_anthropic_provider_maps_stop_to_stop_sequences(monkeypatch, run):
    create = _FakeCreate()
    client = SimpleNamespace(messages=create)
    monkeypatch.setattr(anthropic_provider, "get_client", lambda: client)
    run(anthropic_provider.chat_completion(
        "claude-3-opus-20240229", VALID["messages"], top_p=0.9, stop=["END"]
    ))
    assert create.calls[0]["top_p"] == 0.9
    assert create.calls[0]["stop_sequences"] == ["END"]
    assert "stop" not in create.calls[0]


def test_providers_omit_unset_sampling_params(monkeypatch, run):
    create = _FakeCreate()
    client = SimpleNamespace(chat=SimpleNamespace(completions=create))
    monkeypatch.setattr(openai_provider, "get_client", lambda: client)
    run(openai_provider.chat_completion("gpt-4", VALID["messages"]))
    assert "top_p" not in create.calls[0]
    assert "stop" not in create.calls[0]


# --- proxy + cache -------------------------------------------------------

class FakeRequest:
    headers = {"X-Tenant-ID": "tenant-1"}


@pytest.fixture
def harness(monkeypatch):
    calls = {"openai": [], "cache_get": 0, "cache_set": 0}

    async def fake_config(tenant_id):
        return None

    async def fake_rate_limit(tenant_id, limit_rpm):
        return True, 1

    async def fake_cache_get(prompt_text, **kwargs):
        calls["cache_get"] += 1
        return {"id": "cached", "choices": []}

    async def fake_cache_set(prompt_text, response, **kwargs):
        calls["cache_set"] += 1

    async def fake_log(**kwargs):
        return None

    async def fake_openai_chat(**kwargs):
        calls["openai"].append(kwargs)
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


@pytest.mark.parametrize(
    "extra", [{"top_p": 0.9}, {"stop": ["END"]}, {"temperature": 0.2}]
)
def test_sampling_params_reach_provider_and_skip_cache(harness, run, extra):
    body = {**VALID, **extra}
    result = run(proxy.proxy_chat(FakeRequest(), body))
    assert result["id"] == "chatcmpl-fake"  # not the cached answer
    assert harness["cache_get"] == 0
    assert harness["cache_set"] == 0
    for key, value in extra.items():
        assert harness["openai"][0][key] == value


def test_default_request_still_uses_cache(harness, run):
    result = run(proxy.proxy_chat(FakeRequest(), dict(VALID)))
    assert result["id"] == "cached"
    assert harness["cache_get"] == 1
    assert harness["openai"] == []
