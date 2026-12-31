"""Tests for response_format forwarding.

The field used to be dropped at the API boundary, so a caller asking
for a JSON object or a JSON schema silently got free text back. It now
validates in the schema, reaches OpenAI on the regular, fallback, and
streaming paths, skips the semantic cache, and is rejected for
Anthropic models, which have no equivalent control to honour it with.
"""
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app import db, proxy
from app.cache import semantic_cache
from app.providers import anthropic_provider, openai_provider
from app.schemas import ChatRequest

VALID = {"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]}
JSON_OBJECT = {"type": "json_object"}
JSON_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "answer",
        "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
        "strict": True,
    },
}


# --- schema --------------------------------------------------------------

def test_json_formats_are_kept():
    assert ChatRequest(**VALID, response_format=JSON_OBJECT).response_format == JSON_OBJECT
    assert ChatRequest(**VALID, response_format=JSON_SCHEMA).response_format == JSON_SCHEMA


def test_text_format_means_no_format():
    # "text" is the provider default; normalizing it to None keeps one
    # shape for unset and keeps the request cacheable.
    assert ChatRequest(**VALID, response_format={"type": "text"}).response_format is None
    assert ChatRequest(**VALID).response_format is None


@pytest.mark.parametrize(
    "fmt",
    [
        {"type": "yaml"},
        {},
        {"type": "json_object", "json_schema": {}},
        {"type": "json_schema"},
        {"type": "json_schema", "json_schema": {"schema": {}}},
        {"type": "json_schema", "json_schema": {"name": "x"}},
        {"type": "json_schema", "json_schema": {"name": " ", "schema": {}}},
        {"type": "json_schema", "json_schema": {"name": "x", "schema": "no"}},
        {
            "type": "json_schema",
            "json_schema": {"name": "x", "schema": {}, "strict": "yes"},
        },
    ],
)
def test_malformed_response_format_is_rejected(fmt):
    with pytest.raises(ValidationError):
        ChatRequest(**VALID, response_format=fmt)


@pytest.mark.parametrize("fmt", [JSON_OBJECT, JSON_SCHEMA])
def test_json_format_on_anthropic_model_is_rejected(fmt):
    with pytest.raises(ValidationError):
        ChatRequest(
            model="claude-3-opus-20240229",
            messages=VALID["messages"],
            response_format=fmt,
        )


def test_text_format_on_anthropic_model_is_allowed():
    request = ChatRequest(
        model="claude-3-opus-20240229",
        messages=VALID["messages"],
        response_format={"type": "text"},
    )
    assert request.response_format is None


# --- providers -----------------------------------------------------------

class _FakeCreate:
    def __init__(self):
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(id="resp-1")


def test_openai_provider_forwards_response_format(monkeypatch, run):
    create = _FakeCreate()
    client = SimpleNamespace(chat=SimpleNamespace(completions=create))
    monkeypatch.setattr(openai_provider, "get_client", lambda: client)
    run(openai_provider.chat_completion(
        "gpt-4", VALID["messages"], response_format=JSON_SCHEMA
    ))
    assert create.calls[0]["response_format"] == JSON_SCHEMA


def test_openai_provider_omits_unset_response_format(monkeypatch, run):
    create = _FakeCreate()
    client = SimpleNamespace(chat=SimpleNamespace(completions=create))
    monkeypatch.setattr(openai_provider, "get_client", lambda: client)
    run(openai_provider.chat_completion("gpt-4", VALID["messages"]))
    assert "response_format" not in create.calls[0]


def test_anthropic_provider_refuses_json_format(run):
    with pytest.raises(ValueError):
        run(anthropic_provider.chat_completion(
            "claude-3-opus-20240229",
            VALID["messages"],
            response_format=JSON_OBJECT,
        ))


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
            "choices": [{"message": {"role": "assistant", "content": "{}"}}],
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


@pytest.mark.parametrize("fmt", [JSON_OBJECT, JSON_SCHEMA])
def test_json_format_reaches_provider_and_skips_cache(harness, run, fmt):
    body = {**VALID, "response_format": fmt}
    result = run(proxy.proxy_chat(FakeRequest(), body))
    assert result["id"] == "chatcmpl-fake"  # not the cached answer
    assert harness["cache_get"] == 0
    assert harness["cache_set"] == 0
    assert harness["openai"][0]["response_format"] == fmt


def test_streaming_json_format_reaches_provider(harness, run, monkeypatch):
    async def fake_stream(**kwargs):
        harness["openai"].append(kwargs)

        async def events():
            yield {"choices": [{"delta": {"content": "{}"}}]}

        return events()

    monkeypatch.setattr(openai_provider, "chat_completion", fake_stream)
    body = {**VALID, "stream": True, "response_format": JSON_OBJECT}
    session = run(proxy.open_chat_stream(FakeRequest(), body))
    assert session.used_model == "gpt-4"
    assert harness["openai"][0]["response_format"] == JSON_OBJECT
    assert harness["openai"][0]["stream"] is True
