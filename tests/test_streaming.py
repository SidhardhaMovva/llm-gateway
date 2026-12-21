"""Tests for streaming chat completions (SSE).

No network, no API keys, no Redis, no Postgres: providers are fakes that
yield async streams shaped like the real SDK objects, and DB/cache/audit
are monkeypatched like in test_proxy.py.
"""
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app import db, proxy
from app import main as main_module
from app.cache import semantic_cache
from app.providers import anthropic_provider, openai_provider


class FakeRequest:
    def __init__(self, tenant_id="tenant-1"):
        self.headers = {"X-Tenant-ID": tenant_id} if tenant_id else {}


def _openai_chunk(content="", usage=None, finish_reason=None):
    payload = {
        "id": "chatcmpl-stream",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "gpt-4",
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": usage,
    }
    return SimpleNamespace(model_dump=lambda: payload)


async def _openai_stream():
    yield _openai_chunk("Hello ")
    yield _openai_chunk("from OpenAI", finish_reason="stop")
    yield _openai_chunk(
        "", usage={"prompt_tokens": 10, "completion_tokens": 5}
    )


def _anthropic_event(event_type, **fields):
    return SimpleNamespace(type=event_type, **fields)


async def _anthropic_stream():
    yield _anthropic_event(
        "message_start",
        message=SimpleNamespace(
            usage=SimpleNamespace(input_tokens=12, output_tokens=0)
        ),
    )
    yield _anthropic_event(
        "content_block_delta",
        delta=SimpleNamespace(type="text_delta", text="Hello "),
    )
    yield _anthropic_event(
        "content_block_delta",
        delta=SimpleNamespace(type="text_delta", text="Claude"),
    )
    yield _anthropic_event(
        "message_delta",
        delta=SimpleNamespace(stop_reason="end_turn"),
        usage=SimpleNamespace(output_tokens=6),
    )
    yield _anthropic_event("message_stop")


@pytest.fixture
def harness(monkeypatch):
    """Patch every external dependency of the streaming path."""
    calls = {"openai": [], "anthropic": [], "audit": [], "cache_get": [], "cache_set": []}

    async def fake_tenant_config(tenant_id):
        return None

    async def fake_rate_limit(tenant_id, limit_rpm):
        return True, 1

    async def fake_cache_get(prompt_text, **kwargs):
        calls["cache_get"].append(prompt_text)
        return None

    async def fake_cache_set(prompt_text, response, **kwargs):
        calls["cache_set"].append((prompt_text, response))

    async def fake_log_request(**kwargs):
        calls["audit"].append(kwargs)

    async def fake_openai_chat(**kwargs):
        calls["openai"].append(kwargs)
        return _openai_stream()

    async def fake_anthropic_chat(**kwargs):
        calls["anthropic"].append(kwargs)
        return _anthropic_stream()

    monkeypatch.setattr(db, "get_tenant_config", fake_tenant_config)
    monkeypatch.setattr(proxy, "check_rate_limit", fake_rate_limit)
    monkeypatch.setattr(semantic_cache, "get_cached_response", fake_cache_get)
    monkeypatch.setattr(semantic_cache, "set_cached_response", fake_cache_set)
    monkeypatch.setattr(proxy, "log_request", fake_log_request)
    monkeypatch.setattr(openai_provider, "chat_completion", fake_openai_chat)
    monkeypatch.setattr(anthropic_provider, "chat_completion", fake_anthropic_chat)
    return calls


def _body(model="gpt-4", content="Say hello"):
    return {"model": model, "messages": [{"role": "user", "content": content}], "stream": True}


async def _open_and_collect(request, body):
    # Open and consume in one event loop: the stream iterator is created
    # inside open_chat_stream, and async generators cannot be resumed from
    # a different loop than the one that created them. Production runs both
    # steps in the same loop (see main.chat_completions).
    session = await proxy.open_chat_stream(request, body)
    return [line async for line in proxy.stream_chat_response(session)]


def _text_from_sse(lines):
    import json

    text = ""
    for line in lines:
        if line.startswith("data: ") and line.strip() != "data: [DONE]":
            payload = json.loads(line[len("data: "):])
            for choice in payload.get("choices", []):
                text += choice.get("delta", {}).get("content", "")
    return text


def test_openai_stream_yields_sse_chunks_and_done(harness, run):
    lines = run(_open_and_collect(FakeRequest(), _body("gpt-4")))
    assert _text_from_sse(lines) == "Hello from OpenAI"
    assert lines[-1] == "data: [DONE]\n\n"
    assert all(line.startswith("data: ") for line in lines)
    # Usage came from the final chunk; the request was audited once.
    assert len(harness["audit"]) == 1
    assert harness["audit"][0]["provider"] == "openai"
    assert harness["audit"][0]["total_tokens"] == 15
    assert harness["audit"][0]["error_message"] is None
    # Streams never touch the semantic cache.
    assert harness["cache_get"] == [] and harness["cache_set"] == []


def test_anthropic_stream_is_converted_to_openai_chunks(harness, run):
    lines = run(_open_and_collect(FakeRequest(), _body("claude-3-opus-20240229")))
    assert _text_from_sse(lines) == "Hello Claude"
    assert lines[-1] == "data: [DONE]\n\n"
    assert harness["anthropic"][0]["stream"] is True
    # Usage: input tokens from message_start, output from message_delta.
    assert harness["audit"][0]["provider"] == "anthropic"
    assert harness["audit"][0]["prompt_tokens"] == 12
    assert harness["audit"][0]["completion_tokens"] == 6


def test_stream_falls_back_before_first_chunk(harness, run, monkeypatch):
    async def flaky_openai(**kwargs):
        harness["openai"].append(kwargs)
        if kwargs["model"] == "gpt-4":
            raise RuntimeError("primary down")
        return _openai_stream()

    monkeypatch.setattr(openai_provider, "chat_completion", flaky_openai)
    lines = run(_open_and_collect(FakeRequest(), _body("gpt-4")))
    assert _text_from_sse(lines) == "Hello from OpenAI"
    assert [c["model"] for c in harness["openai"]] == ["gpt-4", "gpt-3.5-turbo"]
    assert harness["audit"][0]["model"] == "gpt-3.5-turbo"


def test_stream_both_providers_down_returns_502(harness, run, monkeypatch):
    async def always_down(**kwargs):
        harness["openai"].append(kwargs)
        raise RuntimeError("provider down")

    monkeypatch.setattr(openai_provider, "chat_completion", always_down)
    with pytest.raises(HTTPException) as exc:
        run(proxy.open_chat_stream(FakeRequest(), _body("gpt-4")))
    assert exc.value.status_code == 502
    # A stream that never opened is audit-logged like any other provider
    # failure, naming the fallback model attempted last.
    assert len(harness["audit"]) == 1
    assert harness["audit"][0]["provider"] == "openai"
    assert harness["audit"][0]["model"] == "gpt-3.5-turbo"
    assert harness["audit"][0]["error_message"] == "provider down"


def test_stream_provider_down_without_fallback_is_audit_logged(
    harness, run, monkeypatch
):
    async def always_down(**kwargs):
        harness["openai"].append(kwargs)
        raise RuntimeError("provider down")

    monkeypatch.setattr(openai_provider, "chat_completion", always_down)
    with pytest.raises(HTTPException) as exc:
        # gpt-3.5-turbo has no fallback model configured.
        run(proxy.open_chat_stream(FakeRequest(), _body("gpt-3.5-turbo")))
    assert exc.value.status_code == 502
    assert len(harness["audit"]) == 1
    assert harness["audit"][0]["model"] == "gpt-3.5-turbo"
    assert harness["audit"][0]["error_message"] == "provider down"
    assert harness["audit"][0]["total_tokens"] == 0


def test_stream_failure_mid_stream_ends_with_error_event(harness, run, monkeypatch):
    async def failing_stream():
        yield _openai_chunk("Hello ")
        raise RuntimeError("connection dropped")

    async def fake_openai_chat(**kwargs):
        harness["openai"].append(kwargs)
        return failing_stream()

    monkeypatch.setattr(openai_provider, "chat_completion", fake_openai_chat)
    lines = run(_open_and_collect(FakeRequest(), _body("gpt-4")))
    assert _text_from_sse(lines) == "Hello "
    assert "provider_error" in lines[-2]
    assert lines[-1] == "data: [DONE]\n\n"
    assert harness["audit"][0]["error_message"] == "connection dropped"


def test_audit_failure_does_not_break_a_finished_stream(harness, run, monkeypatch):
    """The chunks are already with the client; an audit failure in the
    finally block must not replace the closing [DONE] with an error."""

    async def broken_log(**kwargs):
        raise RuntimeError("audit database unavailable")

    monkeypatch.setattr(proxy, "log_request", broken_log)
    lines = run(_open_and_collect(FakeRequest(), _body("gpt-4")))
    assert _text_from_sse(lines) == "Hello from OpenAI"
    assert lines[-1] == "data: [DONE]\n\n"


def test_streaming_endpoint_returns_event_stream(harness, monkeypatch):
    async def noop():
        return None

    monkeypatch.setattr(main_module, "init_db", noop)
    monkeypatch.setattr(main_module, "close_db", noop)
    monkeypatch.setattr(main_module, "close_redis", noop)
    with TestClient(main_module.app) as client:
        response = client.post(
            "/v1/chat/completions",
            json=_body("gpt-4"),
            headers={"X-Tenant-ID": "tenant-1"},
        )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "Hello " in response.text and "from OpenAI" in response.text
    assert "data: [DONE]" in response.text
