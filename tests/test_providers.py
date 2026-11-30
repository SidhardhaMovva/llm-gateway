"""Tests for the provider clients: model routing, cost estimates,
Anthropic <-> OpenAI conversion, and client setup."""
from types import SimpleNamespace

import pytest

from app.providers import anthropic_provider, openai_provider


# --- model routing -------------------------------------------------------

@pytest.mark.parametrize(
    "model,expected",
    [
        ("claude-3-opus-20240229", True),
        ("claude-3-haiku-20240307", True),
        ("gpt-4", False),
        ("gpt-3.5-turbo", False),
        ("", False),
    ],
)
def test_is_anthropic_model(model, expected):
    assert anthropic_provider.is_anthropic_model(model) is expected


@pytest.mark.parametrize("model", ["gpt-4", "gpt-4o", "gpt-3.5-turbo", "anything-else"])
def test_openai_model_to_provider(model):
    assert openai_provider.openai_model_to_provider(model) == "openai"


# --- cost estimates ------------------------------------------------------

def test_estimate_cost_openai_known_model():
    # gpt-4: $0.03 / $0.06 per 1K tokens in / out
    assert openai_provider.estimate_cost_openai("gpt-4", 1000, 1000) == pytest.approx(0.09)
    assert openai_provider.estimate_cost_openai("gpt-3.5-turbo", 2000, 0) == pytest.approx(0.001)


def test_estimate_cost_openai_unknown_model_uses_default():
    assert openai_provider.estimate_cost_openai("gpt-99", 2000, 500) == pytest.approx(0.035)


def test_estimate_cost_anthropic_known_model():
    # claude-3-haiku: $0.00025 / $0.00125 per 1K tokens
    assert anthropic_provider.estimate_cost_anthropic("claude-3-haiku-20240307", 4000, 1000) == pytest.approx(0.00225)


def test_estimate_cost_anthropic_unknown_model_uses_default():
    assert anthropic_provider.estimate_cost_anthropic("claude-99", 1000, 1000) == pytest.approx(0.018)


# --- client setup --------------------------------------------------------

def test_openai_get_client_requires_api_key(monkeypatch):
    monkeypatch.setattr(openai_provider, "_client", None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        openai_provider.get_client()


def test_anthropic_get_client_requires_api_key(monkeypatch):
    monkeypatch.setattr(anthropic_provider, "_client", None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        anthropic_provider.get_client()


# --- OpenAI chat completion ----------------------------------------------

class _FakeCompletions:
    def __init__(self, response):
        self.response = response
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


class _FakeOpenAIClient:
    def __init__(self, response):
        self.chat = SimpleNamespace(completions=_FakeCompletions(response))


def test_openai_chat_completion_passes_kwargs_and_records_latency(monkeypatch, run):
    response = SimpleNamespace(id="chatcmpl-1")
    client = _FakeOpenAIClient(response)
    monkeypatch.setattr(openai_provider, "get_client", lambda: client)

    result = run(
        openai_provider.chat_completion(
            "gpt-4",
            [{"role": "user", "content": "hi"}],
            temperature=0.5,
            max_tokens=100,
        )
    )
    assert result is response
    assert isinstance(result._latency_ms, int) and result._latency_ms >= 0
    call = client.chat.completions.calls[0]
    assert call["model"] == "gpt-4"
    assert call["messages"] == [{"role": "user", "content": "hi"}]
    assert call["temperature"] == 0.5
    assert call["max_tokens"] == 100
    assert call["stream"] is False
    assert "stream_options" not in call


def test_openai_streaming_requests_usage_in_final_chunk(monkeypatch, run):
    response = SimpleNamespace(id="chatcmpl-2")
    client = _FakeOpenAIClient(response)
    monkeypatch.setattr(openai_provider, "get_client", lambda: client)

    run(openai_provider.chat_completion("gpt-4o", [{"role": "user", "content": "hi"}], stream=True))
    call = client.chat.completions.calls[0]
    assert call["stream"] is True
    assert call["stream_options"] == {"include_usage": True}


# --- Anthropic message conversion ----------------------------------------

def test_messages_to_anthropic_keeps_all_system_messages_in_order():
    system, messages = anthropic_provider._messages_to_anthropic(
        [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
            {"role": "system", "content": "Be concise."},
            {"role": "assistant", "content": "Hi"},
        ]
    )
    assert system == "You are helpful.\n\nBe concise."
    assert messages == [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi"},
    ]


def test_messages_to_anthropic_without_system_messages():
    system, messages = anthropic_provider._messages_to_anthropic(
        [{"role": "user", "content": "Hello"}]
    )
    assert system == ""
    assert messages == [{"role": "user", "content": "Hello"}]


def test_messages_to_anthropic_empty_content_becomes_empty_string():
    system, messages = anthropic_provider._messages_to_anthropic(
        [{"role": "user", "content": None}, {"role": "system", "content": None}]
    )
    assert system == ""
    assert messages == [{"role": "user", "content": ""}]


# --- Anthropic response conversion ---------------------------------------

def test_anthropic_response_to_openai_style():
    resp = SimpleNamespace(
        id="msg-1",
        model="claude-3-haiku-20240307",
        content=[
            SimpleNamespace(type="text", text="Hello "),
            SimpleNamespace(type="tool_use", text="ignored"),
            SimpleNamespace(type="text", text="there"),
        ],
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )
    out = anthropic_provider.anthropic_response_to_openai_style(resp)
    assert out["id"] == "msg-1"
    assert out["object"] == "chat.completion"
    assert out["model"] == "claude-3-haiku-20240307"
    assert out["choices"][0]["message"] == {"role": "assistant", "content": "Hello there"}
    assert out["choices"][0]["finish_reason"] == "stop"
    assert out["usage"] == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


def test_anthropic_response_without_usage_reports_zero_tokens():
    resp = SimpleNamespace(id="msg-2", model="claude-3-haiku-20240307", content=[], usage=None)
    out = anthropic_provider.anthropic_response_to_openai_style(resp)
    assert out["usage"] == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    assert out["choices"][0]["message"]["content"] == ""


# --- Anthropic stream event conversion -----------------------------------

def test_stream_message_start_reports_prompt_tokens_only():
    chunk, usage = anthropic_provider.anthropic_stream_event_to_openai_chunk(
        {"type": "message_start", "message": {"usage": {"input_tokens": 12}}},
        "claude-3-haiku-20240307",
    )
    assert chunk is None
    assert usage == {"prompt_tokens": 12}


def test_stream_text_delta_becomes_openai_chunk():
    chunk, usage = anthropic_provider.anthropic_stream_event_to_openai_chunk(
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hel"}},
        "claude-3-haiku-20240307",
    )
    assert usage == {}
    assert chunk["object"] == "chat.completion.chunk"
    assert chunk["model"] == "claude-3-haiku-20240307"
    assert chunk["choices"][0]["delta"] == {"role": "assistant", "content": "Hel"}
    assert chunk["choices"][0]["finish_reason"] is None


def test_stream_non_text_delta_is_skipped():
    chunk, usage = anthropic_provider.anthropic_stream_event_to_openai_chunk(
        {"type": "content_block_delta", "delta": {"type": "input_json_delta", "partial_json": "{}"}},
        "claude-3-haiku-20240307",
    )
    assert chunk is None
    assert usage == {}


def test_stream_message_delta_maps_end_turn_to_stop():
    chunk, usage = anthropic_provider.anthropic_stream_event_to_openai_chunk(
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 7},
        },
        "claude-3-haiku-20240307",
    )
    assert usage == {"completion_tokens": 7}
    assert chunk["choices"][0]["finish_reason"] == "stop"
    assert chunk["choices"][0]["delta"] == {}


def test_stream_message_delta_keeps_other_stop_reasons():
    chunk, _ = anthropic_provider.anthropic_stream_event_to_openai_chunk(
        {"type": "message_delta", "delta": {"stop_reason": "max_tokens"}, "usage": {}},
        "claude-3-haiku-20240307",
    )
    assert chunk["choices"][0]["finish_reason"] == "max_tokens"


@pytest.mark.parametrize("event_type", ["content_block_start", "content_block_stop", "message_stop", "ping"])
def test_stream_events_without_text_are_skipped(event_type):
    chunk, usage = anthropic_provider.anthropic_stream_event_to_openai_chunk(
        {"type": event_type}, "claude-3-haiku-20240307"
    )
    assert chunk is None
    assert usage == {}


def test_stream_unknown_event_type_is_skipped():
    chunk, usage = anthropic_provider.anthropic_stream_event_to_openai_chunk(
        {"type": "something_new"}, "claude-3-haiku-20240307"
    )
    assert chunk is None
    assert usage == {}


# --- Anthropic chat completion -------------------------------------------

class _FakeMessages:
    def __init__(self, response):
        self.response = response
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


class _FakeAnthropicClient:
    def __init__(self, response):
        self.messages = _FakeMessages(response)


def test_anthropic_chat_completion_extracts_system_and_defaults_max_tokens(monkeypatch, run):
    response = SimpleNamespace(id="msg-3")
    client = _FakeAnthropicClient(response)
    monkeypatch.setattr(anthropic_provider, "get_client", lambda: client)

    result = run(
        anthropic_provider.chat_completion(
            "claude-3-haiku-20240307",
            [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "hi"},
            ],
        )
    )
    assert result is response
    assert isinstance(result._latency_ms, int) and result._latency_ms >= 0
    call = client.messages.calls[0]
    assert call["model"] == "claude-3-haiku-20240307"
    assert call["system"] == "Be brief."
    assert call["messages"] == [{"role": "user", "content": "hi"}]
    assert call["max_tokens"] == 1024  # default when the caller passes none
    assert call["stream"] is False
