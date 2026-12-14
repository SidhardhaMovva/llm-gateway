"""Tests for tool calling through the gateway.

Covers the OpenAI <-> Anthropic tool conversion, the proxy forwarding
tools to providers, the semantic cache staying out of tool requests, and
Anthropic tool_use blocks streaming as OpenAI tool_calls chunks.

No network, no API keys, no Redis, no Postgres: providers are mocked
and the Anthropic conversions are tested as pure functions.
"""
import json
from types import SimpleNamespace

import pytest

from app import db, proxy
from app.cache import semantic_cache
from app.providers import anthropic_provider, openai_provider
from app.schemas import ChatRequest


WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


class FakeRequest:
    def __init__(self, tenant_id="tenant-1"):
        self.headers = {"X-Tenant-ID": tenant_id} if tenant_id else {}


def _openai_response(content="Hello", prompt_tokens=10, completion_tokens=5, tool_calls=None):
    message = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    payload = {
        "id": "chatcmpl-fake",
        "object": "chat.completion",
        "model": "gpt-4",
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if tool_calls else "stop"}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
    return SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
        ),
        model_dump=lambda: payload,
    )


def _anthropic_response(text="", in_tokens=12, out_tokens=6, blocks=None, stop_reason="end_turn"):
    content = blocks if blocks is not None else [SimpleNamespace(type="text", text=text)]
    return SimpleNamespace(
        id="msg-fake",
        model="claude-3-opus-20240229",
        content=content,
        usage=SimpleNamespace(input_tokens=in_tokens, output_tokens=out_tokens),
        stop_reason=stop_reason,
    )


@pytest.fixture
def harness(monkeypatch):
    """Patch every external dependency of proxy_chat; record the calls."""
    calls = {"openai": [], "anthropic": [], "audit": [], "cache_set": [], "cache_get": []}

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
        return _openai_response()

    async def fake_anthropic_chat(**kwargs):
        calls["anthropic"].append(kwargs)
        return _anthropic_response()

    monkeypatch.setattr(db, "get_tenant_config", fake_tenant_config)
    monkeypatch.setattr(proxy, "check_rate_limit", fake_rate_limit)
    monkeypatch.setattr(semantic_cache, "get_cached_response", fake_cache_get)
    monkeypatch.setattr(semantic_cache, "set_cached_response", fake_cache_set)
    monkeypatch.setattr(proxy, "log_request", fake_log_request)
    monkeypatch.setattr(openai_provider, "chat_completion", fake_openai_chat)
    monkeypatch.setattr(anthropic_provider, "chat_completion", fake_anthropic_chat)
    return calls


def _body(model="gpt-4", tools=None, tool_choice=None, messages=None):
    body = {
        "model": model,
        "messages": messages or [{"role": "user", "content": "What is the weather?"}],
    }
    if tools is not None:
        body["tools"] = tools
    if tool_choice is not None:
        body["tool_choice"] = tool_choice
    return body


# ---------------------------------------------------------------------------
# Conversion helpers (pure functions)
# ---------------------------------------------------------------------------


def test_openai_tools_convert_to_anthropic_format():
    converted = anthropic_provider.openai_tools_to_anthropic([WEATHER_TOOL])
    assert converted == [
        {
            "name": "get_weather",
            "description": "Current weather for a city",
            "input_schema": WEATHER_TOOL["function"]["parameters"],
        }
    ]


def test_openai_tools_conversion_drops_non_function_tools():
    tools = [WEATHER_TOOL, {"type": "retrieval"}]
    assert len(anthropic_provider.openai_tools_to_anthropic(tools)) == 1


def test_openai_tools_conversion_empty_is_none():
    assert anthropic_provider.openai_tools_to_anthropic(None) is None
    assert anthropic_provider.openai_tools_to_anthropic([]) is None


def test_tool_choice_conversion():
    convert = anthropic_provider.openai_tool_choice_to_anthropic
    assert convert(None) is None
    assert convert("auto") == {"type": "auto"}
    assert convert("none") == {"type": "none"}
    assert convert("required") == {"type": "any"}
    assert convert({"type": "function", "function": {"name": "get_weather"}}) == {
        "type": "tool",
        "name": "get_weather",
    }
    assert convert("something-else") == {"type": "auto"}


def test_assistant_tool_calls_become_tool_use_blocks():
    system, messages = anthropic_provider._messages_to_anthropic(
        [
            {"role": "user", "content": "What is the weather in Paris?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "Paris"}',
                        },
                    }
                ],
            },
        ]
    )
    assert system == ""
    assert messages[1] == {
        "role": "assistant",
        "content": [
            {
                "type": "tool_use",
                "id": "call-1",
                "name": "get_weather",
                "input": {"city": "Paris"},
            }
        ],
    }


def test_tool_results_become_tool_result_blocks_and_merge():
    system, messages = anthropic_provider._messages_to_anthropic(
        [
            {"role": "user", "content": "Weather in Paris and Rome?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call-1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}},
                    {"id": "call-2", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Rome"}'}},
                ],
            },
            {"role": "tool", "content": "sunny, 21C", "tool_call_id": "call-1"},
            {"role": "tool", "content": "cloudy, 18C", "tool_call_id": "call-2"},
        ]
    )
    assert system == ""
    # Both results land in one user message: Anthropic requires
    # alternating turns, so consecutive tool results must merge.
    assert messages[-1]["role"] == "user"
    assert messages[-1]["content"] == [
        {"type": "tool_result", "tool_use_id": "call-1", "content": "sunny, 21C"},
        {"type": "tool_result", "tool_use_id": "call-2", "content": "cloudy, 18C"},
    ]


def test_anthropic_response_with_tool_use_converts_to_openai_tool_calls():
    resp = _anthropic_response(
        blocks=[
            SimpleNamespace(type="text", text="Checking the weather."),
            SimpleNamespace(
                type="tool_use",
                id="toolu-1",
                name="get_weather",
                input={"city": "Paris"},
            ),
        ],
        stop_reason="tool_use",
    )
    converted = anthropic_provider.anthropic_response_to_openai_style(resp)
    message = converted["choices"][0]["message"]
    assert message["content"] == "Checking the weather."
    assert message["tool_calls"] == [
        {
            "id": "toolu-1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
        }
    ]
    assert converted["choices"][0]["finish_reason"] == "tool_calls"


# ---------------------------------------------------------------------------
# Proxy forwarding + cache behaviour
# ---------------------------------------------------------------------------


def test_tools_forwarded_to_openai_provider(harness, run):
    run(proxy.proxy_chat(FakeRequest(), _body(tools=[WEATHER_TOOL], tool_choice="auto")))
    assert len(harness["openai"]) == 1
    assert harness["openai"][0]["tools"] == [WEATHER_TOOL]
    assert harness["openai"][0]["tool_choice"] == "auto"
    assert harness["anthropic"] == []


def test_tools_forwarded_to_anthropic_provider_converted(harness, run):
    run(
        proxy.proxy_chat(
            FakeRequest(),
            _body("claude-3-opus-20240229", tools=[WEATHER_TOOL], tool_choice="auto"),
        )
    )
    assert len(harness["anthropic"]) == 1
    kwargs = harness["anthropic"][0]
    # The proxy passes OpenAI-format tools to the provider module; the
    # OpenAI -> Anthropic conversion lives inside anthropic_provider and
    # is covered by the pure-function tests above.
    assert kwargs["tools"] == [WEATHER_TOOL]
    assert kwargs["tool_choice"] == "auto"


def test_tool_requests_skip_the_cache(harness, run):
    run(proxy.proxy_chat(FakeRequest(), _body(tools=[WEATHER_TOOL])))
    assert harness["cache_get"] == []
    assert harness["cache_set"] == []


def test_tool_call_response_is_not_cached(harness, run, monkeypatch):
    tool_calls = [
        {
            "id": "call-1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
        }
    ]

    async def tool_calling_openai(**kwargs):
        harness["openai"].append(kwargs)
        return _openai_response(tool_calls=tool_calls)

    monkeypatch.setattr(openai_provider, "chat_completion", tool_calling_openai)
    # No tools were offered, but the model still chose to call one: the
    # response must not be cached as a plain answer either.
    result = run(proxy.proxy_chat(FakeRequest(), _body()))
    assert result["choices"][0]["message"]["tool_calls"] == tool_calls
    assert harness["cache_set"] == []


def test_tenant_without_tool_permission_has_tools_stripped(harness, run, monkeypatch):
    async def no_tools_config(tenant_id):
        return {"allow_tool_calls": False}

    monkeypatch.setattr(db, "get_tenant_config", no_tools_config)
    run(proxy.proxy_chat(FakeRequest(), _body(tools=[WEATHER_TOOL], tool_choice="auto")))
    assert harness["openai"][0].get("tools") is None
    assert harness["openai"][0].get("tool_choice") is None


def test_schema_keeps_tool_calls_through_model_dump():
    request = ChatRequest(
        model="gpt-4",
        messages=[
            {"role": "user", "content": "Weather?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "content": "sunny", "tool_call_id": "call-1"},
        ],
        tools=[WEATHER_TOOL],
    )
    dumped = request.model_dump()
    assert dumped["messages"][1]["tool_calls"][0]["id"] == "call-1"
    assert dumped["messages"][2]["tool_call_id"] == "call-1"


# ---------------------------------------------------------------------------
# Streaming tool_use events
# ---------------------------------------------------------------------------


def _anthropic_event(event_type, **fields):
    return SimpleNamespace(type=event_type, **fields)


def test_anthropic_tool_use_streams_as_openai_tool_calls_chunks():
    convert = anthropic_provider.anthropic_stream_event_to_openai_chunk
    state: dict = {}
    chunk, _ = convert(
        _anthropic_event(
            "content_block_start",
            index=1,
            content_block=SimpleNamespace(
                type="tool_use", id="toolu-1", name="get_weather"
            ),
        ),
        "claude-3-opus-20240229",
        state,
    )
    tool_call = chunk["choices"][0]["delta"]["tool_calls"][0]
    assert tool_call["index"] == 0
    assert tool_call["id"] == "toolu-1"
    assert tool_call["function"]["name"] == "get_weather"

    chunk, _ = convert(
        _anthropic_event(
            "content_block_delta",
            index=1,
            delta=SimpleNamespace(type="input_json_delta", partial_json='{"city": "Par'),
        ),
        "claude-3-opus-20240229",
        state,
    )
    tool_call = chunk["choices"][0]["delta"]["tool_calls"][0]
    assert tool_call["index"] == 0
    assert tool_call["function"]["arguments"] == '{"city": "Par'

    chunk, _ = convert(
        _anthropic_event(
            "message_delta",
            delta=SimpleNamespace(stop_reason="tool_use"),
            usage=SimpleNamespace(output_tokens=9),
        ),
        "claude-3-opus-20240229",
        state,
    )
    assert chunk["choices"][0]["finish_reason"] == "tool_calls"


def test_anthropic_streaming_two_tool_calls_get_distinct_indexes():
    convert = anthropic_provider.anthropic_stream_event_to_openai_chunk
    state: dict = {}
    chunk, _ = convert(
        _anthropic_event(
            "content_block_start",
            index=0,
            content_block=SimpleNamespace(type="tool_use", id="toolu-1", name="a"),
        ),
        "claude-3-opus-20240229",
        state,
    )
    assert chunk["choices"][0]["delta"]["tool_calls"][0]["index"] == 0
    chunk, _ = convert(
        _anthropic_event(
            "content_block_start",
            index=1,
            content_block=SimpleNamespace(type="tool_use", id="toolu-2", name="b"),
        ),
        "claude-3-opus-20240229",
        state,
    )
    assert chunk["choices"][0]["delta"]["tool_calls"][0]["index"] == 1


def test_anthropic_tool_stream_end_to_end(harness, run, monkeypatch):
    """Open a stream, read the SSE lines, check the tool_calls chunks."""
    from app.proxy import open_chat_stream, stream_chat_response

    async def fake_anthropic_stream(**kwargs):
        harness["anthropic"].append(kwargs)

        async def gen():
            yield _anthropic_event(
                "message_start",
                message=SimpleNamespace(usage=SimpleNamespace(input_tokens=12, output_tokens=0)),
            )
            yield _anthropic_event(
                "content_block_start",
                index=0,
                content_block=SimpleNamespace(type="tool_use", id="toolu-1", name="get_weather"),
            )
            yield _anthropic_event(
                "content_block_delta",
                index=0,
                delta=SimpleNamespace(type="input_json_delta", partial_json='{"city": "Paris"}'),
            )
            yield _anthropic_event(
                "message_delta",
                delta=SimpleNamespace(stop_reason="tool_use"),
                usage=SimpleNamespace(output_tokens=9),
            )
            yield _anthropic_event("message_stop")

        return gen()

    monkeypatch.setattr(anthropic_provider, "chat_completion", fake_anthropic_stream)

    async def collect():
        session = await open_chat_stream(
            FakeRequest(),
            _body("claude-3-opus-20240229", tools=[WEATHER_TOOL]),
        )
        lines = []
        async for line in stream_chat_response(session):
            lines.append(line)
        return lines

    lines = run(collect())
    chunks = [json.loads(line[6:]) for line in lines if line.startswith("data: {")]
    tool_deltas = [
        c["choices"][0]["delta"].get("tool_calls")
        for c in chunks
        if c["choices"][0]["delta"].get("tool_calls")
    ]
    assert tool_deltas[0][0]["function"]["name"] == "get_weather"
    assert tool_deltas[1][0]["function"]["arguments"] == '{"city": "Paris"}'
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
    assert lines[-1] == "data: [DONE]\n\n"
    # Tools reached the provider module (conversion to Anthropic form
    # happens inside anthropic_provider.chat_completion).
    assert harness["anthropic"][0]["tools"][0]["function"]["name"] == "get_weather"
