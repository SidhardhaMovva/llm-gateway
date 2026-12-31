"""
Anthropic API client: chat completion and streaming.
Maps to OpenAI-style messages where possible.
"""
import inspect
import json
import os
import time
from typing import Any, AsyncIterator, Optional
from anthropic import AsyncAnthropic

_client: Optional[AsyncAnthropic] = None


def get_client() -> AsyncAnthropic:
    global _client
    if _client is None:
        key = os.getenv("ANTHROPIC_API_KEY")
        if not key:
            raise ValueError("ANTHROPIC_API_KEY not set")
        _client = AsyncAnthropic(api_key=key)
    return _client


def is_anthropic_model(model: str) -> bool:
    return model.startswith("claude-")


# Approximate cost per 1K tokens (USD)
ANTHROPIC_COST = {
    "claude-3-opus-20240229": (0.015, 0.075),
    "claude-3-sonnet-20240229": (0.003, 0.015),
    "claude-3-haiku-20240307": (0.00025, 0.00125),
    "claude-3-5-sonnet-20241022": (0.003, 0.015),
}


def estimate_cost_anthropic(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_cost, out_cost = ANTHROPIC_COST.get(model, (0.003, 0.015))
    return (prompt_tokens / 1000 * in_cost) + (completion_tokens / 1000 * out_cost)


def openai_tools_to_anthropic(
    tools: Optional[list[dict[str, Any]]],
) -> Optional[list[dict[str, Any]]]:
    """Convert OpenAI function tools to Anthropic's tool format.

    OpenAI: {"type": "function", "function": {name, description, parameters}}
    Anthropic: {name, description, input_schema}. Non-function tools are
    dropped; Anthropic only supports function tools.
    """
    if not tools:
        return None
    converted = []
    for tool in tools:
        if tool.get("type") != "function":
            continue
        fn = tool.get("function") or {}
        converted.append(
            {
                "name": fn.get("name", ""),
                "description": fn.get("description", ""),
                "input_schema": fn.get("parameters") or {"type": "object"},
            }
        )
    return converted or None


def openai_tool_choice_to_anthropic(
    tool_choice: Optional[Any],
) -> Optional[dict[str, Any]]:
    """Convert an OpenAI tool_choice to Anthropic's format."""
    if tool_choice is None:
        return None
    if isinstance(tool_choice, str):
        return {
            "auto": {"type": "auto"},
            "none": {"type": "none"},
            "required": {"type": "any"},
        }.get(tool_choice, {"type": "auto"})
    if isinstance(tool_choice, dict):
        if tool_choice.get("type") == "function":
            name = (tool_choice.get("function") or {}).get("name")
            return {"type": "tool", "name": name} if name else {"type": "any"}
        if tool_choice.get("type") in ("auto", "none", "any"):
            return {"type": tool_choice["type"]}
    return {"type": "auto"}


def _append_anthropic_message(
    messages: list[dict[str, Any]], role: str, content: Any
) -> None:
    """Append a message, merging with the previous one when roles match.

    Anthropic requires strictly alternating user/assistant turns, but an
    OpenAI tool conversation can carry several consecutive tool-result
    messages (one per parallel call). Merging keeps those as one user
    message with several tool_result blocks.
    """
    if messages and messages[-1]["role"] == role:
        prev = messages[-1]["content"]
        prev_blocks = prev if isinstance(prev, list) else [{"type": "text", "text": prev}]
        new_blocks = content if isinstance(content, list) else [{"type": "text", "text": content}]
        messages[-1]["content"] = prev_blocks + new_blocks
        return
    messages.append({"role": role, "content": content})


def _messages_to_anthropic(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    system = ""
    anthropic_messages = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content") or ""
        if role == "system":
            # Keep every system message; previously each one overwrote the
            # last, silently dropping earlier system instructions.
            system = f"{system}\n\n{content}" if system else content
        elif role == "tool":
            # A tool result becomes a tool_result block in a user message.
            _append_anthropic_message(
                anthropic_messages,
                "user",
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": m.get("tool_call_id", ""),
                        "content": content,
                    }
                ],
            )
        elif role == "assistant" and m.get("tool_calls"):
            # Assistant tool calls become tool_use content blocks.
            blocks: list[dict[str, Any]] = []
            if content:
                blocks.append({"type": "text", "text": content})
            for call in m["tool_calls"]:
                fn = call.get("function") or {}
                try:
                    arguments = json.loads(fn.get("arguments") or "{}")
                except (ValueError, TypeError):
                    arguments = {}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call.get("id", ""),
                        "name": fn.get("name", ""),
                        "input": arguments,
                    }
                )
            _append_anthropic_message(anthropic_messages, "assistant", blocks)
        else:
            _append_anthropic_message(anthropic_messages, role, content)
    return system, anthropic_messages


async def chat_completion(
    model: str,
    messages: list[dict[str, Any]],
    stream: bool = False,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    timeout: float = 60.0,
    tools: Optional[list[dict[str, Any]]] = None,
    tool_choice: Optional[Any] = None,
    top_p: Optional[float] = None,
    stop: Optional[list[str]] = None,
    user: Optional[str] = None,
    response_format: Optional[dict[str, Any]] = None,
) -> Any:
    if response_format is not None and response_format.get("type") != "text":
        # Anthropic has no equivalent control; refuse rather than
        # silently return free text to a caller parsing JSON. The
        # schema rejects this earlier, so this guards direct callers.
        raise ValueError(
            "response_format is not supported for Anthropic models"
        )
    client = get_client()
    system, anthropic_messages = _messages_to_anthropic(messages)
    kwargs: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens or 1024,
        "system": system or "",
        "messages": anthropic_messages,
        "timeout": timeout,
        "stream": stream,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    if top_p is not None:
        kwargs["top_p"] = top_p
    if stop is not None:
        # Anthropic names the same control stop_sequences.
        kwargs["stop_sequences"] = stop
    if user is not None:
        # Anthropic carries the end-user identifier as metadata.
        kwargs["metadata"] = {"user_id": user}
    anthropic_tools = openai_tools_to_anthropic(tools)
    if anthropic_tools is not None:
        kwargs["tools"] = anthropic_tools
    anthropic_choice = openai_tool_choice_to_anthropic(tool_choice)
    if anthropic_choice is not None:
        kwargs["tool_choice"] = anthropic_choice

    start = time.perf_counter()
    resp = client.messages.create(**kwargs)
    if inspect.isawaitable(resp):
        resp = await resp
    latency_ms = int((time.perf_counter() - start) * 1000)
    setattr(resp, "_latency_ms", latency_ms)
    return resp


def _event_field(event: Any, name: str, default: Any = None) -> Any:
    """Read a field from an SDK event object or a plain dict."""
    if isinstance(event, dict):
        return event.get(name, default)
    return getattr(event, name, default)


def anthropic_stream_event_to_openai_chunk(
    event: Any, model: str, state: Optional[dict[str, Any]] = None
) -> tuple[Optional[dict[str, Any]], dict[str, int]]:
    """Convert one Anthropic stream event to an OpenAI-style chunk.

    Returns (chunk, usage_delta). chunk is None for events that carry no
    text (message_start, message_stop, pings); usage_delta carries whatever
    token counts the event reported, so the caller can accumulate them for
    the audit log.

    Tool calls stream as OpenAI tool_calls deltas: a tool_use
    content_block_start opens one with its id and name, and each
    input_json_delta appends a fragment of the arguments JSON. `state`
    tracks the content-block index to tool-call index mapping across
    events of one stream; callers keep one dict per stream.
    """
    event_type = _event_field(event, "type")
    usage_delta: dict[str, int] = {}
    if state is None:
        state = {}
    tool_indexes = state.setdefault("tool_indexes", {})

    def _chunk(delta: dict[str, Any], finish_reason: Optional[str] = None) -> dict[str, Any]:
        return {
            "id": "",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish_reason,
                }
            ],
        }

    if event_type == "message_start":
        message = _event_field(event, "message") or {}
        usage = _event_field(message, "usage") or {}
        prompt_tokens = _event_field(usage, "input_tokens")
        if prompt_tokens is not None:
            usage_delta["prompt_tokens"] = prompt_tokens
        return None, usage_delta

    if event_type == "content_block_start":
        block = _event_field(event, "content_block") or {}
        if _event_field(block, "type") != "tool_use":
            return None, usage_delta
        block_index = _event_field(event, "index", 0)
        tool_index = len(tool_indexes)
        tool_indexes[block_index] = tool_index
        return _chunk(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "index": tool_index,
                        "id": _event_field(block, "id") or "",
                        "type": "function",
                        "function": {
                            "name": _event_field(block, "name") or "",
                            "arguments": "",
                        },
                    }
                ],
            }
        ), usage_delta

    if event_type == "content_block_delta":
        delta = _event_field(event, "delta") or {}
        delta_type = _event_field(delta, "type")
        if delta_type == "text_delta":
            text = _event_field(delta, "text") or ""
            return _chunk({"role": "assistant", "content": text}), usage_delta
        if delta_type == "input_json_delta":
            block_index = _event_field(event, "index", 0)
            tool_index = tool_indexes.get(block_index)
            if tool_index is None:
                return None, usage_delta
            return _chunk(
                {
                    "tool_calls": [
                        {
                            "index": tool_index,
                            "function": {
                                "arguments": _event_field(delta, "partial_json") or ""
                            },
                        }
                    ]
                }
            ), usage_delta
        return None, usage_delta

    if event_type == "message_delta":
        delta = _event_field(event, "delta") or {}
        usage = _event_field(event, "usage") or {}
        completion_tokens = _event_field(usage, "output_tokens")
        if completion_tokens is not None:
            usage_delta["completion_tokens"] = completion_tokens
        stop_reason = _event_field(delta, "stop_reason")
        finish_reason = {
            "end_turn": "stop",
            "stop_sequence": "stop",
            "tool_use": "tool_calls",
        }.get(stop_reason, stop_reason)
        return _chunk({}, finish_reason), usage_delta

    # content_block_stop, message_stop, ping, and anything unrecognised
    # carry no text for the client.
    return None, usage_delta


def anthropic_response_to_openai_style(resp: Any) -> dict[str, Any]:
    """Convert Anthropic response to OpenAI-style for proxy response."""
    usage = getattr(resp, "usage", None)
    prompt_tokens = getattr(usage, "input_tokens", 0) if usage else 0
    completion_tokens = getattr(usage, "output_tokens", 0) if usage else 0
    content = ""
    tool_calls = []
    for b in getattr(resp, "content", []):
        if getattr(b, "type", None) == "text":
            content += getattr(b, "text", "")
        elif getattr(b, "type", None) == "tool_use":
            # A tool_use block without an id or a name cannot be answered
            # by a tool result, so it carries nothing usable; skip it.
            if not getattr(b, "id", "") and not getattr(b, "name", ""):
                continue
            tool_calls.append(
                {
                    "id": getattr(b, "id", ""),
                    "type": "function",
                    "function": {
                        "name": getattr(b, "name", ""),
                        "arguments": json.dumps(getattr(b, "input", {}) or {}),
                    },
                }
            )
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    stop_reason = getattr(resp, "stop_reason", None)
    finish_reason = "tool_calls" if stop_reason == "tool_use" else "stop"
    return {
        "id": getattr(resp, "id", ""),
        "object": "chat.completion",
        "created": 0,
        "model": getattr(resp, "model", ""),
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "total_tokens": prompt_tokens + completion_tokens},
    }
