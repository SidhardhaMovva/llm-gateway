"""
Anthropic API client: chat completion and streaming.
Maps to OpenAI-style messages where possible.
"""
import inspect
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
        else:
            anthropic_messages.append({"role": role, "content": content})
    return system, anthropic_messages


async def chat_completion(
    model: str,
    messages: list[dict[str, Any]],
    stream: bool = False,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    timeout: float = 60.0,
) -> Any:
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
    event: Any, model: str
) -> tuple[Optional[dict[str, Any]], dict[str, int]]:
    """Convert one Anthropic stream event to an OpenAI-style chunk.

    Returns (chunk, usage_delta). chunk is None for events that carry no
    text (message_start, message_stop, pings); usage_delta carries whatever
    token counts the event reported, so the caller can accumulate them for
    the audit log.
    """
    event_type = _event_field(event, "type")
    usage_delta: dict[str, int] = {}

    if event_type == "message_start":
        message = _event_field(event, "message") or {}
        usage = _event_field(message, "usage") or {}
        prompt_tokens = _event_field(usage, "input_tokens")
        if prompt_tokens is not None:
            usage_delta["prompt_tokens"] = prompt_tokens
        return None, usage_delta

    if event_type == "content_block_delta":
        delta = _event_field(event, "delta") or {}
        if _event_field(delta, "type") != "text_delta":
            return None, usage_delta
        text = _event_field(delta, "text") or ""
        return {
            "id": "",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": text},
                    "finish_reason": None,
                }
            ],
        }, usage_delta

    if event_type == "message_delta":
        delta = _event_field(event, "delta") or {}
        usage = _event_field(event, "usage") or {}
        completion_tokens = _event_field(usage, "output_tokens")
        if completion_tokens is not None:
            usage_delta["completion_tokens"] = completion_tokens
        stop_reason = _event_field(delta, "stop_reason")
        finish_reason = "stop" if stop_reason in ("end_turn", "stop_sequence") else stop_reason
        return {
            "id": "",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": finish_reason,
                }
            ],
        }, usage_delta

    # content_block_start, content_block_stop, message_stop, ping, and
    # anything unrecognised carry no text for the client.
    return None, usage_delta


def anthropic_response_to_openai_style(resp: Any) -> dict[str, Any]:
    """Convert Anthropic response to OpenAI-style for proxy response."""
    usage = getattr(resp, "usage", None)
    prompt_tokens = getattr(usage, "input_tokens", 0) if usage else 0
    completion_tokens = getattr(usage, "output_tokens", 0) if usage else 0
    content = ""
    for b in getattr(resp, "content", []):
        if getattr(b, "type", None) == "text":
            content += getattr(b, "text", "")
    return {
        "id": getattr(resp, "id", ""),
        "object": "chat.completion",
        "created": 0,
        "model": getattr(resp, "model", ""),
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "total_tokens": prompt_tokens + completion_tokens},
    }
