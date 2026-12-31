"""
Core proxy logic: auth, rate limit, cache, route to provider, audit.
"""
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Optional

from fastapi import Request, HTTPException

from app.cache import semantic_cache
from app.rate_limiter import check_rate_limit, retry_after_seconds
from app.fallback import get_fallback_model, get_provider
from app.security.api_keys import authenticate_request
from app.security.injection_scanner import scan_messages
from app.security.permissions import is_model_allowed, resolve_max_tokens, scope_tools_for_tenant
from app.security.prompt_isolation import apply_system_prompt_isolation
from app.observability.audit_logger import log_request
from app.observability.usage_tracker import check_spend_cap
from app.providers import openai_provider, anthropic_provider

logger = logging.getLogger(__name__)


def _prompt_from_messages(messages: list[dict]) -> str:
    parts = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, str):
            parts.append(content)
    return "\n".join(parts)


async def _preflight(request: Request, body: dict[str, Any]) -> dict[str, Any]:
    """Checks shared by the normal and streaming paths.

    Returns the tenant config and the (possibly rewritten) request fields.
    Raises 401 when the caller cannot prove which tenant it is, 429 when
    the tenant is over its rate limit, 403 when the requested model is
    not in the tenant's allowlist or the requested max_tokens is over
    the tenant's limit, 402 when the tenant has spent its daily budget,
    400 when the prompt trips the injection scanner.
    """
    # 0. Authenticate: a bearer API key identifies the tenant; a tenant
    # with a key configured cannot be called on the header alone. This
    # runs first so an unauthenticated caller never consumes rate-limit
    # budget or reaches a provider.
    auth = await authenticate_request(request)
    tenant_id = auth.tenant_id
    tenant_config = auth.config
    messages = body.get("messages", [])
    model = body.get("model", "gpt-4")
    temperature = body.get("temperature")
    top_p = body.get("top_p")
    stop = body.get("stop")
    max_tokens = body.get("max_tokens")
    tools = body.get("tools")
    tool_choice = body.get("tool_choice")
    # The caller's end-user identifier, recorded on the audit row and
    # forwarded to the provider. It scopes nothing: tenant isolation
    # and the cache stay keyed by tenant, since the identifier is
    # caller-supplied and only as trustworthy as the tenant itself.
    user_id = body.get("user") or None
    response_format = body.get("response_format")

    # 1. Rate limit
    limit_rpm = (tenant_config or {}).get("rate_limit_rpm", 60)
    allowed, count = await check_rate_limit(tenant_id, limit_rpm)
    if not allowed:
        # Tell the caller when the window resets; without it a client
        # can only guess, and guessing usually means retrying at once
        # and being rejected again. The TTL read happens only on the
        # rejection path, so allowed requests pay nothing for it.
        retry_after = await retry_after_seconds(tenant_id)
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded",
            headers={"Retry-After": str(retry_after)},
        )

    # 2. Model allowlist. The check is free — the config is already
    # loaded — so a request for a model the tenant may not use is
    # rejected before the gateway spends a database read on the cap.
    if not is_model_allowed(tenant_config, model):
        raise HTTPException(
            status_code=403, detail=f"Model '{model}' is not allowed for this tenant"
        )

    # 3. Per-tenant max_tokens cap. Also free — the config is already
    # loaded — so an over-limit request is rejected before the database
    # read for the spend cap. When the request omits max_tokens, the
    # tenant's limit becomes the effective value, so the cap cannot be
    # bypassed by leaving the field out.
    try:
        max_tokens = resolve_max_tokens(tenant_config, max_tokens)
    except ValueError as e:
        raise HTTPException(status_code=403, detail=str(e))

    # 4. Daily spend cap. Runs after the rate limit, so an over-budget
    # tenant hammering the endpoint is still rate-limited before it can
    # hit the database on every request, and before the injection scan
    # and cache lookup, so no provider spend can follow.
    await check_spend_cap(tenant_config, tenant_id)

    # 5. Prompt injection scan
    safe, match = scan_messages(messages)
    if not safe:
        raise HTTPException(status_code=400, detail=f"Prompt injection pattern detected: {match}")

    # 6. Permission scope + system prompt isolation
    tools, tool_choice = scope_tools_for_tenant(
        tenant_config,
        tools,
        tool_choice,
    )
    system_override = (tenant_config or {}).get("system_prompt_override")
    messages = apply_system_prompt_isolation(messages, system_override)

    return {
        "tenant_id": tenant_id,
        "tenant_config": tenant_config,
        "messages": messages,
        "model": model,
        "temperature": temperature,
        "top_p": top_p,
        "stop": stop,
        "max_tokens": max_tokens,
        "tools": tools,
        "tool_choice": tool_choice,
        "user_id": user_id,
        "response_format": response_format,
        "prompt_text": _prompt_from_messages(messages),
    }


async def _call_chat_provider(
    provider: str,
    model: str,
    messages: list[dict[str, Any]],
    stream: bool,
    temperature: Optional[float],
    max_tokens: Optional[int],
    tools: Optional[list[dict[str, Any]]] = None,
    tool_choice: Optional[Any] = None,
    top_p: Optional[float] = None,
    stop: Optional[list[str]] = None,
    user: Optional[str] = None,
    response_format: Optional[dict[str, Any]] = None,
) -> Any:
    """Call one provider's chat completion (non-streaming or streaming)."""
    if provider == "openai":
        return await openai_provider.chat_completion(
            model=model,
            messages=messages,
            stream=stream,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=60.0,
            tools=tools,
            tool_choice=tool_choice,
            top_p=top_p,
            stop=stop,
            user=user,
            response_format=response_format,
        )
    return await anthropic_provider.chat_completion(
        model=model,
        messages=messages,
        stream=stream,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=60.0,
        tools=tools,
        tool_choice=tool_choice,
        top_p=top_p,
        stop=stop,
        user=user,
        response_format=response_format,
    )


async def _log_request_best_effort(**kwargs: Any) -> None:
    """Write the audit row without letting a failure change the outcome.

    By the time this runs the request's outcome is already decided: the
    provider has answered (and been paid for), the cache has a response,
    the stream has been sent, or the provider has failed. Turning any
    of those into an error because the audit write failed would make
    the caller retry work that already happened, paying for a second
    provider call to replace a response it never received. A failed
    write is logged as a warning instead; the usage aggregates and the
    daily spend figure lag until writes succeed again, which is the
    smaller harm. A database that is down outright never gets this
    far, because authentication reads it in the pre-flight and the
    readiness probe reports not-ready.
    """
    try:
        await log_request(**kwargs)
    except Exception:
        logger.warning("Audit log write failed; request outcome unchanged", exc_info=True)


async def _log_provider_failure(
    tenant_id: str,
    provider: str,
    model: str,
    error_message: str,
    start: float,
    user_id: Optional[str] = None,
) -> None:
    """Audit-log a request that failed at the provider, before any response.

    One row per client request, recording the final outcome: when a
    fallback was attempted, the row names the fallback model, the same
    convention as a fallback success. Without this row the dashboard's
    error counts only ever saw streams that died mid-response, and a
    provider outage that failed every request outright looked like no
    errors at all. A failure to write the row is swallowed: an audit
    outage must not replace the provider's 502 with a different error.
    """
    await _log_request_best_effort(
        tenant_id=tenant_id,
        user_id=user_id,
        provider=provider,
        model=model,
        prompt_tokens=0,
        completion_tokens=0,
        total_tokens=0,
        latency_ms=int((time.perf_counter() - start) * 1000),
        cost_usd=0.0,
        cache_hit=False,
        error_message=error_message,
    )


def _response_has_tool_calls(resp_dict: dict[str, Any]) -> bool:
    choices = resp_dict.get("choices") or []
    message = (choices[0].get("message") or {}) if choices else {}
    return bool(message.get("tool_calls"))


async def proxy_chat(request: Request, body: dict[str, Any]) -> dict[str, Any] | Any:
    stream = body.get("stream", False)
    if stream:
        raise HTTPException(status_code=501, detail="Streaming not yet supported; use stream=false")
    ctx = await _preflight(request, body)
    tenant_id = ctx["tenant_id"]
    messages = ctx["messages"]
    model = ctx["model"]
    temperature = ctx["temperature"]
    top_p = ctx["top_p"]
    stop = ctx["stop"]
    max_tokens = ctx["max_tokens"]
    tools = ctx["tools"]
    tool_choice = ctx["tool_choice"]
    user_id = ctx["user_id"]
    response_format = ctx["response_format"]
    prompt_text = ctx["prompt_text"]

    # 7. Semantic cache lookup (non-stream only), scoped to this tenant
    # and the requested model. Tool requests skip the cache: a stored
    # plain-text answer would be wrong for a request that asked the
    # model to call a tool, and a tool-call response is not a reusable
    # answer for the next caller. Writes below record the model that
    # actually ran, so a fallback response is cached under the fallback
    # model and never served to a request for the primary model.
    # Explicit sampling or stopping controls also skip the cache, both
    # ways: the stored answer was produced under the provider defaults,
    # so serving it would ignore the caller's temperature/top_p and
    # could return text past a stop sequence; storing this answer would
    # hand a stopped or re-sampled response to a default caller.
    # A JSON response format also skips the cache: a stored plain-text
    # answer is not the JSON object (or schema-shaped object) the
    # caller asked for, and storing this answer would hand JSON to a
    # later caller who asked for text.
    cacheable = (
        not tools
        and temperature is None
        and top_p is None
        and not stop
        and response_format is None
    )
    cached = None
    if cacheable:
        cached = await semantic_cache.get_cached_response(
            prompt_text, tenant_id=tenant_id, model=model
        )
    if cached is not None:
        await _log_request_best_effort(
            tenant_id=tenant_id,
            user_id=user_id,
            provider="cache",
            model=model,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            cache_hit=True,
        )
        return cached

    # 8. Route to provider with fallback
    provider = get_provider(model)
    provider_name = provider
    used_model = model
    start = time.perf_counter()
    error_msg = None
    resp = None

    try:
        resp = await _call_chat_provider(
            provider, model, messages, stream, temperature, max_tokens, tools, tool_choice,
            top_p=top_p, stop=stop, user=user_id,
            response_format=response_format,
        )
    except Exception as e:
        error_msg = str(e)
        fallback_model = get_fallback_model(provider, model)
        if fallback_model and not is_model_allowed(ctx["tenant_config"], fallback_model):
            # The fallback model is outside this tenant's allowlist, so
            # the request fails instead of landing on a model the tenant
            # is not allowed to use.
            fallback_model = None
        if fallback_model:
            used_model = fallback_model
            provider = get_provider(fallback_model)
            try:
                resp = await _call_chat_provider(
                    provider,
                    fallback_model,
                    messages,
                    stream,
                    temperature,
                    max_tokens,
                    tools,
                    tool_choice,
                    top_p=top_p,
                    stop=stop,
                    user=user_id,
                    response_format=response_format,
                )
                error_msg = None
                provider_name = provider
            except Exception as e2:
                error_msg = str(e2)
                await _log_provider_failure(
                    tenant_id, provider, used_model, error_msg, start, user_id
                )
                raise HTTPException(status_code=502, detail=f"Provider error: {error_msg}")

    if resp is None:
        # Primary provider failed and no fallback model exists for it.
        # Previously this fell through and returned (and cached) a fabricated
        # empty response as if it were a success.
        await _log_provider_failure(
            tenant_id, provider, used_model, error_msg or "", start, user_id
        )
        raise HTTPException(status_code=502, detail=f"Provider error: {error_msg}")

    latency_ms = int((time.perf_counter() - start) * 1000)

    # 9. Normalize response and extract usage for audit
    if provider == "anthropic" and resp is not None:
        openai_style = anthropic_provider.anthropic_response_to_openai_style(resp)
        usage = openai_style.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        cost = anthropic_provider.estimate_cost_anthropic(used_model, prompt_tokens, completion_tokens)
        if not stream:
            await _log_request_best_effort(
                tenant_id=tenant_id,
                user_id=user_id,
                provider=provider_name,
                model=used_model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                latency_ms=latency_ms,
                cost_usd=cost,
                cache_hit=False,
                error_message=error_msg,
            )
            if prompt_text and cacheable and not _response_has_tool_calls(openai_style):
                await semantic_cache.set_cached_response(
                    prompt_text, openai_style, tenant_id=tenant_id, model=used_model
                )
            return openai_style
    else:
        # OpenAI response
        usage = getattr(resp, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", 0) if usage else 0
        completion_tokens = getattr(usage, "completion_tokens", 0) if usage else 0
        cost = openai_provider.estimate_cost_openai(used_model, prompt_tokens, completion_tokens)
        if not stream:
            await _log_request_best_effort(
                tenant_id=tenant_id,
                user_id=user_id,
                provider=provider_name,
                model=used_model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                latency_ms=latency_ms,
                cost_usd=cost,
                cache_hit=False,
                error_message=error_msg,
            )
            if hasattr(resp, "model_dump"):
                resp_dict = resp.model_dump()
            elif hasattr(resp, "dict"):
                resp_dict = resp.dict()
            else:
                resp_dict = {"id": getattr(resp, "id", ""), "object": "chat.completion", "choices": getattr(resp, "choices", []), "usage": getattr(resp, "usage", None)}
            if isinstance(resp_dict, dict) and prompt_text and cacheable and not _response_has_tool_calls(resp_dict):
                await semantic_cache.set_cached_response(
                    prompt_text, resp_dict, tenant_id=tenant_id, model=used_model
                )
            return resp_dict

    return resp


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------

_EMPTY = object()


@dataclass
class StreamSession:
    """An opened provider stream, ready to be consumed as SSE.

    The first event has already been pulled inside open_chat_stream, so a
    failure to reach the provider (or its fallback) surfaces as a normal
    HTTP error before any bytes are streamed to the client.
    """

    tenant_id: str
    user_id: Optional[str]
    provider: str
    used_model: str
    prompt_text: str
    iterator: AsyncIterator[Any]
    usage: dict[str, int] = field(default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0})
    # Per-stream state for the Anthropic event converter, e.g. the
    # content-block index to tool-call index mapping for tool_use blocks.
    tool_state: dict[str, Any] = field(default_factory=dict)


async def _call_provider_stream(
    provider: str,
    model: str,
    messages: list[dict[str, Any]],
    temperature: Optional[float],
    max_tokens: Optional[int],
    tools: Optional[list[dict[str, Any]]] = None,
    tool_choice: Optional[Any] = None,
    top_p: Optional[float] = None,
    stop: Optional[list[str]] = None,
    user: Optional[str] = None,
    response_format: Optional[dict[str, Any]] = None,
) -> AsyncIterator[Any]:
    if provider == "openai":
        return await openai_provider.chat_completion(
            model=model,
            messages=messages,
            stream=True,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=60.0,
            tools=tools,
            tool_choice=tool_choice,
            top_p=top_p,
            stop=stop,
            user=user,
            response_format=response_format,
        )
    return await anthropic_provider.chat_completion(
        model=model,
        messages=messages,
        stream=True,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=60.0,
        tools=tools,
        tool_choice=tool_choice,
        top_p=top_p,
        stop=stop,
        user=user,
        response_format=response_format,
    )


async def _chain_first(first: Any, iterator: AsyncIterator[Any]) -> AsyncIterator[Any]:
    yield first
    async for item in iterator:
        yield item


async def open_chat_stream(request: Request, body: dict[str, Any]) -> StreamSession:
    """Run the pre-flight checks and open the provider stream.

    Streams are never served from the semantic cache: a cached answer is a
    complete response, and replaying it chunk by chunk would misreport
    latency and cost. Fallback only happens before the first event arrives;
    once bytes are flowing to the client the provider cannot be swapped.
    """
    ctx = await _preflight(request, body)
    model = ctx["model"]
    provider = get_provider(model)
    used_model = model
    error_msg = None
    start = time.perf_counter()

    try:
        iterator = await _call_provider_stream(
            provider,
            model,
            ctx["messages"],
            ctx["temperature"],
            ctx["max_tokens"],
            ctx["tools"],
            ctx["tool_choice"],
            top_p=ctx["top_p"],
            stop=ctx["stop"],
            user=ctx["user_id"],
            response_format=ctx["response_format"],
        )
        first = await iterator.__anext__()
    except StopAsyncIteration:
        # Provider opened a stream but sent nothing; treat as an empty
        # successful stream rather than an error.
        first = _EMPTY
    except Exception as e:
        error_msg = str(e)
        fallback_model = get_fallback_model(provider, model)
        if fallback_model and not is_model_allowed(ctx["tenant_config"], fallback_model):
            # The fallback model is outside this tenant's allowlist, so
            # the request fails instead of landing on a model the tenant
            # is not allowed to use.
            fallback_model = None
        if not fallback_model:
            await _log_provider_failure(
                ctx["tenant_id"], provider, used_model, error_msg, start,
                ctx["user_id"],
            )
            raise HTTPException(status_code=502, detail=f"Provider error: {error_msg}")
        used_model = fallback_model
        provider = get_provider(fallback_model)
        try:
            iterator = await _call_provider_stream(
                provider,
                fallback_model,
                ctx["messages"],
                ctx["temperature"],
                ctx["max_tokens"],
                ctx["tools"],
                ctx["tool_choice"],
                top_p=ctx["top_p"],
                stop=ctx["stop"],
                user=ctx["user_id"],
                response_format=ctx["response_format"],
            )
            first = await iterator.__anext__()
        except StopAsyncIteration:
            first = _EMPTY
        except Exception as e2:
            await _log_provider_failure(
                ctx["tenant_id"], provider, used_model, str(e2), start,
                ctx["user_id"],
            )
            raise HTTPException(status_code=502, detail=f"Provider error: {e2}")

    if first is not _EMPTY:
        iterator = _chain_first(first, iterator)

    return StreamSession(
        tenant_id=ctx["tenant_id"],
        user_id=ctx["user_id"],
        provider=provider,
        used_model=used_model,
        prompt_text=ctx["prompt_text"],
        iterator=iterator,
    )


def _openai_chunk_to_dict(chunk: Any) -> tuple[dict[str, Any], dict[str, int]]:
    """Normalize an OpenAI stream chunk to a plain dict plus usage delta."""
    if hasattr(chunk, "model_dump"):
        data = chunk.model_dump()
    elif isinstance(chunk, dict):
        data = chunk
    else:
        data = {"choices": []}
    usage_delta: dict[str, int] = {}
    usage = data.get("usage") if isinstance(data, dict) else None
    if isinstance(usage, dict):
        if usage.get("prompt_tokens") is not None:
            usage_delta["prompt_tokens"] = usage["prompt_tokens"]
        if usage.get("completion_tokens") is not None:
            usage_delta["completion_tokens"] = usage["completion_tokens"]
    return data, usage_delta


async def stream_chat_response(session: StreamSession) -> AsyncIterator[str]:
    """Yield SSE lines for an opened stream, then audit-log the request.

    Usage comes from the provider when it reports it (OpenAI's final chunk
    with stream_options include_usage, Anthropic's message_start /
    message_delta events); when a provider reports nothing, the audit row
    records zero tokens, the same convention as a cache hit.
    """
    start = time.perf_counter()
    error_msg = None
    try:
        async for raw in session.iterator:
            if session.provider == "anthropic":
                chunk, delta = anthropic_provider.anthropic_stream_event_to_openai_chunk(
                    raw, session.used_model, session.tool_state
                )
            else:
                chunk, delta = _openai_chunk_to_dict(raw)
            session.usage.update(delta)
            if chunk is not None:
                yield f"data: {json.dumps(chunk)}\n\n"
    except Exception as e:
        error_msg = str(e)
        yield (
            "data: "
            + json.dumps(
                {
                    "error": {
                        "message": f"Provider stream ended early: {error_msg}",
                        "type": "provider_error",
                    }
                }
            )
            + "\n\n"
        )
    finally:
        latency_ms = int((time.perf_counter() - start) * 1000)
        prompt_tokens = session.usage.get("prompt_tokens", 0)
        completion_tokens = session.usage.get("completion_tokens", 0)
        if session.provider == "anthropic":
            cost = anthropic_provider.estimate_cost_anthropic(
                session.used_model, prompt_tokens, completion_tokens
            )
        else:
            cost = openai_provider.estimate_cost_openai(
                session.used_model, prompt_tokens, completion_tokens
            )
        await _log_request_best_effort(
            tenant_id=session.tenant_id,
            user_id=session.user_id,
            provider=session.provider,
            model=session.used_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=latency_ms,
            cost_usd=cost,
            cache_hit=False,
            error_message=error_msg,
        )
    yield "data: [DONE]\n\n"
