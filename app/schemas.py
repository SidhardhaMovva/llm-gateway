"""
Pydantic models for proxy requests, responses, and tenant config.
OpenAI-compatible chat completion request/response for proxy passthrough.
"""
from typing import Annotated, Any, Literal, Optional
from pydantic import BaseModel, Field, StringConstraints, model_validator


class ChatMessage(BaseModel):
    # Only the roles the gateway can route to both providers. Anything
    # else used to pass through untouched and fail at the provider,
    # where it was indistinguishable from a provider outage and even
    # triggered a fallback attempt on a request that could never work.
    role: Literal["system", "user", "assistant", "tool"]
    content: Optional[str] = None
    name: Optional[str] = None
    # Present on assistant messages that requested tool calls, and on tool
    # messages carrying a result. Without these fields a multi-turn tool
    # conversation would lose the call/result linkage at the API boundary.
    tool_calls: Optional[list[dict[str, Any]]] = None
    tool_call_id: Optional[str] = None

    @model_validator(mode="after")
    def _content_or_tool_calls(self) -> "ChatMessage":
        # An assistant turn may carry tool calls instead of text; every
        # other role is its content, so a missing content is a malformed
        # request, not an empty message for the provider to reject.
        if self.role == "assistant":
            if self.content is None and not self.tool_calls:
                raise ValueError(
                    "assistant message needs content or tool_calls"
                )
        elif self.content is None:
            raise ValueError(f"{self.role} message needs content")
        return self


class ChatRequest(BaseModel):
    """OpenAI-compatible chat completion request (subset we proxy).

    Validation lives here, at the API boundary, so a malformed request
    is rejected with 422 before authentication, rate limiting, or any
    provider call: it consumes no rate-limit budget, triggers no
    fallback attempt, and writes no audit row. The ranges are the
    intersection the gateway can honour — temperature follows the
    OpenAI 0-2 range, and a provider with a narrower range still
    rejects values outside its own.
    """

    model: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1)
    ] = "gpt-4"
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool = False
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    # Sampling and stopping controls an OpenAI-compatible client sends
    # routinely. They used to be silently dropped at this boundary, so a
    # caller asking for nucleus sampling or a stop sequence got the
    # provider default with no signal anything was ignored.
    top_p: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    stop: Optional[str | list[str]] = None
    max_tokens: Optional[int] = Field(default=None, gt=0)
    tools: Optional[list[dict[str, Any]]] = None
    tool_choice: Optional[str | dict[str, Any]] = None
    # Structured-output control. It used to be dropped at this
    # boundary, so a caller asking for a JSON object or a JSON schema
    # silently got free text back and failed parsing it downstream,
    # with no signal the gateway had ignored the request.
    response_format: Optional[dict[str, Any]] = None
    # OpenAI's end-user identifier. It used to be dropped at this
    # boundary, so the audit log's user_id column was always NULL and
    # a tenant could not tell which of its own users drove usage.
    # Capped at the audit column's width so an over-long identifier
    # is a 422 here, not a failed audit write after a paid call.
    user: Optional[
        Annotated[str, StringConstraints(strip_whitespace=True, max_length=255)]
    ] = None

    @model_validator(mode="after")
    def _blank_user_means_no_user(self) -> "ChatRequest":
        # An empty identifier identifies nobody; normalize it to None
        # so providers and the audit log see one shape for "unset".
        if self.user is not None and not self.user:
            self.user = None
        return self

    @model_validator(mode="after")
    def _normalize_stop(self) -> "ChatRequest":
        # One internal shape: a list of sequences, or None. OpenAI
        # accepts a string or a list of up to four; Anthropic takes a
        # list. Normalizing here means the proxy and both providers
        # never have to guess which form arrived.
        if isinstance(self.stop, str):
            self.stop = [self.stop] if self.stop else None
        elif self.stop is not None:
            if len(self.stop) == 0:
                self.stop = None
            elif len(self.stop) > 4:
                raise ValueError("stop accepts at most 4 sequences")
            elif any(not sequence for sequence in self.stop):
                raise ValueError("stop sequences must not be empty")
        return self

    @model_validator(mode="after")
    def _validate_response_format(self) -> "ChatRequest":
        # Only the shapes the gateway can actually honour. "text" is
        # the provider default, so it normalizes to None: one shape
        # for unset, and such a request stays cacheable. A JSON format
        # on an Anthropic model is rejected here rather than faked
        # with a prompt instruction, which would promise a structure
        # nothing enforces; the fallback map never crosses providers,
        # so a format accepted for the requested model is still valid
        # for its fallback.
        fmt = self.response_format
        if fmt is None:
            return self
        fmt_type = fmt.get("type")
        if fmt_type not in ("text", "json_object", "json_schema"):
            raise ValueError(
                "response_format type must be 'text', 'json_object', "
                "or 'json_schema'"
            )
        if fmt_type == "json_schema":
            if set(fmt) - {"type", "json_schema"}:
                raise ValueError("response_format has unknown fields")
            spec = fmt.get("json_schema")
            if not isinstance(spec, dict):
                raise ValueError("response_format json_schema must be an object")
            if set(spec) - {"name", "description", "schema", "strict"}:
                raise ValueError("response_format json_schema has unknown fields")
            name = spec.get("name")
            if not isinstance(name, str) or not name.strip():
                raise ValueError("response_format json_schema needs a name")
            if not isinstance(spec.get("schema"), dict):
                raise ValueError("response_format json_schema needs a schema object")
            if "strict" in spec and not isinstance(spec["strict"], bool):
                raise ValueError("response_format json_schema strict must be a boolean")
        elif set(fmt) - {"type"}:
            raise ValueError("response_format has unknown fields")
        if fmt_type == "text":
            self.response_format = None
        elif self.model.startswith("claude-"):
            raise ValueError(
                f"response_format '{fmt_type}' is not supported for "
                "Anthropic models"
            )
        return self

    @model_validator(mode="after")
    def _tools_and_tool_choice_agree(self) -> "ChatRequest":
        # An empty tools list means no tools; normalize it so the cache
        # check and both providers see the same thing instead of one
        # path treating [] as "tools requested" and another as none.
        if self.tools is not None and len(self.tools) == 0:
            self.tools = None
        if self.tool_choice is not None and not self.tools:
            raise ValueError("tool_choice requires tools")
        if isinstance(self.tool_choice, str) and self.tool_choice not in (
            "auto",
            "none",
            "required",
        ):
            raise ValueError(
                "tool_choice must be 'auto', 'none', 'required', "
                "or a named-function object"
            )
        return self


class ChatChoice(BaseModel):
    index: int = 0
    message: Optional[dict[str, Any]] = None
    delta: Optional[dict[str, Any]] = None
    finish_reason: Optional[str] = None


class ChatResponse(BaseModel):
    """OpenAI-compatible chat completion response."""
    id: Optional[str] = None
    object: str = "chat.completion"
    created: Optional[int] = None
    model: str = ""
    choices: list[ChatChoice] = []
    usage: Optional[dict[str, int]] = None


class TenantConfig(BaseModel):
    tenant_id: str
    rate_limit_rpm: int = 60
    allowed_models: list[str] = Field(default_factory=lambda: ["gpt-4", "gpt-3.5-turbo", "claude-3-sonnet"])
    allow_tool_calls: bool = True
    system_prompt_override: Optional[str] = None


class AuditLogEntry(BaseModel):
    tenant_id: str
    user_id: Optional[str] = None
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: Optional[int] = None
    cost_usd: Optional[float] = None
    cache_hit: bool = False
    error_message: Optional[str] = None
