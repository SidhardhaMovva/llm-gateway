"""
Per-tenant tool-call permission scoping: allow or deny tool_choice / tools in request.
"""
from typing import Any, Optional


def scope_tools_for_tenant(
    tenant_config: Optional[dict],
    tools: Optional[list[dict[str, Any]]],
    tool_choice: Optional[Any],
) -> tuple[Optional[list[dict[str, Any]]], Optional[Any]]:
    """
    If tenant has allow_tool_calls=False, strip tools and tool_choice.
    Returns (allowed_tools, allowed_tool_choice).
    """
    if tenant_config is None:
        return tools, tool_choice
    if not tenant_config.get("allow_tool_calls", True):
        return None, None
    return tools, tool_choice


def is_model_allowed(tenant_config: Optional[dict], model: str) -> bool:
    """Whether this tenant may call this model.

    The tenant's ``allowed_models`` list (from tenant_config) is an
    allowlist of model names. A tenant with no config, or no list
    stored, may call any model; an explicitly empty list allows none.
    An entry matches the model itself or a dated variant of it, so
    ``claude-3-opus`` allows ``claude-3-opus-20240229`` — but the
    match needs a dash after the entry, so ``gpt-4`` does not allow
    ``gpt-4o``: a new model family is never allowed by accident.
    """
    if tenant_config is None:
        return True
    allowed = tenant_config.get("allowed_models")
    if allowed is None:
        return True
    return any(model == entry or model.startswith(entry + "-") for entry in allowed)


def resolve_max_tokens(
    tenant_config: Optional[dict], requested: Optional[int]
) -> Optional[int]:
    """The effective max_tokens for this request under the tenant's cap.

    The tenant's ``max_tokens_limit`` (from tenant_config) is a ceiling
    on completion tokens per request. A tenant with no config, or no
    limit stored, is unaffected and the request passes through as-is.
    A request asking for more than the limit raises ValueError; a
    request that omits max_tokens gets the limit applied as its value,
    so the cap cannot be bypassed by leaving the field out and letting
    the provider run to its own default.
    """
    if tenant_config is None:
        return requested
    limit = tenant_config.get("max_tokens_limit")
    if limit is None:
        return requested
    if requested is not None and requested > limit:
        raise ValueError(
            f"Requested max_tokens {requested} exceeds this tenant's limit of {limit}"
        )
    return limit if requested is None else requested
