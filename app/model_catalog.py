"""
The model list behind GET /v1/models.

OpenAI-compatible clients ask a gateway which models they may call
before they call one, so the list has to answer for the calling
tenant, not for the gateway in general: advertising a model the
tenant's allowlist would reject with 403 only moves the failure to
the first chat request.

- A tenant with an ``allowed_models`` list stored sees exactly that
  list, in the operator's order. An explicitly empty list sees no
  models, matching the allowlist check that allows none.
- A tenant with no list stored (or no config at all) is unrestricted
  on the chat endpoint, so it sees the gateway's known catalog: the
  models the providers price and route today. That catalog is
  derived from the providers' cost tables instead of a second
  hand-maintained list, so a model added for pricing is listed
  without another edit, and the two cannot drift apart.
"""
from typing import Optional

from app.fallback import get_provider
from app.providers.anthropic_provider import ANTHROPIC_COST
from app.providers.openai_provider import OPENAI_COST
from app.security.permissions import is_model_allowed

# The models the gateway knows how to route and price, OpenAI first.
KNOWN_MODELS: tuple[str, ...] = tuple(OPENAI_COST) + tuple(ANTHROPIC_COST)


def model_entry(model_id: str) -> dict:
    """One model in the shape OpenAI clients parse.

    ``created`` is 0: the gateway does not track provider release
    dates, and an invented timestamp would be worse than an honest
    placeholder. ``owned_by`` names the provider the model routes to.
    """
    return {
        "id": model_id,
        "object": "model",
        "created": 0,
        "owned_by": get_provider(model_id),
    }


def list_models_for_tenant(tenant_config: Optional[dict]) -> list[dict]:
    """The models this tenant may call, as model entries."""
    allowed = (tenant_config or {}).get("allowed_models")
    if allowed is None:
        return [model_entry(model_id) for model_id in KNOWN_MODELS]
    # The operator's list, de-duplicated in order: a repeated entry
    # in tenant_config is a config typo, not two models.
    seen: set[str] = set()
    entries = []
    for model_id in allowed:
        if model_id not in seen:
            seen.add(model_id)
            entries.append(model_entry(model_id))
    return entries


def get_model_for_tenant(
    tenant_config: Optional[dict], model_id: str
) -> Optional[dict]:
    """One model entry, or None when this tenant may not see it.

    A restricted tenant may retrieve any model its allowlist permits,
    including a dated variant of a listed family (``claude-3-opus``
    permits ``claude-3-opus-20240229``), because that is what the
    chat endpoint would accept. An unrestricted tenant may retrieve
    the known catalog; anything else is unknown to the gateway, even
    though chat would pass it through to a provider, so it is a 404
    here the same way an unknown model is at OpenAI.
    """
    allowed = (tenant_config or {}).get("allowed_models")
    if allowed is not None:
        if is_model_allowed(tenant_config, model_id):
            return model_entry(model_id)
        return None
    if model_id in KNOWN_MODELS:
        return model_entry(model_id)
    return None
