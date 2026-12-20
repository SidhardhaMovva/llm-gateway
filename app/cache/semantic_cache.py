"""
Semantic cache: embed prompt, cosine similarity with stored entries, return cached response if match.
Uses OpenAI embeddings and Redis for storage.
"""
import json
import logging
import uuid
import numpy as np
from typing import Any, Optional

from app.cache.redis_client import get_redis, set_json, get_json
from app.providers.openai_provider import get_embedding

logger = logging.getLogger(__name__)

# Key prefix and list key for semantic entries
SEMANTIC_PREFIX = "llm_gateway:semantic:"
SEMANTIC_INDEX_KEY = "llm_gateway:semantic_index"
MAX_CACHE_ENTRIES = 500
SIMILARITY_THRESHOLD = 0.95


def cosine_similarity(a: list[float], b: list[float]) -> float:
    va, vb = np.array(a, dtype=float), np.array(b, dtype=float)
    return float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-9))


async def _get_index() -> list[dict]:
    r = await get_redis()
    raw = await r.get(SEMANTIC_INDEX_KEY)
    if not raw:
        return []
    try:
        index = json.loads(raw)
    except json.JSONDecodeError:
        return []
    # Anything that is not a list of entries is treated as an empty
    # cache rather than trusted; a corrupted index must not break
    # lookups for every tenant until its TTL expires.
    return index if isinstance(index, list) else []


async def _set_index(entries: list[dict], max_entries: int = MAX_CACHE_ENTRIES) -> None:
    if len(entries) > max_entries:
        entries = entries[-max_entries:]
    r = await get_redis()
    await r.set(SEMANTIC_INDEX_KEY, json.dumps(entries), ex=86400 * 7)  # 7 days


async def get_cached_response(
    prompt_text: str, *, tenant_id: str, model: str
) -> Optional[dict[str, Any]]:
    """
    Embed prompt, compare to stored embeddings; if similarity >= threshold, return cached response.

    Only entries stored for the same tenant and the same model can hit.
    A prompt alone does not identify a reusable answer: a response from
    a cheaper fallback model must not be served to a request that asked
    for the primary model, and one tenant's cached answer must not be
    served to another tenant. Entries written before this scoping was
    added carry no tenant/model and therefore never match; they age out
    with the index TTL instead of being served unscoped.

    The cache is an optimization, not a control, so any failure here —
    the embedding call, Redis, or a malformed stored entry — is a miss,
    never an error for a request the provider could still answer. That
    is deliberately different from rate limiting, which fails closed:
    a cache outage should cost money, not correctness or availability.
    """
    try:
        query_embedding = await get_embedding(prompt_text)
        index = await _get_index()
        if not index:
            return None

        best_score = 0.0
        best_id = None
        for entry in index:
            if not isinstance(entry, dict):
                continue
            if entry.get("tenant_id") != tenant_id or entry.get("model") != model:
                continue
            emb = entry.get("embedding")
            if not emb:
                continue
            sim = cosine_similarity(query_embedding, emb)
            if sim >= SIMILARITY_THRESHOLD and sim > best_score:
                best_score = sim
                best_id = entry.get("response_id")

        if best_id is None:
            return None

        return await get_json(f"{SEMANTIC_PREFIX}resp:{best_id}")
    except Exception:
        logger.warning("Semantic cache lookup failed; treating as a miss", exc_info=True)
        return None


async def set_cached_response(
    prompt_text: str,
    response: dict[str, Any],
    *,
    tenant_id: str,
    model: str,
    ttl_seconds: int = 3600,
) -> None:
    """
    Embed prompt, store embedding + response in Redis, append to index.

    The tenant and the model that actually produced the response are
    stored on the index entry, so a later lookup can scope to them.
    Callers pass the model that ran, which on a fallback is the
    fallback model, not the one originally requested.

    Best-effort like the lookup: this runs after the provider has
    already answered and been paid for, so a Redis or embedding
    failure here must not turn a successful response into an error.
    The next similar request simply pays for a provider call again.
    """
    try:
        embedding = await get_embedding(prompt_text)

        response_id = str(uuid.uuid4())
        await set_json(
            f"{SEMANTIC_PREFIX}resp:{response_id}", response, ttl_seconds=ttl_seconds
        )

        index = await _get_index()
        index.append(
            {
                "response_id": response_id,
                "embedding": embedding,
                "tenant_id": tenant_id,
                "model": model,
            }
        )
        await _set_index(index)
    except Exception:
        logger.warning("Semantic cache store failed; response not cached", exc_info=True)
