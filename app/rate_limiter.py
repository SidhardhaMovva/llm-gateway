"""
Per-tenant rate limiting using Redis (sliding window / fixed window).
Limit: requests per minute per tenant.
"""
import time
from typing import Optional
from app.cache.redis_client import get_redis


RATE_LIMIT_PREFIX = "llm_gateway:rate:"
WINDOW_SECONDS = 60


async def check_rate_limit(tenant_id: str, limit_rpm: int) -> tuple[bool, int]:
    """
    Returns (allowed, current_count).
    Uses a simple fixed window: key = tenant_id, value = count, expire = 60s.
    """
    if limit_rpm <= 0:
        return True, 0

    r = await get_redis()
    key = f"{RATE_LIMIT_PREFIX}{tenant_id}"
    count = await r.incr(key)
    if count == 1:
        await r.expire(key, WINDOW_SECONDS)

    allowed = count <= limit_rpm
    return allowed, count


async def retry_after_seconds(tenant_id: str) -> int:
    """Seconds until the tenant's rate-limit window resets.

    Read from the window key's TTL, so a rejected caller can be told
    when to retry instead of guessing. Redis reports -2 when the key
    is gone (the window already reset, so retrying now is fine) and
    -1 when the key exists with no expiry; that second case should
    not happen because the first request in a window sets the expiry,
    but if it ever does the window would never reset, so heal it by
    setting the expiry here. The result is clamped to the window
    length so the header never promises a longer wait than a window.
    """
    r = await get_redis()
    key = f"{RATE_LIMIT_PREFIX}{tenant_id}"
    ttl = await r.ttl(key)
    if ttl == -2:
        return 0
    if ttl < 0:
        await r.expire(key, WINDOW_SECONDS)
        return WINDOW_SECONDS
    return min(ttl, WINDOW_SECONDS)


async def get_remaining(tenant_id: str, limit_rpm: int) -> int:
    r = await get_redis()
    key = f"{RATE_LIMIT_PREFIX}{tenant_id}"
    count = int(await r.get(key) or 0)
    return max(0, limit_rpm - count)
