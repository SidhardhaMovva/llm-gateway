"""
Admin-key authentication for the dashboard endpoints.

The dashboard exposes usage, cost, and error data for every tenant, so
it must not be open to anyone who can reach the service. Protection is
a single shared secret, set with the ``GATEWAY_ADMIN_KEY`` environment
variable and sent as an ``X-Admin-Key`` header:

- No key configured: the dashboard stays open, so local development
  needs no setup. This mirrors the per-tenant API keys, where a tenant
  with no key works on the header alone.
- Key configured: every dashboard request without the matching header
  is rejected with 401 before any database query runs, so an
  unauthenticated caller cannot even learn whether the tables exist.

The key is compared with ``secrets.compare_digest`` so the check runs
in constant time. It is a single shared secret on purpose: the
dashboard has no per-user accounts, and rotating the key is a restart
with a new value.
"""
import os
import secrets

from fastapi import HTTPException, Request

ADMIN_KEY_HEADER = "X-Admin-Key"
ADMIN_KEY_ENV_VAR = "GATEWAY_ADMIN_KEY"


def get_admin_key() -> str | None:
    """The configured admin key, or None when the dashboard is unprotected."""
    key = os.getenv(ADMIN_KEY_ENV_VAR)
    return key or None


async def require_admin_key(request: Request) -> None:
    """FastAPI dependency: reject dashboard calls without the admin key.

    Raises 401 when a key is configured and the request does not carry
    it. When no key is configured the dashboard is open.
    """
    admin_key = get_admin_key()
    if admin_key is None:
        return
    provided = request.headers.get(ADMIN_KEY_HEADER)
    if provided is None or not secrets.compare_digest(provided, admin_key):
        raise HTTPException(status_code=401, detail="Admin key required")
