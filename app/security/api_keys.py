"""
Per-tenant API-key authentication for the chat endpoint.

Tenancy used to be a bare header: anyone who knew a tenant id could spend
that tenant's budget. A key is now the proof of identity:

- Each tenant may have one API key, stored in the database only as a
  SHA-256 hash (never the key itself).
- Callers send it as ``Authorization: Bearer <key>``. The key identifies
  the tenant, so a valid key is enough on its own; an ``X-Tenant-ID``
  header sent alongside must name the same tenant or the request is
  rejected, so a key can never be combined with a different tenant.
- A tenant with no key configured keeps working on the header alone, so
  existing callers and local development are unaffected. Once a key is
  set for a tenant, the header alone is no longer enough for that tenant.

Generate a hash for a new key with:
    python -m app.security.api_keys <key>
then store it with:
    UPDATE tenant_config SET api_key_hash = '<hash>' WHERE tenant_id = '<tenant>';
"""
import hashlib
from dataclasses import dataclass
from typing import Optional

from fastapi import HTTPException, Request

from app import db


def hash_api_key(key: str) -> str:
    """SHA-256 hex digest of an API key. The digest is what is stored."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def extract_bearer_token(request: Request) -> Optional[str]:
    """Return the token from an ``Authorization: Bearer <token>`` header."""
    header = request.headers.get("Authorization")
    if not header:
        return None
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return None
    return token.strip()


@dataclass
class AuthenticatedTenant:
    tenant_id: str
    config: Optional[dict]


async def authenticate_request(request: Request) -> AuthenticatedTenant:
    """Resolve and authenticate the calling tenant.

    Raises 401 when a bearer token is present but unknown, when a token
    and an X-Tenant-ID header disagree, or when a tenant that has a key
    configured is called without one.
    """
    token = extract_bearer_token(request)
    header_tenant = request.headers.get("X-Tenant-ID")

    if token is not None:
        tenant_id = await db.get_tenant_id_by_api_key_hash(hash_api_key(token))
        if tenant_id is None:
            raise HTTPException(status_code=401, detail="Invalid API key")
        if header_tenant is not None and header_tenant != tenant_id:
            raise HTTPException(
                status_code=401,
                detail="X-Tenant-ID does not match the API key",
            )
        config = await db.get_tenant_config(tenant_id)
        return AuthenticatedTenant(tenant_id=tenant_id, config=config)

    tenant_id = header_tenant or "default"
    config = await db.get_tenant_config(tenant_id)
    if config is not None and config.get("api_key_hash"):
        raise HTTPException(
            status_code=401, detail="API key required for this tenant"
        )
    return AuthenticatedTenant(tenant_id=tenant_id, config=config)


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("usage: python -m app.security.api_keys <api-key>", file=sys.stderr)
        raise SystemExit(2)
    print(hash_api_key(sys.argv[1]))
