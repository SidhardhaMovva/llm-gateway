"""
Token and cost tracking helpers; aggregates are stored via audit_logger.
Dashboard reads from usage_aggregates and audit_log.

The daily spend cap lives here too: it is a cost-control check, not an
auth check, and it reads the same aggregates the dashboard shows.
"""
from typing import Optional

from fastapi import HTTPException

from app import db


async def check_spend_cap(tenant_config: Optional[dict], tenant_id: str) -> None:
    """Reject the request when the tenant has spent its daily budget.

    A tenant with no daily_spend_limit_usd configured is never capped,
    so existing tenants and local development are unaffected. The cap is
    checked in the pre-flight, before the cache and the provider, so an
    over-budget tenant gets 402 even for a prompt that would have hit
    the cache: a cached answer costs nothing, but the cap is the
    operator's off switch for the tenant, and one check in one place
    keeps the failure mode obvious. Spend is read from
    usage_aggregates, which the audit logger updates per request, so
    the figure lags at most one request behind reality.
    """
    limit = (tenant_config or {}).get("daily_spend_limit_usd")
    if limit is None:
        return
    spent = await db.get_today_spend_usd(tenant_id)
    if spent >= float(limit):
        raise HTTPException(
            status_code=402,
            detail=(
                f"Daily spend limit reached: "
                f"${spent:.2f} of ${float(limit):.2f} spent"
            ),
        )
