"""Tests for the per-tenant daily spend cap.

No network, no API keys, no Redis, no Postgres: the database read is
faked, and the proxy-level tests reuse the same monkeypatched-harness
pattern as test_proxy.py.
"""
from contextlib import asynccontextmanager
from datetime import date
from decimal import Decimal
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app import db, proxy
from app.cache import semantic_cache
from app.observability import usage_tracker
from app.providers import openai_provider


class FakeRequest:
    def __init__(self, tenant_id="tenant-1"):
        self.headers = {"X-Tenant-ID": tenant_id} if tenant_id else {}


def _body(model="gpt-4", content="Say hello"):
    return {"model": model, "messages": [{"role": "user", "content": content}]}


# ---------------------------------------------------------------------------
# check_spend_cap unit tests
# ---------------------------------------------------------------------------


def test_no_limit_configured_never_blocks(run, monkeypatch):
    async def spend(tenant_id):
        return 999.0

    monkeypatch.setattr(db, "get_today_spend_usd", spend)
    run(usage_tracker.check_spend_cap({"tenant_id": "t1"}, "t1"))


def test_no_config_never_blocks(run, monkeypatch):
    async def spend(tenant_id):
        return 999.0

    monkeypatch.setattr(db, "get_today_spend_usd", spend)
    run(usage_tracker.check_spend_cap(None, "t1"))


def test_spend_below_limit_passes(run, monkeypatch):
    async def spend(tenant_id):
        return 4.99

    monkeypatch.setattr(db, "get_today_spend_usd", spend)
    run(usage_tracker.check_spend_cap({"daily_spend_limit_usd": 5.0}, "t1"))


def test_spend_at_limit_is_rejected_with_402(run, monkeypatch):
    async def spend(tenant_id):
        return 5.0

    monkeypatch.setattr(db, "get_today_spend_usd", spend)
    with pytest.raises(HTTPException) as exc:
        run(usage_tracker.check_spend_cap({"daily_spend_limit_usd": 5.0}, "t1"))
    assert exc.value.status_code == 402
    assert "5.00" in exc.value.detail


def test_spend_over_limit_is_rejected_with_402(run, monkeypatch):
    async def spend(tenant_id):
        return 12.34

    monkeypatch.setattr(db, "get_today_spend_usd", spend)
    with pytest.raises(HTTPException) as exc:
        run(
            usage_tracker.check_spend_cap(
                {"daily_spend_limit_usd": Decimal("5.00")}, "t1"
            )
        )
    assert exc.value.status_code == 402
    assert "12.34" in exc.value.detail


# ---------------------------------------------------------------------------
# db.get_today_spend_usd with a fake pool
# ---------------------------------------------------------------------------


class FakeConn:
    def __init__(self, total):
        self.total = total
        self.seen_args = None

    async def fetchval(self, query, *args):
        self.seen_args = args
        return self.total


class FakePool:
    def __init__(self, total):
        self.conn = FakeConn(total)

    @asynccontextmanager
    async def acquire(self):
        yield self.conn


def test_get_today_spend_reads_today_for_the_tenant(run, monkeypatch):
    pool = FakePool(Decimal("4.25"))

    async def fake_init_db():
        return pool

    monkeypatch.setattr(db, "init_db", fake_init_db)
    assert run(db.get_today_spend_usd("acme")) == 4.25
    assert pool.conn.seen_args == ("acme", date.today())


def test_get_today_spend_returns_zero_without_rows(run, monkeypatch):
    pool = FakePool(None)

    async def fake_init_db():
        return pool

    monkeypatch.setattr(db, "init_db", fake_init_db)
    assert run(db.get_today_spend_usd("acme")) == 0.0


# ---------------------------------------------------------------------------
# Proxy-level tests: the cap is enforced in the pre-flight
# ---------------------------------------------------------------------------


@pytest.fixture
def capped_harness(monkeypatch):
    """Patch every external dependency of proxy_chat; record the calls.

    spend/limit are dicts so a test can move the tenant over its cap.
    """
    calls = {"openai": [], "audit": [], "cache_set": [], "streams": []}
    spend = {"today": 0.0}
    limit = {"value": 5.0}

    async def fake_tenant_config(tenant_id):
        config = {"tenant_id": tenant_id, "rate_limit_rpm": 60}
        if limit["value"] is not None:
            config["daily_spend_limit_usd"] = limit["value"]
        return config

    async def fake_today_spend(tenant_id):
        return spend["today"]

    async def fake_rate_limit(tenant_id, limit_rpm):
        return True, 1

    async def fake_cache_get(prompt_text, **kwargs):
        return None

    async def fake_cache_set(prompt_text, response, **kwargs):
        calls["cache_set"].append((prompt_text, response))

    async def fake_log_request(**kwargs):
        calls["audit"].append(kwargs)

    def _openai_response():
        payload = {
            "id": "chatcmpl-fake",
            "object": "chat.completion",
            "model": "gpt-4",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            model_dump=lambda: payload,
        )

    async def fake_openai_chat(**kwargs):
        calls["openai"].append(kwargs)
        return _openai_response()

    async def fake_provider_stream(*args, **kwargs):
        calls["streams"].append(args)

        async def gen():
            yield {"choices": [{"delta": {"content": "hi"}}]}

        return gen()

    monkeypatch.setattr(db, "get_tenant_config", fake_tenant_config)
    monkeypatch.setattr(db, "get_today_spend_usd", fake_today_spend)
    monkeypatch.setattr(proxy, "check_rate_limit", fake_rate_limit)
    monkeypatch.setattr(semantic_cache, "get_cached_response", fake_cache_get)
    monkeypatch.setattr(semantic_cache, "set_cached_response", fake_cache_set)
    monkeypatch.setattr(proxy, "log_request", fake_log_request)
    monkeypatch.setattr(openai_provider, "chat_completion", fake_openai_chat)
    monkeypatch.setattr(proxy, "_call_provider_stream", fake_provider_stream)
    return calls, spend, limit


def test_under_cap_request_proceeds(capped_harness, run):
    calls, spend, _ = capped_harness
    spend["today"] = 1.0
    result = run(proxy.proxy_chat(FakeRequest(), _body()))
    assert result["choices"][0]["message"]["content"] == "Hello"
    assert len(calls["openai"]) == 1


def test_over_cap_request_is_rejected_before_the_provider(capped_harness, run):
    calls, spend, _ = capped_harness
    spend["today"] = 5.0
    with pytest.raises(HTTPException) as exc:
        run(proxy.proxy_chat(FakeRequest(), _body()))
    assert exc.value.status_code == 402
    assert calls["openai"] == []
    assert calls["audit"] == []
    assert calls["cache_set"] == []


def test_no_limit_configured_request_proceeds(capped_harness, run):
    calls, spend, limit = capped_harness
    spend["today"] = 999.0
    limit["value"] = None
    result = run(proxy.proxy_chat(FakeRequest(), _body()))
    assert result["choices"][0]["message"]["content"] == "Hello"
    assert len(calls["openai"]) == 1


def test_over_cap_stream_is_rejected_before_opening(capped_harness, run):
    calls, spend, _ = capped_harness
    spend["today"] = 7.5
    with pytest.raises(HTTPException) as exc:
        run(proxy.open_chat_stream(FakeRequest(), _body()))
    assert exc.value.status_code == 402
    assert calls["streams"] == []
