"""Tests for the dashboard endpoints with a fake connection pool.

The endpoints only build SQL and shape rows, so the pool is faked and
the test asserts on the SQL parameters actually sent — in particular
that tenant and provider filters reach the query instead of being
silently dropped.
"""
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.observability import dashboard


class _FakeConn:
    """Records fetch/fetchrow calls and returns canned rows."""

    def __init__(self, rows=None, row=None):
        self.rows = rows if rows is not None else []
        self.row = row
        self.calls: list[tuple[str, tuple]] = []

    async def fetch(self, query, *args):
        self.calls.append((query, args))
        return self.rows

    async def fetchrow(self, query, *args):
        self.calls.append((query, args))
        return self.row


class _FakeAcquire:
    def __init__(self, conn):
        self.conn = conn

    async def __aenter__(self):
        return self.conn

    async def __aexit__(self, *exc):
        return False


class _FakePool:
    def __init__(self, conn):
        self.conn = conn

    def acquire(self):
        return _FakeAcquire(self.conn)


@pytest.fixture
def client(monkeypatch):
    """TestClient with the dashboard's init_db pointed at a fake pool.

    The client is not used as a context manager, so the app lifespan
    (which opens a real PostgreSQL pool) never runs.
    """
    conn = _FakeConn()
    pool = _FakePool(conn)

    async def fake_init_db():
        return pool

    monkeypatch.setattr(dashboard, "init_db", fake_init_db)
    test_client = TestClient(app, raise_server_exceptions=False)
    test_client.conn = conn
    return test_client


def test_usage_returns_rows_for_tenant_and_days(client):
    client.conn.rows = [
        {"tenant_id": "acme", "provider": "openai", "total_requests": 5},
    ]
    resp = client.get("/dashboard/usage?tenant_id=acme&days=30")
    assert resp.status_code == 200
    assert resp.json() == [{"tenant_id": "acme", "provider": "openai", "total_requests": 5}]
    query, args = client.conn.calls[0]
    assert args[0] == "acme"
    assert "tenant_id = $1" in query


def test_errors_with_tenant_and_provider_filters_by_both(client):
    client.conn.rows = [{"provider": "anthropic", "model": "claude-3-haiku-20240307", "error_count": 2}]
    resp = client.get("/dashboard/errors?tenant_id=acme&provider=anthropic")
    assert resp.status_code == 200
    assert resp.json()[0]["error_count"] == 2
    query, args = client.conn.calls[0]
    assert "anthropic" in args, "provider filter never reached the query"
    assert "provider" in query


def test_errors_with_provider_only_filters_by_provider(client):
    resp = client.get("/dashboard/errors?provider=openai")
    assert resp.status_code == 200
    query, args = client.conn.calls[0]
    assert "openai" in args, "provider filter never reached the query"
    assert "provider" in query


def test_latency_with_tenant_only_uses_matching_placeholders(client):
    resp = client.get("/dashboard/latency?tenant_id=acme")
    assert resp.status_code == 200
    query, args = client.conn.calls[0]
    assert args == ("acme", 100)
    assert "LIMIT $2" in query


def test_latency_with_provider_only_filters_by_provider(client):
    resp = client.get("/dashboard/latency?provider=openai")
    assert resp.status_code == 200
    query, args = client.conn.calls[0]
    assert "openai" in args, "provider filter never reached the query"
    assert "provider" in query


def test_latency_with_tenant_and_provider_filters_by_both(client):
    client.conn.rows = [{"provider": "openai", "model": "gpt-4", "avg_latency_ms": 420, "request_count": 9}]
    resp = client.get("/dashboard/latency?tenant_id=acme&provider=openai")
    assert resp.status_code == 200
    assert resp.json()[0]["avg_latency_ms"] == 420
    query, args = client.conn.calls[0]
    assert args[0] == "acme" and args[1] == "openai"


def test_cache_stats_reports_hit_rate(client):
    client.conn.row = {"hits": 3, "total": 4}
    resp = client.get("/dashboard/cache")
    assert resp.status_code == 200
    assert resp.json() == {"cache_hits": 3, "total_requests": 4, "hit_rate_pct": 75.0}


def test_cache_stats_with_no_requests_reports_zero_rate(client):
    client.conn.row = {"hits": 0, "total": 0}
    resp = client.get("/dashboard/cache")
    assert resp.status_code == 200
    assert resp.json() == {"cache_hits": 0, "total_requests": 0, "hit_rate_pct": 0}


def test_health_and_root_do_not_need_the_database(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/").json()["service"] == "LLM Gateway"
