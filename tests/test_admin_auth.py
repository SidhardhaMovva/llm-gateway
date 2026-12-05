"""Tests for dashboard admin-key authentication.

When GATEWAY_ADMIN_KEY is unset the dashboard stays open (local
development needs no setup). When it is set, every dashboard endpoint
requires the matching X-Admin-Key header, rejected with 401 before any
database query runs. /health and / stay public either way.
"""
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.observability import dashboard


class _FakeConn:
    """Records fetch/fetchrow calls and returns canned rows."""

    def __init__(self, rows=None, row=None):
        self.rows = rows if rows is not None else []
        # /dashboard/cache reads hits/total from a single row.
        self.row = row if row is not None else {"hits": 0, "total": 0}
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
    monkeypatch.delenv("GATEWAY_ADMIN_KEY", raising=False)
    test_client = TestClient(app, raise_server_exceptions=False)
    test_client.conn = conn
    return test_client


DASHBOARD_PATHS = [
    "/dashboard/usage",
    "/dashboard/latency",
    "/dashboard/cache",
    "/dashboard/errors",
]


def test_dashboard_open_when_no_admin_key_configured(client):
    for path in DASHBOARD_PATHS:
        resp = client.get(path)
        assert resp.status_code == 200, path


@pytest.mark.parametrize("path", DASHBOARD_PATHS)
def test_dashboard_rejects_missing_key_when_configured(client, monkeypatch, path):
    monkeypatch.setenv("GATEWAY_ADMIN_KEY", "secret-admin-key")
    resp = client.get(path)
    assert resp.status_code == 401
    assert resp.json()["detail"] == "Admin key required"
    assert client.conn.calls == [], "rejected request must not touch the database"


@pytest.mark.parametrize("path", DASHBOARD_PATHS)
def test_dashboard_rejects_wrong_key(client, monkeypatch, path):
    monkeypatch.setenv("GATEWAY_ADMIN_KEY", "secret-admin-key")
    resp = client.get(path, headers={"X-Admin-Key": "not-the-key"})
    assert resp.status_code == 401
    assert client.conn.calls == []


@pytest.mark.parametrize("path", DASHBOARD_PATHS)
def test_dashboard_accepts_correct_key(client, monkeypatch, path):
    monkeypatch.setenv("GATEWAY_ADMIN_KEY", "secret-admin-key")
    resp = client.get(path, headers={"X-Admin-Key": "secret-admin-key"})
    assert resp.status_code == 200, path


def test_health_and_root_stay_public_when_admin_key_configured(client, monkeypatch):
    monkeypatch.setenv("GATEWAY_ADMIN_KEY", "secret-admin-key")
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/").json()["service"] == "LLM Gateway"
