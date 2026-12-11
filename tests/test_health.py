"""Tests for the liveness and readiness probes.

/health only proves the process is up. /health/ready additionally
requires PostgreSQL and Redis to answer, because both sit on the
serving path (auth/audit and rate limiting); either one down returns
503 with a per-dependency status and no error detail.
"""
import asyncio

import pytest
from fastapi.testclient import TestClient

from app import db, main
from app.cache import redis_client


@pytest.fixture
def client(monkeypatch):
    """TestClient with both dependency pings stubbed healthy by default.

    The client is not used as a context manager, so the app lifespan
    (which opens a real PostgreSQL pool) never runs.
    """
    state = {"db": True, "redis": True}

    async def fake_ping_db():
        return state["db"]

    async def fake_ping_redis():
        return state["redis"]

    monkeypatch.setattr(main, "ping_db", fake_ping_db)
    monkeypatch.setattr(main, "ping_redis", fake_ping_redis)
    test_client = TestClient(main.app, raise_server_exceptions=False)
    test_client.state = state
    return test_client


def test_health_is_liveness_only(client):
    # Even with both dependencies down, liveness stays ok: restarting
    # the gateway would not fix a dead dependency.
    client.state["db"] = False
    client.state["redis"] = False
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_ready_when_both_dependencies_answer(client):
    resp = client.get("/health/ready")
    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ready",
        "checks": {"postgres": "ok", "redis": "ok"},
    }


@pytest.mark.parametrize(
    "down,checks",
    [
        ("db", {"postgres": "error", "redis": "ok"}),
        ("redis", {"postgres": "ok", "redis": "error"}),
    ],
)
def test_not_ready_when_one_dependency_is_down(client, down, checks):
    client.state[down] = False
    resp = client.get("/health/ready")
    assert resp.status_code == 503
    assert resp.json() == {"status": "not_ready", "checks": checks}


def test_not_ready_when_both_dependencies_are_down(client):
    client.state["db"] = False
    client.state["redis"] = False
    resp = client.get("/health/ready")
    assert resp.status_code == 503
    assert resp.json()["checks"] == {"postgres": "error", "redis": "error"}


# --- ping_db / ping_redis units -------------------------------------------


class _FakePool:
    def __init__(self, error=None, delay=0):
        self.error = error
        self.delay = delay
        self.queries = []

    async def fetchval(self, query):
        self.queries.append(query)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return 1


def test_ping_db_true_when_postgres_answers(monkeypatch, run):
    pool = _FakePool()
    monkeypatch.setattr(db, "_pool", pool)
    assert run(db.ping_db()) is True
    assert pool.queries == ["SELECT 1"]


def test_ping_db_false_without_a_pool(monkeypatch, run):
    # Startup has not opened a pool yet; readiness must not create one.
    monkeypatch.setattr(db, "_pool", None)
    assert run(db.ping_db()) is False


def test_ping_db_false_on_error(monkeypatch, run):
    monkeypatch.setattr(db, "_pool", _FakePool(error=ConnectionError("down")))
    assert run(db.ping_db()) is False


def test_ping_db_false_on_timeout(monkeypatch, run):
    monkeypatch.setattr(db, "_pool", _FakePool(delay=1))
    assert run(db.ping_db(timeout_seconds=0.01)) is False


class _FakeRedisClient:
    def __init__(self, error=None, delay=0):
        self.error = error
        self.delay = delay

    async def ping(self):
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return True


def test_ping_redis_true_when_redis_answers(monkeypatch, run):
    monkeypatch.setattr(redis_client, "_client", _FakeRedisClient())
    assert run(redis_client.ping_redis()) is True


def test_ping_redis_false_without_a_client(monkeypatch, run):
    monkeypatch.setattr(redis_client, "_client", None)
    assert run(redis_client.ping_redis()) is False


def test_ping_redis_false_on_error(monkeypatch, run):
    monkeypatch.setattr(
        redis_client, "_client", _FakeRedisClient(error=ConnectionError("down"))
    )
    assert run(redis_client.ping_redis()) is False


def test_ping_redis_false_on_timeout(monkeypatch, run):
    monkeypatch.setattr(redis_client, "_client", _FakeRedisClient(delay=1))
    assert run(redis_client.ping_redis(timeout_seconds=0.01)) is False
