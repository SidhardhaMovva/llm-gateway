"""Tests for the semantic cache and the Redis JSON helpers."""
import pytest

from app.cache import redis_client, semantic_cache
from app.cache.semantic_cache import cosine_similarity


def _fake_embedding_factory():
    """Deterministic embeddings: 'hello*' prompts -> e1, anything else -> e2."""

    async def fake_embedding(text: str):
        return [1.0, 0.0] if text.startswith("hello") else [0.0, 1.0]

    return fake_embedding


# ---------- cosine similarity ----------

def test_cosine_identical_vectors_is_one():
    assert cosine_similarity([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)


def test_cosine_orthogonal_vectors_is_zero():
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_cosine_opposite_vectors_is_minus_one():
    assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)


def test_cosine_is_scale_invariant():
    assert cosine_similarity([2.0, 0.0], [5.0, 0.0]) == pytest.approx(1.0)


def test_cosine_zero_vector_does_not_crash():
    assert cosine_similarity([0.0, 0.0], [1.0, 1.0]) == pytest.approx(0.0)


# ---------- redis JSON helpers ----------

def test_set_and_get_json_round_trip(fake_redis, run):
    run(redis_client.set_json("k1", {"a": [1, 2, 3]}))
    assert run(redis_client.get_json("k1")) == {"a": [1, 2, 3]}


def test_get_json_missing_key_returns_none(fake_redis, run):
    assert run(redis_client.get_json("nope")) is None


def test_get_json_invalid_json_returns_raw_string(fake_redis, run):
    fake_redis.data["raw"] = "not-json"
    assert run(redis_client.get_json("raw")) == "not-json"


def test_incr_sets_expiry_only_when_counter_created(fake_redis, run):
    # Regression test: incr() used to refresh the TTL on every call,
    # so a steadily used key would never expire.
    assert run(redis_client.incr("counter", ttl_seconds=60)) == 1
    assert run(redis_client.incr("counter", ttl_seconds=60)) == 2
    assert run(redis_client.incr("counter", ttl_seconds=60)) == 3
    assert fake_redis.expire_calls == [("counter", 60)]


# ---------- semantic cache behaviour ----------

def test_cache_miss_on_empty_cache(fake_redis, run, monkeypatch):
    monkeypatch.setattr(semantic_cache, "get_embedding", _fake_embedding_factory())
    assert run(semantic_cache.get_cached_response("hello there", tenant_id="acme", model="gpt-4")) is None


def test_cache_store_then_similar_prompt_hits(fake_redis, run, monkeypatch):
    monkeypatch.setattr(semantic_cache, "get_embedding", _fake_embedding_factory())
    response = {"id": "chatcmpl-1", "choices": [{"message": {"content": "Hi!"}}]}
    run(semantic_cache.set_cached_response("hello world", response, tenant_id="acme", model="gpt-4"))
    # A different prompt with the same embedding direction must hit.
    assert run(semantic_cache.get_cached_response("hello again", tenant_id="acme", model="gpt-4")) == response


def test_cache_unrelated_prompt_misses(fake_redis, run, monkeypatch):
    monkeypatch.setattr(semantic_cache, "get_embedding", _fake_embedding_factory())
    run(semantic_cache.set_cached_response("hello world", {"id": "x"}, tenant_id="acme", model="gpt-4"))
    # Orthogonal embedding -> similarity 0 < threshold -> miss.
    assert run(semantic_cache.get_cached_response("goodbye world", tenant_id="acme", model="gpt-4")) is None


def test_cache_lookup_survives_embedding_failure(fake_redis, run, monkeypatch):
    async def broken_embedding(text: str):
        raise RuntimeError("embedding API down")

    monkeypatch.setattr(semantic_cache, "get_embedding", broken_embedding)
    assert run(semantic_cache.get_cached_response("hello", tenant_id="acme", model="gpt-4")) is None


def test_cache_store_survives_embedding_failure(fake_redis, run, monkeypatch):
    async def broken_embedding(text: str):
        raise RuntimeError("embedding API down")

    monkeypatch.setattr(semantic_cache, "get_embedding", broken_embedding)
    # Must not raise, and must not store anything.
    run(semantic_cache.set_cached_response("hello", {"id": "x"}, tenant_id="acme", model="gpt-4"))
    assert fake_redis.data == {}


# ---------- cache scoping: tenant + model ----------

def test_cache_entry_for_another_model_does_not_hit(fake_redis, run, monkeypatch):
    # A response cached from the cheaper fallback model must not be
    # served to a request that asked for the primary model, even when
    # the prompt matches.
    monkeypatch.setattr(semantic_cache, "get_embedding", _fake_embedding_factory())
    run(
        semantic_cache.set_cached_response(
            "hello world", {"id": "fallback"}, tenant_id="acme", model="gpt-3.5-turbo"
        )
    )
    assert (
        run(
            semantic_cache.get_cached_response(
                "hello again", tenant_id="acme", model="gpt-4"
            )
        )
        is None
    )
    # The same entry still hits a request for the model that produced it.
    assert run(
        semantic_cache.get_cached_response(
            "hello again", tenant_id="acme", model="gpt-3.5-turbo"
        )
    ) == {"id": "fallback"}


def test_cache_entry_for_another_tenant_does_not_hit(fake_redis, run, monkeypatch):
    monkeypatch.setattr(semantic_cache, "get_embedding", _fake_embedding_factory())
    run(
        semantic_cache.set_cached_response(
            "hello world", {"id": "acme-answer"}, tenant_id="acme", model="gpt-4"
        )
    )
    assert (
        run(
            semantic_cache.get_cached_response(
                "hello again", tenant_id="globex", model="gpt-4"
            )
        )
        is None
    )


def test_cache_returns_the_entry_for_the_requested_model(fake_redis, run, monkeypatch):
    monkeypatch.setattr(semantic_cache, "get_embedding", _fake_embedding_factory())
    run(
        semantic_cache.set_cached_response(
            "hello world", {"id": "cheap"}, tenant_id="acme", model="gpt-3.5-turbo"
        )
    )
    run(
        semantic_cache.set_cached_response(
            "hello world", {"id": "primary"}, tenant_id="acme", model="gpt-4"
        )
    )
    assert run(
        semantic_cache.get_cached_response("hello again", tenant_id="acme", model="gpt-4")
    ) == {"id": "primary"}


def test_unscoped_legacy_entry_never_hits(fake_redis, run, monkeypatch):
    # Entries written before tenant/model scoping carry neither field.
    # They must not be served to anyone; they age out with the index TTL.
    import json

    monkeypatch.setattr(semantic_cache, "get_embedding", _fake_embedding_factory())
    fake_redis.data[semantic_cache.SEMANTIC_INDEX_KEY] = json.dumps(
        [{"response_id": "legacy-1", "embedding": [1.0, 0.0]}]
    )
    fake_redis.data[f"{semantic_cache.SEMANTIC_PREFIX}resp:legacy-1"] = json.dumps(
        {"id": "legacy"}
    )
    assert (
        run(
            semantic_cache.get_cached_response(
                "hello again", tenant_id="acme", model="gpt-4"
            )
        )
        is None
    )


# ---------- cache failures degrade, never break the request ----------


class _BrokenRedis:
    """Redis stand-in whose every operation fails, as in an outage."""

    async def get(self, key):
        raise ConnectionError("redis down")

    async def set(self, key, value, ex=None, **kwargs):
        raise ConnectionError("redis down")


def test_cache_lookup_survives_redis_failure(run, monkeypatch):
    # A cache outage is a miss, not an error: the provider can still
    # answer, so the lookup must not raise into the proxy.
    monkeypatch.setattr(semantic_cache, "get_embedding", _fake_embedding_factory())

    async def broken_get_redis():
        return _BrokenRedis()

    monkeypatch.setattr(semantic_cache, "get_redis", broken_get_redis)
    assert (
        run(semantic_cache.get_cached_response("hello", tenant_id="acme", model="gpt-4"))
        is None
    )


def test_cache_lookup_survives_response_fetch_failure(fake_redis, run, monkeypatch):
    # The index read succeeds and matches, but fetching the stored
    # response fails: still a miss, so the proxy falls through to the
    # provider instead of returning an error.
    monkeypatch.setattr(semantic_cache, "get_embedding", _fake_embedding_factory())
    run(
        semantic_cache.set_cached_response(
            "hello world", {"id": "x"}, tenant_id="acme", model="gpt-4"
        )
    )

    async def broken_get_json(key):
        raise ConnectionError("redis down")

    monkeypatch.setattr(semantic_cache, "get_json", broken_get_json)
    assert (
        run(
            semantic_cache.get_cached_response(
                "hello again", tenant_id="acme", model="gpt-4"
            )
        )
        is None
    )


def test_cache_store_survives_redis_failure(run, monkeypatch):
    # The store runs after the provider has answered; a Redis failure
    # there must not turn that successful response into an error.
    monkeypatch.setattr(semantic_cache, "get_embedding", _fake_embedding_factory())

    async def broken_set_json(key, value, ttl_seconds=3600):
        raise ConnectionError("redis down")

    monkeypatch.setattr(semantic_cache, "set_json", broken_set_json)
    # Must not raise.
    run(
        semantic_cache.set_cached_response(
            "hello", {"id": "x"}, tenant_id="acme", model="gpt-4"
        )
    )


def test_cache_lookup_survives_malformed_index(fake_redis, run, monkeypatch):
    # A corrupted index (not a list, entries that are not objects, an
    # embedding that is not numbers) reads as an empty cache instead
    # of breaking every lookup until the index TTL expires.
    import json

    monkeypatch.setattr(semantic_cache, "get_embedding", _fake_embedding_factory())
    for raw in (
        json.dumps({"not": "a list"}),
        json.dumps(["not-an-entry", 42, None]),
        json.dumps(
            [
                {
                    "response_id": "bad-1",
                    "embedding": ["not", "numbers"],
                    "tenant_id": "acme",
                    "model": "gpt-4",
                }
            ]
        ),
    ):
        fake_redis.data[semantic_cache.SEMANTIC_INDEX_KEY] = raw
        assert (
            run(
                semantic_cache.get_cached_response(
                    "hello again", tenant_id="acme", model="gpt-4"
                )
            )
            is None
        )
