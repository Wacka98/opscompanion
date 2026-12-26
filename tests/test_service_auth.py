"""Redis, Qdrant and Phoenix need credentials (docker compose sets them from .env).

The first two tests need no service. The others run where credentials are configured
(REDIS_URL with a password, QDRANT_API_KEY, PHOENIX_API_KEY) and check that the services
refuse a client without them; CI has no credentials (and no Phoenix), so they are skipped
there."""
import os
import uuid
from urllib.parse import urlsplit

import httpx
import pytest
import redis
from qdrant_client.http.exceptions import UnexpectedResponse

from opscompanion.memory import memory_store

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
REDIS_PASSWORD = urlsplit(REDIS_URL).password
QDRANT_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))

needs_redis_auth = pytest.mark.skipif(not REDIS_PASSWORD, reason="REDIS_URL has no password here")
needs_qdrant_key = pytest.mark.skipif(not QDRANT_KEY, reason="QDRANT_API_KEY is not set here")
PHOENIX_KEY = os.getenv("PHOENIX_API_KEY")
needs_phoenix_key = pytest.mark.skipif(not PHOENIX_KEY, reason="PHOENIX_API_KEY is not set here")


class _Recorder:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def test_qdrant_client_gets_the_key_over_plain_http(monkeypatch):
    monkeypatch.setattr(memory_store, "QdrantClient", _Recorder)
    monkeypatch.setenv("QDRANT_API_KEY", "k-123")
    kw = memory_store.client_from_env("qdrant", 6333).kwargs
    # Without https=False the client switches to HTTPS as soon as it has a key.
    assert kw["api_key"] == "k-123" and kw["https"] is False
    assert (kw["host"], kw["port"]) == ("qdrant", 6333)


def test_qdrant_client_without_key(monkeypatch):
    monkeypatch.setattr(memory_store, "QdrantClient", _Recorder)
    monkeypatch.setenv("QDRANT_API_KEY", "")
    assert memory_store.client_from_env("localhost", 6333).kwargs["api_key"] is None


def _redis(url=REDIS_URL):
    return redis.Redis.from_url(url, socket_connect_timeout=2, socket_timeout=2)


def _anonymous_url():
    u = urlsplit(REDIS_URL)
    return f"{u.scheme}://{u.hostname}:{u.port or 6379}{u.path}"


def test_redis_url_carries_the_password_redis_wants():
    """Without this, a REDIS_URL that lacks the password would only skip the Redis tests."""
    try:
        _redis().ping()
    except (redis.AuthenticationError, redis.exceptions.AuthenticationWrongNumberOfArgsError):
        pytest.fail("Redis wants a password: put it in REDIS_URL (redis://oc:<password>@...)")
    except redis.ResponseError as e:
        if "NOAUTH" in str(e) or "WRONGPASS" in str(e):
            pytest.fail("Redis wants a password: put it in REDIS_URL (redis://oc:<password>@...)")
        raise
    except redis.RedisError:
        pytest.skip("Redis is not reachable at REDIS_URL")


@needs_redis_auth
def test_redis_refuses_a_client_without_password():
    with pytest.raises((redis.AuthenticationError, redis.ResponseError)):
        _redis(_anonymous_url()).ping()


@needs_redis_auth
def test_redis_app_user_reaches_only_its_own_keys():
    from opscompanion.usage import limits
    client = _redis()
    own = f"{limits.PREFIX}:authtest:{uuid.uuid4().hex[:10]}"
    try:
        assert client.set(own, "1", ex=60)
    finally:
        client.delete(own)
    with pytest.raises(redis.exceptions.NoPermissionError):
        client.set(f"elsewhere:{uuid.uuid4().hex[:10]}", "1")


@needs_redis_auth
def test_redis_app_user_cannot_run_admin_commands():
    client = _redis()
    for command in (("FLUSHALL",), ("KEYS", "*"), ("CONFIG", "GET", "requirepass")):
        with pytest.raises(redis.exceptions.NoPermissionError):
            client.execute_command(*command)


@needs_qdrant_key
def test_qdrant_refuses_a_client_without_key():
    from qdrant_client import QdrantClient
    with pytest.raises(UnexpectedResponse) as e:
        QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=5).get_collections()
    assert e.value.status_code == 401


@needs_qdrant_key
def test_qdrant_accepts_the_configured_key():
    assert memory_store.client_from_env(QDRANT_HOST, QDRANT_PORT).get_collections() is not None


def _phoenix_projects(headers):
    from opscompanion.telemetry import feedback
    try:
        return httpx.get(f"{feedback.phoenix_base_url()}/v1/projects", headers=headers, timeout=5)
    except httpx.TransportError:
        pytest.skip("Phoenix is not reachable")


@needs_phoenix_key
def test_phoenix_refuses_a_client_without_key():
    assert _phoenix_projects({}).status_code == 401


@needs_phoenix_key
def test_phoenix_accepts_the_configured_key():
    from opscompanion.telemetry import feedback
    status = _phoenix_projects(feedback.auth_headers()).status_code
    assert status == 200, (f"Phoenix answered {status}: PHOENIX_API_KEY in .env must be the key "
                           "Phoenix started with (docker compose up -d phoenix after changing it)")
