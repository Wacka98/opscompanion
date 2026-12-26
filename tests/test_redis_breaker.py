"""Circuit breaker in front of Redis (opscompanion/usage/limits.py): a hung Redis costs
one timeout, then calls are skipped at once and every caller keeps its usual
fail-closed or fail-open result. Uses a real socket that accepts connections but
never answers, and the real Redis (REDIS_URL) where one is needed."""
import os
import socket
import time
import uuid

import pytest
import redis
from redis.backoff import NoBackoff
from redis.retry import Retry

from opscompanion.usage import limits
from opscompanion.auth import sessions
from opscompanion.llm.circuit_breaker import CLOSED, OPEN, CircuitBreaker

URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _client(**kw):
    return limits.guard(redis.Redis(socket_connect_timeout=0.3, socket_timeout=0.3,
                                    retry=Retry(NoBackoff(), 0), decode_responses=True, **kw))


@pytest.fixture
def breaker(monkeypatch):
    state = {"probe": False, "clock": _Clock()}
    b = CircuitBreaker(failures=1, cooldown=30, clock=state["clock"],
                       probe=lambda: state["probe"], label="redis")
    monkeypatch.setattr(limits, "_breaker", b)
    state["breaker"] = b
    return state


@pytest.fixture
def hung(monkeypatch, breaker):
    """limits.connect() returns a guarded client pointed at a hung Redis."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(50)
    client = _client(host="127.0.0.1", port=sock.getsockname()[1])
    monkeypatch.setattr(limits, "connect", lambda: client)
    yield breaker
    sock.close()


def _timed(fn, *args):
    t = time.monotonic()
    out = fn(*args)
    return out, time.monotonic() - t


def test_first_call_waits_then_calls_are_skipped(hung):
    with pytest.raises(redis.TimeoutError):
        limits.connect().get("k")
    assert hung["breaker"].state == OPEN
    t = time.monotonic()
    with pytest.raises(limits.RedisSkipped):
        limits.connect().get("k")
    assert time.monotonic() - t < 0.05


def test_callers_keep_their_outcomes_without_waiting(hung):
    assert limits.admit_question("tenant-1").message == limits.PAUSED   # fail closed, opens it
    admission, took = _timed(limits.admit_question, "tenant-1")
    assert not admission.allowed and admission.message == limits.PAUSED and took < 0.05
    wait, took = _timed(limits.login_wait, "10.0.0.1", "alice")
    assert wait == 0 and took < 0.05                                       # fail open
    code, took = _timed(sessions.redeem, "some-code")
    assert code is None and took < 0.05                                    # fail closed
    limits.add_tokens("tenant-1", 500)                                     # logged, not raised


def test_pipelines_and_scripts_are_guarded_too(hung):
    hung["breaker"].record_failure()
    pipe = limits.connect().pipeline()
    pipe.incrby("k", 1)
    with pytest.raises(limits.RedisSkipped):
        pipe.execute()
    with pytest.raises(limits.RedisSkipped):
        limits.connect().eval("return 1", 0)


def test_still_hung_after_cooldown_stays_open(hung):
    hung["breaker"].record_failure()
    hung["clock"].t += 30
    with pytest.raises(limits.RedisSkipped):
        limits.connect().get("k")                       # PING check failed: no 0.3 s wait
    assert hung["breaker"].state == OPEN


def test_disabled_with_zero_cooldown(monkeypatch):
    monkeypatch.setattr(limits, "_client", None)
    monkeypatch.setenv("REDIS_BREAKER_COOLDOWN", "0")
    plain = limits.connect()
    assert not issubclass(plain.connection_pool.connection_class, limits._Guarded)
    monkeypatch.setattr(limits, "_client", None)
    monkeypatch.delenv("REDIS_BREAKER_COOLDOWN")
    assert issubclass(limits.connect().connection_pool.connection_class, limits._Guarded)


# ---------- with the real Redis ----------
def _redis_up() -> bool:
    try:
        return redis.Redis.from_url(URL, socket_connect_timeout=1).ping()
    except redis.RedisError:
        return False


real = pytest.mark.skipif(not _redis_up() and os.getenv("REQUIRE_REDIS") != "1",
                          reason="needs Redis at REDIS_URL")


@real
def test_redis_back_after_cooldown_closes_it(breaker):
    client = limits.guard(redis.Redis.from_url(URL, socket_connect_timeout=1, socket_timeout=1,
                                               retry=Retry(NoBackoff(), 0)))
    breaker["breaker"].record_failure()
    with pytest.raises(limits.RedisSkipped):
        client.ping()
    breaker["clock"].t += 30
    breaker["probe"] = True
    assert client.ping() is True and breaker["breaker"].state == CLOSED


@real
def test_command_errors_do_not_open_it(breaker):
    client = limits.guard(redis.Redis.from_url(URL, retry=Retry(NoBackoff(), 0)))
    key = f"test-{uuid.uuid4().hex[:10]}:breaker:wrongtype"   # test-* : allowed for the tests by the Redis ACL
    client.set(key, "text", ex=60)
    with pytest.raises(redis.ResponseError):
        client.lpush(key, "x")                         # WRONGTYPE: Redis is fine
    assert breaker["breaker"].state == CLOSED
    client.delete(key)
