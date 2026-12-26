"""Cost control in Redis: usage limits per account and sign-in rate limits.

Usage limits (per tenant, fixed windows): questions per minute and per day, and
model tokens per minute and per day. A question is admitted only if every limit
still has room; admitting it counts it. Tokens are counted after each model
call, from the call's reported usage, while a run is inside count_tokens().
The limits share one Groq organization budget, so they sit well below it.
If Redis can't be reached, questions are refused (fail closed: no unmetered
model spend).

Sign-in rate limits: failed sign-ins per client IP and per typed user ID, on
top of the Postgres lockout in accounts.py. Keys are the typed user ID whether
or not the account exists, so the limit says nothing about which accounts do.
If Redis can't be reached, sign-in is allowed (fail open: the Postgres lockout
still applies).

A circuit breaker sits in front of Redis (REDIS_BREAKER_COOLDOWN, default 30 s;
0 turns it off). After a timeout or connection error, every Redis call fails at
once for the cooldown with RedisSkipped, a redis.ConnectionError, so each caller
returns its usual fail-closed or fail-open result without the 2 s wait of a hung
Redis. After the cooldown a PING (0.5 s) decides whether Redis is back.

Every limit is read from the environment at call time; 0 means no limit.
"""
import contextlib
import logging
import os
import time
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone

import redis
from redis.backoff import NoBackoff
from redis.retry import Retry
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tracers.context import register_configure_hook

from opscompanion.auth.accounts import normalize_user_id
from opscompanion.llm.circuit_breaker import CircuitBreaker

log = logging.getLogger(__name__)

PREFIX = os.getenv("REDIS_KEY_PREFIX", "oc")
PAUSED = ("Usage limits can't be checked right now, so new questions are paused. "
          "Please try again in a moment.")

_client = None


class RedisSkipped(redis.ConnectionError):
    """Raised instead of calling Redis while its circuit breaker is open."""


def _probe() -> bool:
    """Half-open check: Redis answers a PING within 0.5 s."""
    try:
        return bool(redis.Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379/0"),
                                         socket_connect_timeout=0.5, socket_timeout=0.5,
                                         retry=Retry(NoBackoff(), 0)).ping())
    except redis.RedisError:
        return False


def _breaker_cooldown() -> float:
    try:
        return float(os.getenv("REDIS_BREAKER_COOLDOWN", "30"))
    except ValueError:
        return 30.0


_breaker = CircuitBreaker(failures=1, cooldown=max(_breaker_cooldown(), 0.0),
                          probe=_probe, label="redis")


class _Guarded:
    """Mixed into the pool's connection class: every command, Lua script and
    pipeline passes through the breaker, so no caller changes."""

    def send_packed_command(self, *args, **kwargs):
        if not _breaker.allow_primary():
            raise RedisSkipped(f"Redis skipped: circuit open for up to {_breaker.cooldown:g} s")
        try:
            return super().send_packed_command(*args, **kwargs)
        except (redis.ConnectionError, redis.TimeoutError) as e:
            if not isinstance(e, RedisSkipped):
                _breaker.record_failure()
            raise

    def read_response(self, *args, **kwargs):
        try:
            response = super().read_response(*args, **kwargs)
        except (redis.ConnectionError, redis.TimeoutError):
            _breaker.record_failure()
            raise
        _breaker.record_success()
        return response


def guard(client: redis.Redis) -> redis.Redis:
    """Put the breaker in front of a client's connections (before its first command)."""
    pool = client.connection_pool
    if not issubclass(pool.connection_class, _Guarded):
        pool.connection_class = type(f"Guarded{pool.connection_class.__name__}",
                                     (_Guarded, pool.connection_class), {})
    return client


def connect() -> redis.Redis:
    """The Redis client (one per process). Tests replace this seam. No retries: if
    Redis is down, a question is refused (or a sign-in allowed) at once, not after
    seconds of backoff; a hung Redis costs one 2 s timeout, then the breaker
    skips it."""
    global _client
    if _client is None:
        _client = redis.Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379/0"),
                                       socket_connect_timeout=2, socket_timeout=2,
                                       retry=Retry(NoBackoff(), 0), decode_responses=True)
        if _breaker_cooldown() > 0:
            guard(_client)
    return _client


def _limit(name: str, default: int) -> int:
    try:
        return max(0, int(os.getenv(name, default)))
    except ValueError:
        return default


def _wait_text(seconds: int) -> str:
    seconds = max(1, int(seconds))
    if seconds < 60:
        return f"{seconds} s"
    h, m = divmod((seconds + 59) // 60, 60)
    return f"{h} h {m} min" if h else f"{m} min"


# ---------- usage limits ----------
@dataclass(frozen=True)
class Admission:
    allowed: bool
    message: str = ""
    retry_after: int = 0  # seconds; 0 when allowed or unknown


# Checks every limit and counts the question only if all have room.
# Returns 0 when admitted, otherwise the number (1-4) of the first full limit.
_ADMIT = """
local function full(key, limit)
  limit = tonumber(limit)
  return limit > 0 and tonumber(redis.call('GET', key) or '0') >= limit
end
if full(KEYS[4], ARGV[4]) then return 4 end
if full(KEYS[2], ARGV[2]) then return 2 end
if full(KEYS[3], ARGV[3]) then return 3 end
if full(KEYS[1], ARGV[1]) then return 1 end
redis.call('INCR', KEYS[1]); redis.call('EXPIRE', KEYS[1], ARGV[5])
redis.call('INCR', KEYS[2]); redis.call('EXPIRE', KEYS[2], ARGV[6])
return 0
"""


def _usage_keys(tenant_id: str, now: float) -> tuple[list[str], int, int]:
    """Keys for this minute's and today's (UTC) counters, and seconds left in each."""
    minute = int(now // 60)
    day = datetime.fromtimestamp(now, timezone.utc).strftime("%Y%m%d")
    base = f"{PREFIX}:usage:{tenant_id}"
    keys = [f"{base}:q:m:{minute}", f"{base}:q:d:{day}",
            f"{base}:t:m:{minute}", f"{base}:t:d:{day}"]
    to_minute_end = 60 - int(now % 60)
    to_day_end = 86400 - int(now % 86400)
    return keys, to_minute_end, to_day_end


def admit_question(tenant_id: str, now: float | None = None) -> Admission:
    """Admit and count one question for this tenant, or say which limit is full."""
    now = time.time() if now is None else now
    limits = [_limit("USAGE_QUESTIONS_PER_MINUTE", 1), _limit("USAGE_QUESTIONS_PER_DAY", 15),
              _limit("USAGE_TOKENS_PER_MINUTE", 4000), _limit("USAGE_TOKENS_PER_DAY", 30000)]
    keys, to_minute_end, to_day_end = _usage_keys(str(tenant_id), now)
    try:
        full = int(connect().eval(_ADMIT, 4, *keys, *limits, 120, 2 * 86400))
    except redis.RedisError as e:
        log.warning("usage limits unavailable (%s): question refused", type(e).__name__)
        return Admission(False, PAUSED)
    if full == 0:
        return Admission(True)
    q_min, q_day, t_min, t_day = limits
    if full == 1:
        msg = f"You've reached the limit of {q_min} question{'s' * (q_min != 1)} per minute."
        wait = to_minute_end
    elif full == 2:
        msg = f"You've used today's {q_day} questions. The limit resets at 00:00 UTC."
        wait = to_day_end
    elif full == 3:
        msg = f"You've used this minute's budget of {t_min:,} model tokens."
        wait = to_minute_end
    else:
        msg = f"You've used today's budget of {t_day:,} model tokens. It resets at 00:00 UTC."
        wait = to_day_end
    return Admission(False, f"{msg} Try again in {_wait_text(wait)}.", wait)


def add_tokens(tenant_id: str, n: int, now: float | None = None, per_minute: bool = True) -> None:
    """Count n model tokens against this tenant's minute and day budgets (the day budget
    only with per_minute=False, as for background summaries, which nobody waits for).
    Errors are logged, not raised: questions already fail closed without Redis."""
    if n <= 0:
        return
    now = time.time() if now is None else now
    keys, _, _ = _usage_keys(str(tenant_id), now)
    try:
        pipe = connect().pipeline()
        if per_minute:
            pipe.incrby(keys[2], n).expire(keys[2], 120)
        pipe.incrby(keys[3], n).expire(keys[3], 2 * 86400)
        pipe.execute()
    except redis.RedisError as e:
        log.warning("token count for a tenant not stored (%s)", type(e).__name__)


def usage(tenant_id: str, now: float | None = None) -> dict:
    """Current counters (questions and tokens, this minute and today)."""
    now = time.time() if now is None else now
    keys, _, _ = _usage_keys(str(tenant_id), now)
    values = connect().mget(keys)
    return dict(zip(["questions_minute", "questions_day", "tokens_minute", "tokens_day"],
                    (int(v or 0) for v in values)))


def tokens_of(response) -> int:
    """Total tokens a model call reported (LangChain LLMResult)."""
    total = 0
    for generations in getattr(response, "generations", None) or []:
        for g in generations:
            usage_md = getattr(getattr(g, "message", None), "usage_metadata", None) or {}
            total += int(usage_md.get("total_tokens") or 0)
    if not total:
        usage_md = (getattr(response, "llm_output", None) or {}).get("token_usage") or {}
        total = int(usage_md.get("total_tokens") or 0)
    return total


class TokenCounter(BaseCallbackHandler):
    """Adds each model call's tokens to a tenant's budgets."""

    def __init__(self, tenant_id: str, per_minute: bool = True):
        self.tenant_id = str(tenant_id)
        self.per_minute = per_minute

    def on_llm_end(self, response, **kwargs) -> None:
        add_tokens(self.tenant_id, tokens_of(response), per_minute=self.per_minute)


# Every LangChain run started inside count_tokens() gets the counter as a callback,
# including model calls made in LangGraph's worker threads (the context is copied).
_counter: ContextVar[TokenCounter | None] = ContextVar("oc_token_counter", default=None)
register_configure_hook(_counter, inheritable=True)


@contextlib.contextmanager
def count_tokens(tenant_id, per_minute: bool = True):
    """Count the tokens of every model call made inside this block for tenant_id
    (against the day budget only with per_minute=False). No tenant: nothing is counted."""
    token = _counter.set(TokenCounter(tenant_id, per_minute) if tenant_id else None)
    try:
        yield
    finally:
        _counter.reset(token)


# ---------- sign-in rate limits ----------
def _login_keys(ip: str | None, user_id: str) -> list[tuple[str, int, int]]:
    """(key, max failures, window seconds) for each limit that applies."""
    keys = [(f"{PREFIX}:login:user:{normalize_user_id(user_id)}",
             _limit("LOGIN_USER_MAX_FAILURES", 10), 60 * _limit("LOGIN_USER_WINDOW_MINUTES", 60))]
    if ip:  # None for localhost
        keys.append((f"{PREFIX}:login:ip:{ip}",
                     _limit("LOGIN_IP_MAX_FAILURES", 20), 60 * _limit("LOGIN_IP_WINDOW_MINUTES", 15)))
    return [k for k in keys if k[1] > 0 and k[2] > 0]


def login_wait(ip: str | None, user_id: str) -> int:
    """Seconds this client must wait before another sign-in attempt (0: go ahead)."""
    try:
        r, wait = connect(), 0
        for key, max_failures, _ in _login_keys(ip, user_id):
            if int(r.get(key) or 0) >= max_failures:
                wait = max(wait, int(r.ttl(key)), 1)
        return wait
    except redis.RedisError as e:
        log.warning("sign-in rate limit unavailable (%s): allowed", type(e).__name__)
        return 0


def login_failed(ip: str | None, user_id: str) -> int:
    """Count a failed sign-in; returns the wait it now causes (0: none)."""
    try:
        r = connect()
        for key, _, window in _login_keys(ip, user_id):
            if r.incr(key) == 1:
                r.expire(key, window)  # the window starts at the first failure
    except redis.RedisError as e:
        log.warning("failed sign-in not counted (%s)", type(e).__name__)
        return 0
    return login_wait(ip, user_id)


def login_succeeded(user_id: str) -> None:
    """A correct password clears that user ID's failures (not the IP's)."""
    try:
        connect().delete(f"{PREFIX}:login:user:{normalize_user_id(user_id)}")
    except redis.RedisError:
        pass
