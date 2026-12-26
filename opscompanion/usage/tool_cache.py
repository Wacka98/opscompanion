"""Tool-result cache in Redis (switch TOOL_CACHE, off by default).

The data tools only read the shared Olist database, so the same call with the
same arguments returns the same text. With the switch on, a result is kept in
Redis for TOOL_CACHE_TTL_SECONDS (default 3600) and reused by any account.
What it saves is SQL time per call (latency), not model tokens: the model sees
exactly the same text either way.

Never cached: memory tools (per tenant), error results, and any database other
than the default Olist file (for example data a user uploaded). The key holds
the tool name, its arguments, the switches that change a tool's output and the
database file's size and modification time, so rebuilding the database starts afresh. If Redis can't be reached the
tool simply runs (fail open).

Hits, misses and the time saved are counted in Redis; a hit is traced as its
own TOOL span (cache.hit = true) so traces still show every call.
  uv run python -m opscompanion.usage.tool_cache        # print the counters
"""
import hashlib
import json
import logging
import os
import time

import redis
from opentelemetry import trace

from opscompanion.storage import db
from opscompanion.usage import limits
from opscompanion.settings import enabled
from opscompanion.tools.tool_registry import DATA_TOOLS

log = logging.getLogger(__name__)
tracer = trace.get_tracer("opscompanion.tool_cache")
VERSION = 1  # bump when a tool's output format changes
RESULT_SWITCHES = ("REGIONAL_SHARE", "REORDER_BEST_SELLERS")   # switches that change what a data tool returns


def _ttl() -> int:
    try:
        return max(1, int(os.getenv("TOOL_CACHE_TTL_SECONDS", "3600")))
    except ValueError:
        return 3600


def _db_fingerprint() -> str | None:
    """The default database file's size and mtime, or None if another database is in use."""
    if db._engine() is not db._default_engine:
        return None
    try:
        st = os.stat(db.DEFAULT_DB_PATH)
    except OSError:
        return None
    return f"{st.st_size}:{st.st_mtime_ns}"


def key_for(name: str, args: dict) -> str | None:
    """The cache key for this call, or None if it must not be cached."""
    if not enabled("TOOL_CACHE") or name not in DATA_TOOLS:
        return None
    fingerprint = _db_fingerprint()
    if fingerprint is None:
        return None
    switches = {s: enabled(s) for s in RESULT_SWITCHES}
    blob = json.dumps([VERSION, name, args, fingerprint, switches], sort_keys=True, default=str)
    return f"{limits.PREFIX}:toolcache:{hashlib.sha256(blob.encode()).hexdigest()}"


def _stats_key() -> str:
    return f"{limits.PREFIX}:toolcache:stats"


def call(name: str, args: dict, run):
    """run() through the cache: a stored result if there is one, otherwise run it
    and store a successful result."""
    key = key_for(name, args)
    if key is None:
        return run()
    try:
        r = limits.connect()
        hit = r.get(key)
    except redis.RedisError as e:
        log.warning("tool cache unavailable (%s): running %s", type(e).__name__, name)
        return run()
    if hit is not None:
        entry = json.loads(hit)
        with tracer.start_as_current_span(name, attributes={
                "openinference.span.kind": "TOOL", "tool.name": name,
                "input.value": json.dumps(args, default=str), "output.value": entry["output"],
                "cache.hit": True, "cache.saved_ms": entry["ms"]}):
            pass
        try:
            r.pipeline().hincrby(_stats_key(), "hits", 1) \
                .hincrbyfloat(_stats_key(), "saved_ms", entry["ms"]).execute()
        except redis.RedisError:
            pass
        return entry["output"]

    start = time.perf_counter()
    output = run()
    ms = round((time.perf_counter() - start) * 1000, 1)
    text = output if isinstance(output, str) else None
    try:
        pipe = r.pipeline().hincrby(_stats_key(), "misses", 1)
        if text is not None and not _is_error(text):
            pipe.set(key, json.dumps({"output": text, "ms": ms}), ex=_ttl())
        pipe.execute()
    except redis.RedisError as e:
        log.warning("tool result not cached (%s)", type(e).__name__)
    return output


def _is_error(text: str) -> bool:
    try:
        return isinstance(json.loads(text), dict) and "error" in json.loads(text)
    except ValueError:
        return False


def stats() -> dict:
    """Counters since they were last cleared: hits, misses, hit rate, seconds saved."""
    raw = limits.connect().hgetall(_stats_key())
    hits, misses = int(raw.get("hits", 0)), int(raw.get("misses", 0))
    return {"hits": hits, "misses": misses,
            "hit_rate": round(hits / (hits + misses), 3) if hits + misses else 0.0,
            "saved_seconds": round(float(raw.get("saved_ms", 0)) / 1000, 1)}


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()   # REDIS_URL with its password
    print(json.dumps(stats(), indent=2))
