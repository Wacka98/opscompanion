"""Tool-result cache (TOOL_CACHE, off by default) against a real Redis.

Each test uses its own key prefix. Skipped without Redis, unless REQUIRE_REDIS=1 (CI).
"""
import json
import os
import time
import uuid

import pytest
import redis
from redis.backoff import NoBackoff
from redis.retry import Retry
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from opscompanion.storage import db
from opscompanion.usage import limits, tool_cache

URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")


def _reachable() -> bool:
    try:
        return redis.Redis.from_url(URL, socket_connect_timeout=2).ping()
    except redis.RedisError:
        return False


if not _reachable():
    if os.getenv("REQUIRE_REDIS") == "1":
        raise RuntimeError("REQUIRE_REDIS=1 but Redis is not reachable at REDIS_URL")
    pytestmark = pytest.mark.skip(reason="needs Redis (REDIS_URL)")


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    """Own key prefix, cache on, and a stand-in default database file."""
    if not _reachable():
        yield None
        return
    client = redis.Redis.from_url(URL, decode_responses=True)
    prefix = f"test-{uuid.uuid4().hex[:10]}"
    monkeypatch.setattr(limits, "PREFIX", prefix)
    monkeypatch.setattr(limits, "connect", lambda: client)
    monkeypatch.setenv("TOOL_CACHE", "1")
    monkeypatch.delenv("TOOL_CACHE_TTL_SECONDS", raising=False)
    fake_db = tmp_path / "olist.db"
    fake_db.write_bytes(b"x" * 100)
    monkeypatch.setattr(db, "DEFAULT_DB_PATH", str(fake_db))
    yield client
    for key in client.scan_iter(f"{prefix}:*"):
        client.delete(key)


class Counter:
    def __init__(self, output='[{"category": "brinquedos", "risk": "high"}]', delay=0.0):
        self.n, self.output, self.delay = 0, output, delay

    def __call__(self):
        self.n += 1
        time.sleep(self.delay)
        return self.output


ARGS = {"category": "brinquedos", "days_lookback": 3650}


def test_off_by_default(monkeypatch, isolated):
    monkeypatch.delenv("TOOL_CACHE")
    run = Counter()
    for _ in range(3):
        tool_cache.call("check_stock_risk", ARGS, run)
    assert run.n == 3 and not list(isolated.scan_iter(f"{limits.PREFIX}:*"))


def test_identical_call_is_served_from_the_cache():
    run = Counter(delay=0.05)
    first = tool_cache.call("check_stock_risk", ARGS, run)
    again = tool_cache.call("check_stock_risk", dict(reversed(list(ARGS.items()))), run)
    assert run.n == 1 and again == first  # argument order doesn't matter
    s = tool_cache.stats()
    assert (s["hits"], s["misses"], s["hit_rate"]) == (1, 1, 0.5) and s["saved_seconds"] >= 0.04


def test_other_arguments_or_tools_miss():
    run = Counter()
    tool_cache.call("check_stock_risk", ARGS, run)
    tool_cache.call("check_stock_risk", {**ARGS, "category": "perfumaria"}, run)
    tool_cache.call("suggest_reorder", ARGS, run)
    assert run.n == 3


def test_a_switch_that_changes_the_result_misses(monkeypatch):
    run = Counter()
    monkeypatch.setenv("REGIONAL_SHARE", "0")
    tool_cache.call("get_regional_demand", {}, run)
    monkeypatch.setenv("REGIONAL_SHARE", "1")
    tool_cache.call("get_regional_demand", {}, run)
    tool_cache.call("get_regional_demand", {}, run)
    assert run.n == 2


def test_entries_expire(monkeypatch, isolated):
    monkeypatch.setenv("TOOL_CACHE_TTL_SECONDS", "120")
    tool_cache.call("check_stock_risk", ARGS, Counter())
    assert 0 < isolated.ttl(tool_cache.key_for("check_stock_risk", ARGS)) <= 120


@pytest.mark.parametrize("name", ["search_memory", "save_memory"])
def test_memory_tools_are_never_cached(name):
    run = Counter()
    tool_cache.call(name, {"query_text": "x"}, run)
    tool_cache.call(name, {"query_text": "x"}, run)
    assert run.n == 2 and tool_cache.key_for(name, {"query_text": "x"}) is None


def test_errors_are_not_cached():
    run = Counter(output=json.dumps({"error": "no such category"}))
    tool_cache.call("check_stock_risk", ARGS, run)
    tool_cache.call("check_stock_risk", ARGS, run)
    assert run.n == 2

    def boom():
        raise RuntimeError("database locked")

    with pytest.raises(RuntimeError):
        tool_cache.call("check_stock_risk", ARGS, boom)
    ok = Counter()
    tool_cache.call("check_stock_risk", ARGS, ok)
    assert ok.n == 1  # the exception left nothing behind


def test_other_databases_are_not_cached(tmp_path):
    """Data a user uploaded (another engine) is never cached or shared."""
    token = db.use_engine(db.make_engine(str(tmp_path / "uploaded.db")))
    try:
        run = Counter()
        tool_cache.call("check_stock_risk", ARGS, run)
        tool_cache.call("check_stock_risk", ARGS, run)
        assert run.n == 2
    finally:
        db._current.reset(token)


def test_a_rebuilt_database_starts_afresh():
    run = Counter()
    tool_cache.call("check_stock_risk", ARGS, run)
    with open(db.DEFAULT_DB_PATH, "ab") as f:
        f.write(b"more rows")
    tool_cache.call("check_stock_risk", ARGS, run)
    assert run.n == 2


def test_runs_the_tool_without_redis(monkeypatch):
    dead = redis.Redis(host="127.0.0.1", port=1, socket_connect_timeout=0.5, decode_responses=True,
                       retry=Retry(NoBackoff(), 0))
    monkeypatch.setattr(limits, "connect", lambda: dead)
    run = Counter()
    assert tool_cache.call("check_stock_risk", ARGS, run) == run.output
    tool_cache.call("check_stock_risk", ARGS, run)
    assert run.n == 2


# ---------- in the agent's tool node ----------
@pytest.fixture
def graph_with_fake_tool(monkeypatch):
    import opscompanion.graph as graph_module

    calls = []

    @tool
    def check_stock_risk(category: str = "", days_lookback: int = 3650) -> str:
        """Stand-in for check_stock_risk."""
        calls.append(category)
        return json.dumps([{"category": category, "risk": "high"}])

    monkeypatch.setitem(graph_module.TOOLS_BY_NAME, "check_stock_risk", check_stock_risk)
    exporter, provider = InMemorySpanExporter(), TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(tool_cache, "tracer", provider.get_tracer("test"))
    return graph_module, calls, exporter


def _state(*categories):
    return {"messages": [AIMessage(content="", tool_calls=[
        {"name": "check_stock_risk", "args": {"category": c}, "id": uuid.uuid4().hex,
         "type": "tool_call"} for c in categories])], "tool_refs": {}}


def test_tool_node_reuses_results_and_traces_the_hit(graph_with_fake_tool):
    graph_module, calls, exporter = graph_with_fake_tool
    first = graph_module.tool_node(_state("brinquedos"))
    second = graph_module.tool_node(_state("brinquedos", "perfumaria"))
    assert calls == ["brinquedos", "perfumaria"]
    # The model sees the same text either way (apart from the per-turn reference id).
    assert first["messages"][0].content == second["messages"][0].content
    (hit,) = exporter.get_finished_spans()
    assert hit.name == "check_stock_risk" and hit.attributes["cache.hit"] is True
    assert json.loads(hit.attributes["output.value"])[0]["category"] == "brinquedos"


def test_tool_node_without_the_switch_calls_every_time(graph_with_fake_tool, monkeypatch):
    graph_module, calls, exporter = graph_with_fake_tool
    monkeypatch.setenv("TOOL_CACHE", "0")
    graph_module.tool_node(_state("brinquedos"))
    graph_module.tool_node(_state("brinquedos"))
    assert calls == ["brinquedos", "brinquedos"] and not exporter.get_finished_spans()
