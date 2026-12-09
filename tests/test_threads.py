"""Conversations (threads) in Postgres: full history, owner checks, edit, delete, summary.

The app's real worker (ui/jobs.py _worker) drives the real graph with the
Postgres checkpointer; the model is scripted and the data tool is a stand-in,
so no LLM, Qdrant or Olist database is needed. Each test uses its own
throwaway schema. Needs DATABASE_URL (or TEST_DATABASE_URL); skipped without
one, unless REQUIRE_POSTGRES=1 (CI), where a missing database is a failure.
"""
import importlib
import json
import os
import queue
import sys
import threading
import types
import uuid

import psycopg
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

import opscompanion.graph as graph_module
import opscompanion.memory_store as memory_store
from opscompanion import threads
from opscompanion.memory_store import TenantRequired, current_tenant, tenant_scope, use_tenant

URL = os.getenv("TEST_DATABASE_URL") or os.getenv("DATABASE_URL")
TENANT_A, TENANT_B = str(uuid.uuid4()), str(uuid.uuid4())


def _reachable() -> bool:
    if not URL:
        return False
    try:
        psycopg.connect(URL, connect_timeout=3).close()
        return True
    except psycopg.Error:
        return False


if not _reachable():
    if os.getenv("REQUIRE_POSTGRES") == "1":
        raise RuntimeError("REQUIRE_POSTGRES=1 but Postgres is not reachable at DATABASE_URL")
    pytestmark = pytest.mark.skip(reason="needs Postgres (DATABASE_URL)")


# ---------- a scripted model and a stand-in data tool ----------
class _ScriptedLLM:
    """First call of a turn: check_stock_risk for the question's last word.
    Second call: an answer quoting the tool result. A question containing FAIL
    makes the second call raise (a turn that dies after its tool call).
    Records everything it is shown, per call."""

    def __init__(self, calls: list):
        self.calls = calls

    def invoke(self, messages):
        self.calls.append([str(m.content) for m in messages])
        i = max(n for n, m in enumerate(messages) if isinstance(m, HumanMessage))
        question, since = str(messages[i].content), messages[i + 1:]
        results = [m for m in since if isinstance(m, ToolMessage)]
        if not results:
            return AIMessage(content="", tool_calls=[{
                "name": "check_stock_risk", "args": {"category": question.split()[-1].strip("?")},
                "id": uuid.uuid4().hex, "type": "tool_call"}])
        if "FAIL" in question:
            raise RuntimeError("backend went away")
        return AIMessage(content=f"Answer to '{question}': {results[-1].content}")


STOP = {"event": None}  # set by a test: the tool presses Stop while it runs


@tool
def _fake_stock_risk(category: str = "") -> str:
    """Stand-in for check_stock_risk."""
    if STOP["event"] is not None:
        STOP["event"].set()
    return json.dumps([{"category": category, "risk": "high", "marker": f"RESULT-{category}"}])


@pytest.fixture
def worker(monkeypatch):
    """ui.jobs._worker, imported with a stub agent module (no tracing setup)."""
    monkeypatch.setitem(sys.modules, "agent", types.SimpleNamespace(RECURSION_LIMIT=15))
    monkeypatch.delitem(sys.modules, "ui.jobs", raising=False)
    return importlib.import_module("ui.jobs")._worker


@pytest.fixture
def store(monkeypatch):
    schema = f"test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute(f'CREATE SCHEMA "{schema}"')
    options = f"-c search_path={schema}"
    monkeypatch.setattr(threads, "connect", lambda: psycopg.connect(URL, options=options))
    threads.ensure_schema()
    saver = threads.make_checkpointer(URL, options=options)

    calls = []
    monkeypatch.setattr(graph_module, "build_llm", lambda thinking=False: _ScriptedLLM(calls))
    monkeypatch.setattr(graph_module, "BACKEND", "ollama")        # no Groq rate limiter
    monkeypatch.setattr(graph_module, "GUARDRAIL_REPAIR", False)
    monkeypatch.setattr(graph_module, "MEMORY_FIRST", False)      # no Qdrant needed
    monkeypatch.setattr(graph_module, "_retrieve_and_format_memories", lambda q: None)
    monkeypatch.setitem(graph_module.TOOLS_BY_NAME, "check_stock_risk", _fake_stock_risk)
    STOP["event"] = None

    s = threads.ThreadStore(graph_module.build_graph(checkpointer=saver))
    s.llm_calls = calls
    yield s
    saver.conn.close()
    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute(f'DROP SCHEMA "{schema}" CASCADE')


@pytest.fixture
def as_a():
    with tenant_scope(TENANT_A):
        yield


def _turn(store, worker, thread_id, question, cancel=None):
    """One turn the way the app runs it: fork from the head, only the new question in,
    the app's worker loop, and record_turn only if the turn completed."""
    config, parent, n = store.run_config(thread_id)
    config["recursion_limit"] = 15
    q = queue.Queue()
    worker(q, cancel or threading.Event(), store.graph,
           {"messages": [HumanMessage(question)], "thinking": False}, config, n + 1)
    events = []
    while not q.empty():
        events.append(q.get())
    kind, payload = events[-1]
    if kind == "done" and payload:
        store.record_turn(thread_id, parent, *payload, question=question, elapsed=1.5)
    return kind, payload


def _conversation(store, worker, *questions):
    t = store.create(questions[0])
    for qn in questions:
        assert _turn(store, worker, t.thread_id, qn)[0] == "done"
    return t.thread_id


def _questions(msgs):
    return [m.content for m in msgs if isinstance(m, HumanMessage)]


# ---------- titles ----------
def test_title_is_the_first_question_shortened():
    assert threads.title_from("  Which   categories\nare at risk? ") == "Which categories are at risk?"
    long = "Which sellers in SP have the worst delivery delays over the last ninety days, by category?"
    t = threads.title_from(long)
    assert t.endswith("…") and len(t) <= threads.TITLE_CHARS and long.startswith(t[:-1])


def test_store_needs_a_checkpointed_graph():
    with pytest.raises(ValueError):
        threads.ThreadStore(graph_module.build_graph())


# ---------- full history ----------
def test_full_history_is_kept_between_turns(store, worker, as_a):
    tid = _conversation(store, worker, "Stock risk for beleza_saude?", "And for moveis_decoracao?")
    msgs = store.messages(tid)
    kinds = [type(m).__name__ for m in msgs]
    assert kinds == ["HumanMessage", "AIMessage", "ToolMessage", "AIMessage"] * 2
    # The second turn's model call saw the first turn's tool call and tool result,
    # as the eval's EVAL_FULL_HISTORY passes them.
    second_turn_first_call = "\n".join(store.llm_calls[2])
    assert "RESULT-beleza_saude" in second_turn_first_call
    assert len(store.turns(tid)) == 2 and store.turns(tid)[1][0]["elapsed"] == 1.5


@pytest.mark.parametrize("how", ["error", "stop"])
def test_unfinished_turn_never_reaches_the_conversation(store, worker, as_a, how):
    tid = _conversation(store, worker, "Stock risk for beleza_saude?")
    head = store.get(tid).head
    if how == "error":
        kind, _ = _turn(store, worker, tid, "FAIL for perfumaria?")
        assert kind == "error"
    else:
        STOP["event"] = threading.Event()
        kind, payload = _turn(store, worker, tid, "Stop during perfumaria?", cancel=STOP["event"])
        STOP["event"] = None
        assert (kind, payload) == ("done", None)
    assert store.get(tid).head == head  # the head didn't move

    # The next turn continues from the last completed one: the unfinished question
    # and its dangling tool call are not in the history the model sees.
    store.llm_calls.clear()
    assert _turn(store, worker, tid, "Stock risk for brinquedos?")[0] == "done"
    assert _questions(store.messages(tid)) == ["Stock risk for beleza_saude?", "Stock risk for brinquedos?"]
    seen = "\n".join(store.llm_calls[0])
    assert "perfumaria" not in seen
    msgs = store.messages(tid)
    answered = {m.tool_call_id for m in msgs if isinstance(m, ToolMessage)}
    assert all(tc["id"] in answered for m in msgs if isinstance(m, AIMessage) for tc in m.tool_calls)


def test_a_turn_recorded_against_an_old_head_is_refused(store, worker, as_a):
    tid = _conversation(store, worker, "Stock risk for beleza_saude?")
    config, parent, _ = store.run_config(tid)
    _turn(store, worker, tid, "Stock risk for brinquedos?")  # another tab finished first
    with pytest.raises(threads.ThreadChanged):
        store.record_turn(tid, parent, "some-checkpoint", 8, question="late")


# ---------- edit and rerun ----------
def test_edit_forks_from_the_previous_turn(store, worker, as_a):
    tid = _conversation(store, worker, "Risk for beleza_saude?", "Risk for brinquedos?", "Risk for perfumaria?")
    first = store.get(tid).turns[0]["checkpoint_id"]
    store.truncate_to(tid, first)
    assert _turn(store, worker, tid, "Risk for moveis_decoracao?")[0] == "done"
    assert _questions(store.messages(tid)) == ["Risk for beleza_saude?", "Risk for moveis_decoracao?"]

    # Editing the first question: back to the empty start, hidden until a turn completes.
    store.truncate_to(tid, None)
    assert store.list_threads() == []
    assert _turn(store, worker, tid, "Risk for informatica?")[0] == "done"
    assert _questions(store.messages(tid)) == ["Risk for informatica?"]
    assert [t.title for t in store.list_threads()] == ["Risk for informatica?"]


# ---------- listing, rename, delete ----------
def test_list_is_per_tenant_most_recent_first(store, worker):
    with tenant_scope(TENANT_A):
        empty = store.create("Never answered")
        t1 = _conversation(store, worker, "Risk for beleza_saude?")
        t2 = _conversation(store, worker, "Risk for brinquedos?")
        assert [t.thread_id for t in store.list_threads()] == [t2, t1]  # empty one hidden
        _turn(store, worker, t1, "Risk for perfumaria?")
        assert [t.thread_id for t in store.list_threads()] == [t1, t2]
        assert empty.thread_id not in {t.thread_id for t in store.list_threads()}
    with tenant_scope(TENANT_B):
        assert store.list_threads() == []


def test_rename(store, worker, as_a):
    tid = _conversation(store, worker, "Risk for beleza_saude?")
    assert store.rename(tid, "  Beauty   stock ").title == "Beauty stock"
    assert len(store.rename(tid, "x" * 200).title) == threads.MAX_TITLE_CHARS
    with pytest.raises(ValueError):
        store.rename(tid, "   ")


def test_delete_removes_checkpoints_and_row(store, worker, as_a):
    tid = _conversation(store, worker, "Risk for beleza_saude?")
    store.delete(tid)
    assert store.graph.checkpointer.get_tuple({"configurable": {"thread_id": tid}}) is None
    with pytest.raises(threads.ThreadNotFound):
        store.get(tid)
    assert store.list_threads() == []


# ---------- isolation: tenant B can't reach tenant A's conversation, even with its id ----------
OPERATIONS = {
    "get": lambda s, t: s.get(t),
    "messages": lambda s, t: s.messages(t),
    "turns": lambda s, t: s.turns(t),
    "run_config (continue)": lambda s, t: s.run_config(t),
    "record_turn": lambda s, t: s.record_turn(t, "x", "y", 9, question="q"),
    "truncate_to (edit)": lambda s, t: s.truncate_to(t, None),
    "rename": lambda s, t: s.rename(t, "mine now"),
    "delete": lambda s, t: s.delete(t),
    "claim_summary": lambda s, t: s.claim_summary(t),
}


@pytest.mark.parametrize("op", OPERATIONS)
def test_other_tenant_cannot_reach_a_thread(store, worker, op):
    with tenant_scope(TENANT_A):
        tid = _conversation(store, worker, "Risk for beleza_saude?")
        before = (store.get(tid), store.messages(tid))
    with tenant_scope(TENANT_B):
        with pytest.raises(threads.ThreadNotFound) as theirs:
            OPERATIONS[op](store, tid)
        with pytest.raises(threads.ThreadNotFound) as missing:
            OPERATIONS[op](store, str(uuid.uuid4()))
        assert str(theirs.value) == str(missing.value)  # doesn't reveal that the id exists
        assert store.list_threads() == []
    with tenant_scope(TENANT_A):  # untouched
        assert (store.get(tid), store.messages(tid)) == before
        assert store.graph.checkpointer.get_tuple({"configurable": {"thread_id": tid}}) is not None


@pytest.mark.parametrize("call", [
    lambda s: s.create("q"),
    lambda s: s.list_threads(),
    lambda s: s.get(str(uuid.uuid4())),
])
def test_threads_without_tenant_raise(store, call):
    token = use_tenant(None)
    try:
        with pytest.raises(TenantRequired):
            call(store)
    finally:
        memory_store._tenant.reset(token)


# ---------- summary into long-term memory when leaving ----------
def test_summary_covers_each_new_part_once(store, worker, as_a):
    calls = []

    def summarizer(messages, session_id):
        calls.append((messages, session_id, current_tenant()))

    empty = store.create("Nothing yet")
    assert store.summarize(empty.thread_id, summarizer) is False

    tid = _conversation(store, worker, "Risk for beleza_saude?", "Risk for brinquedos?")
    threads.summarize_in_background(store, tid, summarizer).join(timeout=30)  # as the app does
    (msgs, session_id, tenant), = calls
    assert session_id == tid and tenant == TENANT_A  # ran in the thread with A's tenant
    assert [type(m).__name__ for m in msgs] == ["HumanMessage", "AIMessage"] * 2  # no tool traffic

    assert store.summarize(tid, summarizer) is False  # nothing new: no second model call
    _turn(store, worker, tid, "Risk for perfumaria?")
    assert store.summarize(tid, summarizer) is True
    assert _questions(calls[-1][0]) == ["Risk for perfumaria?"]  # only the new turn
