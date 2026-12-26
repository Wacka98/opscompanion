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
import opscompanion.memory.memory_store as memory_store
from opscompanion.storage import threads
from opscompanion.memory.memory_store import TenantRequired, current_tenant, tenant_scope, use_tenant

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
    monkeypatch.setattr(graph_module, "build_llm", lambda thinking=False, backend=None: _ScriptedLLM(calls))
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



# ---------- deleting a conversation erases the personal data only it used ----------
@pytest.fixture
def vault(store, monkeypatch):
    """The personal data vault in the same throwaway schema as the conversations."""
    from cryptography.fernet import Fernet
    from opscompanion.storage import pii_vault
    monkeypatch.setattr(pii_vault, "connect", threads.connect)
    monkeypatch.setenv("PII_VAULT_KEY", Fernet.generate_key().decode())
    pii_vault._cache.clear()
    pii_vault.ensure_schema()
    yield pii_vault
    pii_vault._cache.clear()


def test_delete_erases_values_no_other_conversation_or_memory_uses(store, worker, vault, as_a):
    q1 = vault.tokenize("Call +55 11 91234-5678 or maria@example.com about beleza_saude", TENANT_A)
    q2 = vault.tokenize("Also +55 11 91234-5678 and joao@example.com about moveis_decoracao", TENANT_A)
    assert (q1, q2) == ("Call [phone:1] or [email:1] about beleza_saude",
                        "Also [phone:1] and [email:2] about moveis_decoracao")
    tid1, tid2 = _conversation(store, worker, q1), _conversation(store, worker, q2)
    store.rename(tid1, "first"); store.rename(tid2, "second")   # tokens only in the messages now
    assert threads.ThreadStore._pii_tokens(tid1) == {"[phone:1]", "[email:1]"}
    store.delete(tid1, memories=lambda: [])
    assert vault.kept(TENANT_A) == 2                      # [phone:1] is still in the other one
    assert vault.detokenize("[email:1]", TENANT_A) == "[email:1]"
    store.delete(tid2, memories=lambda: ["User's backup email is [email:2]"])
    assert vault.kept(TENANT_A) == 1                      # a memory still uses [email:2]
    assert vault.detokenize("[email:2]", TENANT_A) == "joao@example.com"


def test_delete_keeps_values_when_the_check_fails(store, worker, vault, as_a):
    tid = _conversation(store, worker, vault.tokenize("Call +55 11 91234-5678 about beleza_saude", TENANT_A))

    def qdrant_down():
        raise ConnectionError("qdrant unreachable")
    store.delete(tid, memories=qdrant_down)               # the conversation still goes
    with pytest.raises(threads.ThreadNotFound):
        store.get(tid)
    assert vault.kept(TENANT_A) == 1


def test_delete_never_touches_another_tenants_values(store, worker, vault, as_a):
    vault.tokenize("call +55 11 91234-5678", TENANT_B)
    tid = _conversation(store, worker, vault.tokenize("Call +55 11 91234-5678 about beleza_saude", TENANT_A))
    store.delete(tid, memories=lambda: [])
    assert vault.kept(TENANT_A) == 0 and vault.kept(TENANT_B) == 1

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
    "set_feedback": lambda s, t: s.set_feedback(t, "x", {"vote": "up"}),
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

    def summarizer(messages, session_id, said_at):
        calls.append((messages, session_id, said_at, current_tenant()))

    empty = store.create("Nothing yet")
    assert store.summarize(empty.thread_id, summarizer) is False

    tid = _conversation(store, worker, "Risk for beleza_saude?", "Risk for brinquedos?")
    threads.summarize_in_background(store, tid, summarizer).join(timeout=30)  # as the app does
    (msgs, session_id, said_at, tenant), = calls
    assert session_id == tid and tenant == TENANT_A  # ran in the thread with A's tenant
    assert said_at == store.get(tid).updated_at      # when the conversation was last used
    assert msgs == store.messages(tid)               # tool calls too: they show what was already saved

    assert store.summarize(tid, summarizer) is False  # nothing new: no second model call
    _turn(store, worker, tid, "Risk for perfumaria?")
    assert store.summarize(tid, summarizer) is True
    assert _questions(calls[-1][0]) == ["Risk for perfumaria?"]  # only the new turn


# ---------- conversations left by closing the tab: summarised at the next sign-in ----------
def _idle(thread_id, minutes):
    with threads.connect() as conn:
        conn.execute("UPDATE app_threads SET updated_at = now() - make_interval(mins => %s) "
                     "WHERE thread_id = %s", (minutes, thread_id))


def test_left_unsummarized_finds_idle_conversations_with_a_new_part(store, worker):
    noop = lambda messages, session_id, said_at: None
    with tenant_scope(TENANT_A):
        old = _conversation(store, worker, "Risk for beleza_saude?")
        older = _conversation(store, worker, "Risk for brinquedos?")
        done = _conversation(store, worker, "Risk for perfumaria?")
        recent = _conversation(store, worker, "Risk for cama_mesa_banho?")
        store.create("Never answered")
        store.summarize(done, noop)              # left the normal way: nothing new
        _idle(old, 45); _idle(older, 90); _idle(done, 120); _idle(recent, 5)
        assert [t.thread_id for t in store.left_unsummarized()] == [older, old]  # oldest first
        assert [t.thread_id for t in store.left_unsummarized(limit=1)] == [older]
        assert [t.thread_id for t in store.left_unsummarized(idle_minutes=1)] == [older, old, recent]
        _turn(store, worker, done, "Risk for moveis_decoracao?")   # a new part, but just now
        _idle(done, 60)
        assert done in {t.thread_id for t in store.left_unsummarized()}
    with tenant_scope(TENANT_B):
        assert store.left_unsummarized() == []   # never another account's conversations


def test_sign_in_summarises_each_left_conversation_once(store, worker, as_a):
    calls = []

    def summarizer(messages, session_id, said_at):
        calls.append((session_id, _questions(messages), current_tenant()))

    t1 = _conversation(store, worker, "Risk for beleza_saude?")
    t2 = _conversation(store, worker, "Risk for brinquedos?", "Risk for perfumaria?")
    _idle(t1, 40); _idle(t2, 50)
    threads.summarize_left_behind(store, summarizer).join(timeout=30)
    assert calls == [(t2, ["Risk for brinquedos?", "Risk for perfumaria?"], TENANT_A),
                     (t1, ["Risk for beleza_saude?"], TENANT_A)]
    assert threads.summarize_left_behind(store, summarizer) is None   # the next sign-in: nothing left
    assert len(calls) == 2


def test_the_app_checks_once_per_sign_in(monkeypatch):
    import ui.threads as ui_threads

    class _SessionState(dict):
        __getattr__ = dict.get
        __setattr__ = dict.__setitem__

    seen = []
    monkeypatch.setattr(ui_threads, "ss", _SessionState(tenant_id=TENANT_A))
    monkeypatch.setattr(ui_threads, "store", lambda: "store")
    monkeypatch.setattr(threads, "summarize_left_behind", lambda s, summarizer: seen.append(s))
    ui_threads.summarize_left_behind()
    ui_threads.summarize_left_behind()   # later reruns of the page
    assert seen == ["store"]
    ui_threads.ss.clear()                # signing out clears the session state
    ui_threads.ss["tenant_id"] = TENANT_A
    ui_threads.summarize_left_behind()   # signed in again
    assert seen == ["store", "store"]

    def broken(s, summarizer):
        raise RuntimeError("database unreachable")
    monkeypatch.setattr(threads, "summarize_left_behind", broken)
    ui_threads.ss.clear(); ui_threads.ss["tenant_id"] = TENANT_A
    ui_threads.summarize_left_behind()   # logged, never breaks the page


# ---------- Phoenix ids: user.id = tenant GUID, session.id = thread id ----------
@pytest.fixture
def spans():
    """The LangChain instrumentor (as setup_tracing installs it) writing to memory."""
    from openinference.instrumentation.langchain import LangChainInstrumentor
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter, provider = InMemorySpanExporter(), TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    instrumentor = LangChainInstrumentor()
    instrumentor.instrument(tracer_provider=provider)
    yield exporter
    instrumentor.uninstrument()


def _ids(span):
    return span.attributes.get("user.id"), span.attributes.get("session.id")


def test_turn_spans_carry_the_tenant_and_the_conversation(store, worker, spans):
    with tenant_scope(TENANT_A):
        tid_a = _conversation(store, worker, "Risk for beleza_saude?", "Risk for brinquedos?")
    with tenant_scope(TENANT_B):
        tid_b = _conversation(store, worker, "Risk for perfumaria?")

    got = spans.get_finished_spans()
    names = {s.name for s in got}
    assert {"agent", "tools", "_fake_stock_risk"} <= names  # nodes run in LangGraph's executor
    traces = {}
    for s in got:
        traces.setdefault(s.context.trace_id, set()).add(_ids(s))
    # Every span of every turn has exactly its own tenant and conversation: three turns,
    # three traces, and no span of B's turn carries A's ids or the other way round.
    assert sorted(traces.values(), key=str) == sorted(
        [{(TENANT_A, tid_a)}, {(TENANT_A, tid_a)}, {(TENANT_B, tid_b)}], key=str)


def test_summary_span_carries_the_tenant_and_the_conversation(store, worker, spans, as_a):
    from langchain_core.runnables import RunnableLambda

    def summarizer(messages, session_id, said_at):  # a traced model call, as close_session makes
        RunnableLambda(lambda _: "NONE", name="summary").invoke(messages)

    tid = _conversation(store, worker, "Risk for beleza_saude?")
    spans.clear()
    threads.summarize_in_background(store, tid, summarizer).join(timeout=30)
    (summary,) = spans.get_finished_spans()
    assert summary.name == "summary" and _ids(summary) == (TENANT_A, tid)


def test_no_ids_outside_a_run(spans):
    from langchain_core.runnables import RunnableLambda
    from opscompanion.telemetry.observability import trace_ids

    with trace_ids(user_id=TENANT_A, session_id=None):
        RunnableLambda(lambda x: x, name="inside").invoke(1)
    RunnableLambda(lambda x: x, name="after").invoke(1)
    inside, after = spans.get_finished_spans()
    assert _ids(inside) == (TENANT_A, None)  # empty values are left off
    assert _ids(after) == (None, None)       # nothing leaks past the block


# ---------- user feedback: the turn's span id and the vote, kept with the turn ----------
def test_the_span_id_and_feedback_are_kept_with_their_turn(store, worker, as_a, monkeypatch):
    import ui.threads as ui_threads

    tid = _conversation(store, worker, "Risk for beleza_saude?")
    config, parent, n = store.run_config(tid)
    store.record_turn(tid, parent, *_turn_end(store, worker, tid, "Risk for brinquedos?"),
                      question="Risk for brinquedos?", span_id="5e0c49b97286e01a")
    first, second = store.get(tid).turns
    assert "span_id" not in first and second["span_id"] == "5e0c49b97286e01a"

    vote = {"vote": "down", "comment": "MG row is wrong", "commented": True, "sent": False}
    store.set_feedback(tid, second["checkpoint_id"], vote)
    first2, second2 = store.get(tid).turns
    assert first2 == first and second2 == {**second, "feedback": vote}

    monkeypatch.setattr(ui_threads, "store", lambda: store)   # reopening the conversation
    shown = [t for t in ui_threads.ui_turns(tid) if t["role"] == "assistant"]
    assert [(t["span_id"], t["feedback"]) for t in shown] == [(None, None), ("5e0c49b97286e01a", vote)]


def test_feedback_on_a_turn_edited_away_is_refused(store, worker, as_a):
    tid = _conversation(store, worker, "Risk for beleza_saude?", "Risk for brinquedos?")
    gone = store.get(tid).turns[1]["checkpoint_id"]
    store.truncate_to(tid, store.get(tid).turns[0]["checkpoint_id"])
    with pytest.raises(threads.ThreadNotFound):
        store.set_feedback(tid, gone, {"vote": "up"})


def _turn_end(store, worker, thread_id, question):
    """Run a turn the app's way and return its (checkpoint_id, n_messages), unrecorded."""
    config, parent, n = store.run_config(thread_id)
    config["recursion_limit"] = 15
    q = queue.Queue()
    worker(q, threading.Event(), store.graph,
           {"messages": [HumanMessage(question)], "thinking": False}, config, n + 1)
    events = [q.get() for _ in range(q.qsize())]
    assert events[-1][0] == "done"
    return events[-1][1]


def test_the_worker_reports_the_turn_span_first(store, worker, as_a, monkeypatch):
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opscompanion.telemetry import observability

    exporter, provider = InMemorySpanExporter(), TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(observability, "_tracer", lambda: provider.get_tracer("test"))
    tid = store.create("Risk for beleza_saude?").thread_id
    config, parent, n = store.run_config(tid)
    config["recursion_limit"] = 15
    q = queue.Queue()
    worker(q, threading.Event(), store.graph,
           {"messages": [HumanMessage("Risk for beleza_saude?")], "thinking": False}, config, n + 1)
    kind, span_id = q.get()
    (turn,) = [s for s in exporter.get_finished_spans() if s.name == "chat.turn"]
    assert kind == "span" and span_id == format(turn.context.span_id, "016x")
    assert (turn.attributes["user.id"], turn.attributes["session.id"]) == (TENANT_A, tid)
