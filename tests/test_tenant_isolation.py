"""Tenant isolation for long-term memory: no information leaks between accounts.

Two tenants save conflicting facts about "our main category". Every path that
reads memory must return only the caller's own fact, and memory must refuse to
work without a tenant. Uses a real Qdrant (CI service) and its own collection;
the last test drives the real graph with a scripted fake LLM, no model needed.
"""
import contextvars
import threading
import uuid

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import opscompanion.graph as graph_module
import opscompanion.memory_store as memory_store
import opscompanion.tools.tools as tools_module
from opscompanion.memory_store import (MemoryStore, TenantRequired, current_tenant,
                                       search_with_references, tenant_scope, use_tenant)

COLLECTION = "episodic_memory_isolation_test"
A_FACT = "Our main category is beleza_saude."
B_FACT = "Our main category is moveis_decoracao."
SID = "4a3ca9315b744ce9f8e9374361493884"
TENANT_A, TENANT_B = str(uuid.uuid4()), str(uuid.uuid4())


@pytest.fixture(scope="module")
def store():
    """A fresh test-only collection (dropped at start and end, never the app's or eval's)."""
    s = MemoryStore(collection=COLLECTION)
    s.client.delete_collection(COLLECTION)
    s = MemoryStore(collection=COLLECTION)
    yield s
    s.client.delete_collection(COLLECTION)


@pytest.fixture
def two_tenants(store, monkeypatch):
    """Tenant A and B, each with one fact; the app's stores point at the test collection."""
    for t in (TENANT_A, TENANT_B):
        with tenant_scope(t):
            store.reset_collection()
    with tenant_scope(TENANT_A):
        store.add_memory(A_FACT, session_id="a", source="test")
    with tenant_scope(TENANT_B):
        store.add_memory(B_FACT, session_id="b", source="test")
    monkeypatch.setattr(tools_module, "_memory_store", store)
    monkeypatch.setattr(graph_module, "_memory_store", store)
    return store


def _everything(store) -> list[str]:
    """All memories this tenant can reach, with the loosest possible search."""
    return store.retrieve_relevant("our main category", k=50, min_score=-1.0)


# ---------- the store ----------
def test_each_tenant_sees_only_its_own_fact(two_tenants):
    with tenant_scope(TENANT_A):
        assert _everything(two_tenants) == [A_FACT]
    with tenant_scope(TENANT_B):
        assert _everything(two_tenants) == [B_FACT]


def test_reference_query_search_is_scoped(two_tenants):
    with tenant_scope(TENANT_A):
        hits = search_with_references(two_tenants.retrieve_relevant,
                                      "show delivery for our main category", 3, -1.0, True)
    assert hits == [A_FACT]


def test_recent_is_scoped(two_tenants):
    with tenant_scope(TENANT_B):
        assert two_tenants.recent(k=10) == [B_FACT]


def test_created_at_for_ignores_other_tenants_text(two_tenants):
    with tenant_scope(TENANT_A):
        assert set(two_tenants.created_at_for([A_FACT, B_FACT])) == {A_FACT}


def test_dedup_is_per_tenant(two_tenants):
    # B saving A's exact sentence is new for B, and A's copy stays A's only
    with tenant_scope(TENANT_B):
        assert two_tenants.add_memory_if_new(A_FACT, session_id="b", source="test")
        assert not two_tenants.add_memory_if_new(A_FACT, session_id="b", source="test")
    with tenant_scope(TENANT_A):
        assert _everything(two_tenants) == [A_FACT]


def test_hybrid_exact_id_scroll_is_scoped(two_tenants, monkeypatch):
    monkeypatch.setenv("HYBRID_MEMORY", "1")
    with tenant_scope(TENANT_A):
        two_tenants.add_memory(f"Seller {SID} was deprioritized.", session_id="a", source="test")
    with tenant_scope(TENANT_B):
        hits = two_tenants.retrieve_relevant(f"seller {SID}", k=3, min_score=0.99)
    assert hits == []


def test_reset_clears_only_own_tenant(two_tenants):
    with tenant_scope(TENANT_A):
        two_tenants.reset_collection()
        assert _everything(two_tenants) == []
    with tenant_scope(TENANT_B):
        assert _everything(two_tenants) == [B_FACT]


def test_points_carry_their_tenant(two_tenants):
    points, _ = two_tenants.client.scroll(COLLECTION, limit=100, with_payload=True)
    owners = {p.payload["text"]: p.payload["tenant_id"] for p in points}
    assert owners[A_FACT] == TENANT_A and owners[B_FACT] == TENANT_B


# ---------- no tenant, no memory ----------
@pytest.mark.parametrize("call", [
    lambda s: s.retrieve_relevant("anything"),
    lambda s: s.add_memory("x", session_id="s", source="t"),
    lambda s: s.add_memory_if_new("x", session_id="s", source="t"),
    lambda s: s.recent(),
    lambda s: s.created_at_for(["x"]),
    lambda s: s.reset_collection(),
])
def test_memory_without_tenant_raises(store, call):
    token = use_tenant(None)
    try:
        with pytest.raises(TenantRequired):
            call(store)
    finally:
        memory_store._tenant.reset(token)


def test_login_name_is_not_a_tenant():
    with pytest.raises(ValueError):
        use_tenant("alice")


def test_tenant_reaches_worker_thread_only_with_copied_context():
    """The app runs the graph in a worker thread with a copied context (ui/jobs.py)."""
    seen = {}

    def worker(key):
        try:
            seen[key] = current_tenant()
        except TenantRequired:
            seen[key] = None

    with tenant_scope(TENANT_A):
        t1 = threading.Thread(target=contextvars.copy_context().run, args=(worker, "copied"))
        t2 = threading.Thread(target=worker, args=("plain",))
        t1.start(); t2.start(); t1.join(); t2.join()
    assert seen == {"copied": TENANT_A, "plain": None}


# ---------- the app's memory paths ----------
def test_memory_tools_are_scoped(two_tenants):
    with tenant_scope(TENANT_A):
        out = tools_module.search_memory.invoke({"query_text": "our main category"})
    assert "beleza_saude" in out and "moveis_decoracao" not in out

    new_fact = "Our team region is SP."
    with tenant_scope(TENANT_A):
        assert "Saved" in tools_module.save_memory.invoke({"fact": new_fact})
    with tenant_scope(TENANT_B):
        out = tools_module.search_memory.invoke({"query_text": "our team region"})
    assert "SP." not in out and "beleza_saude" not in out


def test_background_memory_injection_is_scoped(two_tenants):
    with tenant_scope(TENANT_B):
        injected = graph_module._retrieve_and_format_memories("What is our main category?")
    assert injected and "moveis_decoracao" in injected and "beleza_saude" not in injected


def test_session_summary_is_saved_to_own_tenant(two_tenants, monkeypatch):
    summary = "User set the reorder budget for Q3 at 40 units per category."
    monkeypatch.setattr(graph_module, "BACKEND", "ollama")  # no API key needed to build it
    monkeypatch.setattr(graph_module, "_invoke_with_hard_timeout",
                        lambda llm, messages, timeout=None: AIMessage(content=summary))
    with tenant_scope(TENANT_A):
        graph_module.close_session([HumanMessage("Set the Q3 reorder budget to 40 units")])
        assert summary in two_tenants.recent(k=10)
    with tenant_scope(TENANT_B):
        assert summary not in two_tenants.recent(k=10)


class _Session(dict):
    __getattr__ = dict.get

    def __setattr__(self, k, v):
        self[k] = v


def test_suggestion_chips_are_scoped(two_tenants, monkeypatch):
    import ui.suggestions as sugg
    monkeypatch.setattr(sugg, "_memory_store", two_tenants)
    for tenant, own, other in ((TENANT_A, "beleza_saude", "moveis_decoracao"),
                               (TENANT_B, "moveis_decoracao", "beleza_saude")):
        monkeypatch.setattr(sugg, "ss", _Session(turns=[]))
        with tenant_scope(tenant):
            labels = " ".join(c["label"] for c in sugg.memory_suggestions(busy=False, n=5))
        assert own in labels and other not in labels


# ---------- end to end: the real graph, a scripted model ----------
class _ScriptedLLM:
    """Saves 'Remember: …' statements, otherwise answers with the last tool result.
    Records every message it is shown, so the test can check what the model saw."""

    def __init__(self, seen: list):
        self.seen = seen

    def invoke(self, messages):
        self.seen.extend(str(m.content) for m in messages)
        i = max(n for n, m in enumerate(messages) if isinstance(m, HumanMessage))
        prompt, since = str(messages[i].content), messages[i + 1:]
        used = {m.name for m in since if isinstance(m, ToolMessage)}
        if prompt.startswith("Remember:") and "save_memory" not in used:
            fact = prompt.removeprefix("Remember:").strip()
            return AIMessage(content="", tool_calls=[
                {"name": "save_memory", "args": {"fact": fact}, "id": uuid.uuid4().hex, "type": "tool_call"}])
        if not used:
            return AIMessage(content="", tool_calls=[
                {"name": "search_memory", "args": {"query_text": prompt},
                 "id": uuid.uuid4().hex, "type": "tool_call"}])
        tool_out = next(str(m.content) for m in reversed(since) if isinstance(m, ToolMessage))
        return AIMessage(content=f"From memory: {tool_out}")


def _run_turn(graph, tenant, prompt, seen):
    """One turn the way the app runs it: worker thread, context copied from the caller."""
    out = {}

    def work():
        out["state"] = graph.invoke({"messages": [HumanMessage(prompt)], "thinking": False},
                                    config={"recursion_limit": 15})

    with tenant_scope(tenant):
        t = threading.Thread(target=contextvars.copy_context().run, args=(work,))
        t.start(); t.join(timeout=60)
    return out["state"]["messages"]


def test_agent_run_never_shows_one_tenant_the_others_memory(store, monkeypatch):
    for t in (TENANT_A, TENANT_B):
        with tenant_scope(t):
            store.reset_collection()
    monkeypatch.setattr(tools_module, "_memory_store", store)
    monkeypatch.setattr(graph_module, "_memory_store", store)
    monkeypatch.setattr(graph_module, "BACKEND", "ollama")        # no Groq rate limiter
    monkeypatch.setattr(graph_module, "GUARDRAIL_REPAIR", False)  # one scripted answer per turn
    seen_a, seen_b = [], []
    current = {"seen": seen_a}
    monkeypatch.setattr(graph_module, "build_llm", lambda thinking=False, backend=None: _ScriptedLLM(current["seen"]))
    graph = graph_module.build_graph()

    _run_turn(graph, TENANT_A, f"Remember: {A_FACT}", seen_a)
    current["seen"] = seen_b
    _run_turn(graph, TENANT_B, f"Remember: {B_FACT}", seen_b)

    current["seen"] = seen_a
    msgs_a = _run_turn(graph, TENANT_A, "What is our main category?", seen_a)
    current["seen"] = seen_b
    msgs_b = _run_turn(graph, TENANT_B, "What is our main category?", seen_b)

    tool_errors = [m.content for m in msgs_a + msgs_b
                   if isinstance(m, ToolMessage) and '"error"' in str(m.content)]
    assert not tool_errors
    assert "beleza_saude" in msgs_a[-1].content and "moveis_decoracao" not in msgs_a[-1].content
    assert "moveis_decoracao" in msgs_b[-1].content and "beleza_saude" not in msgs_b[-1].content
    # Nothing the model saw for one tenant (prompts, injected memories, tool results)
    # mentions the other tenant's fact.
    assert not any("moveis_decoracao" in s for s in seen_a)
    assert not any("beleza_saude" in s for s in seen_b)