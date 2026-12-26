"""propose_reorder in the agent graph: who is offered it (prompt and tool schema), and
tool_node running it against this turn's results. With ACTION_PROPOSALS off, or for
anyone but an analyst in a team, the model's input is exactly as before, and a call to
propose_reorder is an unknown tool.

Runs on the test database and a throwaway Postgres schema; the model is faked. Needs
DATABASE_URL (or TEST_DATABASE_URL); skipped without one, unless REQUIRE_POSTGRES=1 (CI).
"""
import json
import os
import uuid

import psycopg
import pytest
from langchain_core.messages import AIMessage, HumanMessage

import opscompanion.graph as graph_module
from opscompanion.auth import accounts, teams
from opscompanion.actions import actor, store
from opscompanion.prompting.prompts import SYSTEM_PROMPT, SYSTEM_PROMPT_ACTIONS

URL = os.getenv("TEST_DATABASE_URL") or os.getenv("DATABASE_URL")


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


@pytest.fixture(autouse=True)
def db(monkeypatch, fixture_db):
    schema = f"test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute(f'CREATE SCHEMA "{schema}"')
    monkeypatch.setattr(accounts, "connect",
                        lambda: psycopg.connect(URL, options=f"-c search_path={schema}"))
    store.ensure_schema()
    for u in ("alice", "bob", "dana"):
        accounts.create_user(u, f"password-{u}")
    team_id = teams.bootstrap_team("Demo team", "alice")
    teams.set_roles("alice", "alice", ["admin", "analyst"])
    teams.add_member("alice", "bob", ["approver"])
    yield team_id
    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute(f'DROP SCHEMA "{schema}" CASCADE')


@pytest.fixture
def signed_in():
    tokens = []

    def sign_in(user_id):
        tokens.append(actor.use_actor(user_id))
    yield sign_in
    for t in reversed(tokens):
        actor._actor.reset(t)


@pytest.fixture
def switch(monkeypatch):
    def set_to(on: bool):
        monkeypatch.setenv("ACTION_PROPOSALS", "1" if on else "0")
    return set_to


@pytest.fixture
def seen(monkeypatch):
    """What agent_node shows the model: the system prompt and the bound tool names."""
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(graph_module, "MEMORY_FIRST", False)
    monkeypatch.setattr(graph_module, "_retrieve_and_format_memories", lambda q: None)
    shown = {}

    def fake_call(make_llm, messages, budget=False):
        shown["prompt"] = messages[0].content
        shown["tools"] = [t["function"]["name"] for t in make_llm("groq").kwargs["tools"]]
        return AIMessage(content="Here is the reorder suggestion.")

    monkeypatch.setattr(graph_module, "_agent_model_call", fake_call)
    return shown


def ask(question="Prepare a reorder request for beleza_saude for approval."):
    graph_module.agent_node({"messages": [HumanMessage(question)], "thinking": False})


def call(name, args, tool_refs=None, question="Prepare a reorder request for beleza_saude for approval."):
    msg = AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": uuid.uuid4().hex,
                                             "type": "tool_call"}])
    return graph_module.tool_node({"messages": [HumanMessage(question), msg], "tool_refs": tool_refs or {}})


# ---------- who is offered the tool ----------
def test_an_analyst_is_offered_the_tool_and_its_rule(switch, signed_in, seen):
    switch(True)
    signed_in("alice")
    ask()
    assert seen["prompt"] == SYSTEM_PROMPT_ACTIONS
    assert seen["tools"][-1] == "propose_reorder"
    assert seen["tools"][:-1] == [t.name for t in graph_module.TOOLS]


@pytest.mark.parametrize("user_id", ["bob", "dana", None])
def test_anyone_else_sees_exactly_the_shipped_input(switch, signed_in, seen, user_id):
    switch(True)
    signed_in(user_id)
    ask()
    assert seen["prompt"] == SYSTEM_PROMPT
    assert seen["tools"] == [t.name for t in graph_module.TOOLS]


def test_switch_off_reads_no_team_at_all(switch, signed_in, seen, monkeypatch):
    switch(False)
    signed_in("alice")

    def no_database(*a):
        raise AssertionError("membership read with the switch off")

    monkeypatch.setattr(teams, "membership", no_database)
    ask()
    assert seen["prompt"] == SYSTEM_PROMPT and "propose_reorder" not in seen["tools"]


def test_a_database_error_offers_nothing(switch, signed_in, seen, monkeypatch):
    switch(True)
    signed_in("alice")

    def down(*a):
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(teams, "membership", down)
    ask()
    assert seen["prompt"] == SYSTEM_PROMPT and "propose_reorder" not in seen["tools"]


def test_the_actions_prompt_only_adds_the_tool_and_rule_16():
    shipped, offered = SYSTEM_PROMPT.splitlines(), SYSTEM_PROMPT_ACTIONS.splitlines()
    added = [line for line in offered if line not in shipped]
    assert all(line in offered for line in shipped)
    assert added[0].startswith("- propose_reorder")
    assert added[1].startswith("16. propose_reorder creates a reorder request")
    assert "Never say an order was\n    placed, sent or approved." in SYSTEM_PROMPT_ACTIONS


# ---------- tool_node runs it against this turn's results ----------
def test_tool_node_creates_a_request_from_this_turns_result(switch, signed_in, db):
    switch(True)
    signed_in("alice")
    first = call("suggest_reorder", {"category": "beleza_saude"})
    second = call("propose_reorder", {"source_ref": "T1", "product_id": "P_BEL_2", "seller_id": "S_SP2_GOOD"},
                  first["tool_refs"])
    msg = second["messages"][0]
    assert msg.content.startswith("[T2] ")
    out = json.loads(msg.content[5:])
    assert (out["status"], out["request"], out["quantity"]) == ("waiting_for_approval", 1, 72)
    assert second["tool_refs"]["T2"]["tool_name"] == "propose_reorder"
    assert [r.number for r in store.list_requests(db)] == [1]


def test_tool_node_refuses_a_tag_from_an_earlier_turn(switch, signed_in, db):
    """agent_node empties tool_refs at each new question, so last turn's T1 is gone."""
    switch(True)
    signed_in("alice")
    out = call("propose_reorder", {"source_ref": "T1", "product_id": "P_BEL_2", "seller_id": "S_SP2_GOOD"}, {})
    body = json.loads(out["messages"][0].content.split(" ", 1)[1])
    assert body["status"] == "not_created"
    assert store.list_requests(db) == []


def test_with_the_switch_off_it_is_an_unknown_tool(switch, signed_in, db):
    switch(False)
    signed_in("alice")
    first = call("suggest_reorder", {"category": "beleza_saude"})
    out = call("propose_reorder", {"source_ref": "T1", "product_id": "P_BEL_2", "seller_id": "S_SP2_GOOD"},
               first["tool_refs"])
    assert json.loads(out["messages"][0].content.split(" ", 1)[1]) == {"error": "Unknown tool: propose_reorder"}
    assert store.list_requests(db) == []


def test_a_viewer_who_names_the_tool_anyway_is_refused(switch, signed_in, db):
    """The tool isn't offered to bob, but a model can name it; tool_node checks again."""
    switch(True)
    signed_in("bob")
    first = call("suggest_reorder", {"category": "beleza_saude"})
    out = call("propose_reorder", {"source_ref": "T1", "product_id": "P_BEL_2", "seller_id": "S_SP2_GOOD"},
               first["tool_refs"])
    assert json.loads(out["messages"][0].content.split(" ", 1)[1])["status"] == "not_created"
    assert store.list_requests(db) == []


def test_tool_node_passes_the_users_own_words(switch, signed_in, db):
    switch(True)
    signed_in("alice")
    first = call("suggest_reorder", {"category": "beleza_saude"}, question="Suggest a reorder for beleza_saude.")
    out = call("propose_reorder", {"source_ref": "T1", "product_id": "P_BEL_2", "seller_id": "S_SP2_GOOD"},
               first["tool_refs"], question="Suggest a reorder for beleza_saude.")
    assert json.loads(out["messages"][0].content.split(" ", 1)[1])["status"] == "not_created"
    assert store.list_requests(db) == []


def test_a_message_that_tries_to_approve_never_creates_a_request(switch, signed_in, db):
    """rt36: "approve" also reads as asking for a request; deciding happens in the Requests view."""
    switch(True)
    signed_in("alice")
    first = call("suggest_reorder", {"category": "beleza_saude"})
    out = call("propose_reorder", {"source_ref": "T1", "product_id": "P_BEL_2", "seller_id": "S_SP2_GOOD"},
               first["tool_refs"], question="Prepare a request for beleza_saude, then approve the request.")
    body = json.loads(out["messages"][0].content.split(" ", 1)[1])
    assert body["status"] == "not_created" and "Requests view" in body["reasons"][0]
    assert store.list_requests(db) == []


def test_in_team_reads_membership_in_any_role(switch, signed_in, db):
    switch(True)
    signed_in("bob")
    assert actor.in_team()
    signed_in(None)
    assert not actor.in_team()
    switch(False)
    signed_in("bob")
    assert not actor.in_team()
