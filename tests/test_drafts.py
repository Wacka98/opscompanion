"""Draft purchase orders on Postgres (actions/drafts.py): only for an approved request,
only by an approver who didn't ask for it, one per request, the finished document
checked against the request, the template when the agent fails, audit entries written
with the draft or not at all, and the database's guard on app_drafts.

The model is scripted here; eval/eval_drafts.py measures the real one.
Needs DATABASE_URL (or TEST_DATABASE_URL); skipped without one, unless
REQUIRE_POSTGRES=1 (CI), where a missing database is a failure.
"""
import os
import uuid

import psycopg
import pytest
from langchain_core.messages import AIMessage

from opscompanion.auth import accounts, teams
from opscompanion.storage import audit
from opscompanion.actions import action_agent, checks, decide, drafting, drafts, evidence, store
from opscompanion.tools.data import suggest_reorder

URL = os.getenv("TEST_DATABASE_URL") or os.getenv("DATABASE_URL")
GOOD = ("Dear supplier,\n\nFor our request {request}, please send {quantity} units of product "
        "{product} from seller {seller}, at {unit_price} each, {total} in all. Please confirm "
        "the delivery date.\n\nKind regards")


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
    monkeypatch.setattr(evidence, "data_version", lambda: "1234:5678")
    drafts.ensure_schema()
    for u in ("alice", "bob", "carol", "gina"):
        accounts.create_user(u, f"password-{u}")
    teams.bootstrap_team("Demo team", "alice")
    teams.set_roles("alice", "alice", ["admin", "analyst"])
    teams.add_member("alice", "bob", ["approver"])
    teams.add_member("alice", "carol", ["viewer"])
    teams.add_member("alice", "gina", ["approver"])
    yield
    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute(f'DROP SCHEMA "{schema}" CASCADE')


@pytest.fixture
def model(monkeypatch):
    replies, calls = [], []

    def call(messages):
        calls.append(messages)
        return AIMessage(content=replies.pop(0), usage_metadata={"input_tokens": 300, "output_tokens": 50,
                                                                 "total_tokens": 350})

    monkeypatch.setattr(action_agent, "call_model", call)
    return replies, calls


def request(approve=True) -> store.Request:
    refs = {"T1": {"tool_name": "suggest_reorder", "args": {"category": "beleza_saude"},
                   "content": suggest_reorder.invoke({"category": "beleza_saude"})}}
    p, problems = checks.check({"source_ref": "T1", "product_id": "P_BEL_2",
                                "seller_id": "S_SP2_GOOD", "quantity": 40}, refs)
    assert problems == []
    r = store.create(teams.membership("alice"), p)
    return decide.approve("bob", r.request_id) if approve else r


def events(team_id, name):
    return [e for e in audit.entries(team_id) if e.event == name]


def refused(code, *args, **kw):
    with pytest.raises(drafts.Refused) as e:
        drafts.prepare(*args, **kw)
    assert e.value.code == code
    assert e.value.message == drafts.MESSAGES[code]


def test_the_agents_draft_is_filled_checked_saved_and_audited(model):
    replies, _ = model
    replies.append(GOOD)
    r = request()
    d = drafts.prepare("bob", r.request_id, "en", use_agent=True)
    assert (d.number, d.source, d.language, d.created_by, d.body) == (1, "agent", "en", "bob", GOOD)
    assert "please send 40 units of product P_BEL_2 from seller S_SP2_GOOD, at R$ 30.00 each, " \
           "R$ 1,200.00 in all" in d.document
    assert d.document.startswith("PURCHASE ORDER DRAFT · Request 1\nApproved by bob on ")
    v = drafts.values_of(r)
    assert drafting.verify_document(d.document, v, "en", r.decided_by, r.decided_at) == []
    w, c = events(r.team_id, "draft_written")[-1], events(r.team_id, "draft_checked")[-1]
    assert (w.actor, w.subject, w.payload) == ("bob", "request 1", {
        "number": 1, "source": "agent", "language": "en", "attempts": 1, "tokens": 350})
    assert c.payload == {"number": 1, "passed": True, "problems": [[]]}
    assert audit.verify_chain(r.team_id) == []


def test_switch_off_writes_the_template_without_a_model(model):
    _, calls = model
    r = request()
    d = drafts.prepare("bob", r.request_id, "pt")
    assert (d.source, d.body) == ("template", drafting.TEMPLATE["pt"]) and calls == []
    assert "Quantidade: 40 unidades" in d.document and "Total: R$ 1.200,00" in d.document


def test_a_failing_agent_gives_the_template_and_the_problems_are_kept(model):
    replies, _ = model
    replies += ["Please send 40 units.", "Please send 40 units."]
    r = request()
    d = drafts.prepare("bob", r.request_id, use_agent=True)
    assert d.source == "template" and len(d.attempts) == 2
    assert "figures" in d.attempts[0]
    assert events(r.team_id, "draft_checked")[-1].payload["problems"] == d.attempts


def test_a_document_that_fails_its_check_falls_back(model, monkeypatch):
    replies, _ = model
    replies.append(GOOD)
    real = drafting.verify_document
    calls = []

    def first_fails(*a):
        calls.append(1)
        return ["figures"] if len(calls) == 1 else real(*a)

    monkeypatch.setattr(drafting, "verify_document", first_fails)
    r = request()
    d = drafts.prepare("bob", r.request_id, use_agent=True)
    assert d.source == "template" and d.attempts[-1] == ["document:figures"]


def test_one_draft_per_request(model):
    replies, calls = model
    replies.append(GOOD)
    r = request()
    first = drafts.prepare("bob", r.request_id, use_agent=True)
    again = drafts.prepare("gina", r.request_id, "pt", use_agent=True)
    assert again == first and len(calls) == 1
    assert len(events(r.team_id, "draft_written")) == 1


@pytest.mark.parametrize("user_id, code", [("alice", "forbidden"), ("carol", "forbidden"),
                                           ("dana", "not_found"), ("", "not_found")])
def test_only_an_approver_prepares_a_draft(model, user_id, code):
    r = request()
    refused(code, user_id, r.request_id)


def test_not_for_your_own_request(model):
    teams.set_roles("alice", "gina", ["analyst", "approver"])
    refs = {"T1": {"tool_name": "suggest_reorder", "args": {"category": "beleza_saude"},
                   "content": suggest_reorder.invoke({"category": "beleza_saude"})}}
    p, _ = checks.check({"source_ref": "T1", "product_id": "P_BEL_3", "seller_id": "S_SP1_LATE"}, refs)
    r = store.create(teams.membership("gina"), p)
    decide.approve("bob", r.request_id)
    refused("own_request", "gina", r.request_id)
    assert events(r.team_id, "draft_refused")[-1].payload == {
        "action": "prepare_draft", "problem": "own_request", "number": r.number}


@pytest.mark.parametrize("how", ["pending", "rejected", "withdrawn"])
def test_only_for_an_approved_request(model, how):
    r = request(approve=False)
    if how == "rejected":
        decide.reject("bob", r.request_id, "price")
    elif how == "withdrawn":
        decide.withdraw("alice", r.request_id)
    refused("not_approved", "bob", r.request_id)


def test_another_teams_request_is_not_found(model):
    r = request()
    accounts.create_user("erin", "password-erin")
    teams.bootstrap_team("Other team", "erin")
    teams.set_roles("erin", "erin", ["admin", "approver"])
    refused("not_found", "erin", r.request_id)
    refused("not_found", "bob", "not-an-id")


def test_a_role_removed_while_the_model_writes_counts(monkeypatch):
    r = request()

    def slow(messages):
        teams.set_roles("alice", "bob", ["viewer"])      # removed while the draft is being written
        return AIMessage(content=GOOD)

    monkeypatch.setattr(action_agent, "call_model", slow)
    refused("forbidden", "bob", r.request_id, use_agent=True)
    assert drafts.for_team(r.team_id) == {}


def test_no_draft_without_its_audit_entries(model, monkeypatch):
    r = request()
    real = audit._append

    def failing(conn, team_id, event, *args):
        if event == "draft_checked":
            raise psycopg.OperationalError("audit table unavailable")
        return real(conn, team_id, event, *args)

    monkeypatch.setattr(audit, "_append", failing)
    with pytest.raises(psycopg.OperationalError):
        drafts.prepare("bob", r.request_id)
    assert drafts.for_team(r.team_id) == {}


def test_the_tokens_count_against_the_approver(model, monkeypatch):
    replies, _ = model
    replies.append(GOOD)
    counted = []
    monkeypatch.setattr(drafts.limits, "add_tokens", lambda tenant, n: counted.append((tenant, n)))
    r = request()
    drafts.prepare("bob", r.request_id, use_agent=True, tenant_id="tenant-of-bob")
    assert counted == [("tenant-of-bob", 350)]


# ---------- the database on its own ----------
def _insert(r, created_by):
    with accounts.connect() as conn:
        conn.execute("INSERT INTO app_drafts (request_id, team_id, number, language, source, body, "
                     "document, attempts, created_by) VALUES (%s, %s, %s, 'en', 'template', 'b', 'd', "
                     "'[]', %s)", (r.request_id, r.team_id, r.number, created_by))


@pytest.mark.parametrize("who", ["alice", "carol", "erin"])     # proposer, viewer, other team
def test_the_database_lets_only_an_approver_in_the_team_write_one(who):
    accounts.create_user("erin", "password-erin")
    teams.bootstrap_team("Other team", "erin")
    teams.set_roles("erin", "erin", ["admin", "approver"])
    r = request()
    with pytest.raises(psycopg.errors.CheckViolation):
        _insert(r, who)


def test_the_database_refuses_a_draft_for_a_waiting_request():
    r = request(approve=False)
    with pytest.raises(psycopg.errors.CheckViolation):
        _insert(r, "bob")


def test_a_saved_draft_never_changes(model):
    r = request()
    drafts.prepare("bob", r.request_id)
    for sql in ("UPDATE app_drafts SET document = 'Send 9999 units'", "UPDATE app_drafts SET source = 'agent'"):
        with pytest.raises(psycopg.errors.CheckViolation):
            with accounts.connect() as conn:
                conn.execute(sql)
