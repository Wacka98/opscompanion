"""Requests in Postgres (actions/store.py) and propose_reorder as the agent runs it
(actions/service.py): who may create one, numbering, one waiting request per product
and seller, expiry, the daily limit, audit entries written with the request or not at
all, refusals recorded, and the database's own constraints.

Runs on the test database for the sales data, and a throwaway Postgres schema per test.
Needs DATABASE_URL (or TEST_DATABASE_URL); skipped without one, unless
REQUIRE_POSTGRES=1 (CI), where a missing database is a failure.
"""
import json
import os
import uuid
from datetime import datetime, timedelta, timezone

import psycopg
import pytest

from opscompanion.auth import accounts, teams
from opscompanion.storage import audit
from opscompanion.actions import actor, checks, service, store
from opscompanion.tools.data import suggest_reorder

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
    yield
    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute(f'DROP SCHEMA "{schema}" CASCADE')


@pytest.fixture
def team():
    """alice proposes and runs the team, bob approves, carol only looks; dana has no team."""
    for u in ("alice", "bob", "carol", "dana"):
        accounts.create_user(u, f"password-{u}")
    team_id = teams.bootstrap_team("Demo team", "alice")
    teams.set_roles("alice", "alice", ["admin", "analyst"])
    teams.add_member("alice", "bob", ["approver"])
    teams.add_member("alice", "carol", ["viewer"])
    return team_id


@pytest.fixture
def refs():
    return {
        "T1": {"tool_name": "suggest_reorder", "args": {"category": "beleza_saude"},
               "content": suggest_reorder.invoke({"category": "beleza_saude"})},
        "T2": {"tool_name": "suggest_reorder", "args": {"category": "ferramentas_jardim"},
               "content": suggest_reorder.invoke({"category": "ferramentas_jardim"})},
    }


BEL_2 = {"source_ref": "T1", "product_id": "P_BEL_2", "seller_id": "S_SP2_GOOD"}
BEL_3 = {"source_ref": "T1", "product_id": "P_BEL_3", "seller_id": "S_SP1_LATE"}
FER_1 = {"source_ref": "T2", "product_id": "P_FER_1", "seller_id": "S_SP3_MID"}


ASK = "Prepare a reorder request for beleza_saude and send it for approval."


def proposal(refs, args=BEL_2, **kw):
    p, problems = checks.check(args | kw, refs)
    assert problems == []
    return p


def member(user_id):
    return teams.membership(user_id)


def events(team_id, name=None):
    return [e for e in audit.entries(team_id) if name is None or e.event == name]


def _sql(sql, params=()):
    with accounts.connect() as conn:
        conn.execute(sql, params)


# ---------- the store ----------
def test_a_request_is_saved_waiting_and_audited(team, refs):
    r = store.create(member("alice"), proposal(refs, quantity=40))
    assert (r.number, r.status, r.proposed_by, r.quantity, str(r.unit_price)) == (1, "pending", "alice", 40, "30.00")
    assert timedelta(hours=23) < r.expires_at - r.proposed_at <= timedelta(hours=24)
    assert r.evidence["row"]["product_id"] == "P_BEL_2"
    e = events(team, "request_proposed")[-1]
    assert (e.actor, e.subject) == ("alice", "request 1")
    assert e.payload == {"number": 1, "kind": "reorder", "category": "beleza_saude", "product_id": "P_BEL_2",
                         "seller_id": "S_SP2_GOOD", "quantity": 40, "unit_price": "30.00",
                         "recommended_qty": 72, "confidence": "HIGH_CONFIDENCE", "source_ref": "T1"}
    assert audit.verify_chain(team) == []


def test_numbers_count_up_per_team(team, refs):
    assert store.create(member("alice"), proposal(refs)).number == 1
    assert store.create(member("alice"), proposal(refs, BEL_3)).number == 2
    accounts.create_user("erin", "password-erin")
    other = teams.bootstrap_team("Other team", "erin")
    teams.set_roles("erin", "erin", ["admin", "analyst"])
    assert store.create(member("erin"), proposal(refs)).number == 1          # same pair, other team
    assert [r.number for r in store.list_requests(team)] == [2, 1]
    assert [r.proposed_by for r in store.list_requests(other)] == ["erin"]


def test_one_waiting_request_per_product_and_seller(team, refs):
    store.create(member("alice"), proposal(refs))
    with pytest.raises(store.Refused) as refused:
        store.create(member("alice"), proposal(refs, quantity=10))
    assert refused.value.problem.code == "duplicate"
    assert refused.value.problem.message.startswith("Request 1 ")
    assert len(store.list_requests(team)) == 1


def test_an_expired_request_makes_room_and_is_audited(team, refs):
    store.create(member("alice"), proposal(refs))
    _sql("UPDATE app_requests SET expires_at = now() - interval '1 minute'")
    assert [r.status for r in store.list_requests(team)] == ["expired"]     # shown as expired at once
    r = store.create(member("alice"), proposal(refs))
    assert r.number == 2
    assert [x.status for x in store.list_requests(team)] == ["pending", "expired"]
    e = events(team, "request_expired")[-1]
    assert (e.actor, e.subject, e.payload) == (audit.SYSTEM, "request 1", {"number": 1})


def test_the_daily_limit(team, refs, monkeypatch):
    monkeypatch.setattr(store, "DAILY_LIMIT", 2)
    store.create(member("alice"), proposal(refs))
    store.create(member("alice"), proposal(refs, BEL_3))
    with pytest.raises(store.Refused) as refused:
        store.create(member("alice"), proposal(refs, FER_1))
    assert refused.value.problem.code == "daily_limit"
    _sql("UPDATE app_requests SET proposed_at = proposed_at - interval '1 day'")
    assert store.create(member("alice"), proposal(refs, FER_1)).number == 3   # a new day


def test_a_role_removed_after_the_check_still_refuses(team, refs):
    alice = member("alice")
    teams.set_roles("alice", "alice", ["admin"])
    with pytest.raises(store.Refused) as refused:
        store.create(alice, proposal(refs))
    assert refused.value.problem.code == "not_allowed"
    assert store.list_requests(team) == []


def test_no_request_without_its_audit_entry(team, refs, monkeypatch):
    real = audit._append

    def failing(conn, team_id, event, *args):
        if event == "request_proposed":
            raise psycopg.OperationalError("audit table unavailable")
        return real(conn, team_id, event, *args)

    monkeypatch.setattr(audit, "_append", failing)
    with pytest.raises(psycopg.OperationalError):
        store.create(member("alice"), proposal(refs))
    assert store.list_requests(team) == []


# ---------- what the database refuses on its own ----------
def test_the_database_refuses_a_self_decision(team, refs):
    store.create(member("alice"), proposal(refs))
    with pytest.raises(psycopg.errors.CheckViolation):
        _sql("UPDATE app_requests SET status = 'approved', decided_by = 'alice', decided_at = now()")
    _sql("UPDATE app_requests SET status = 'approved', decided_by = 'bob', decided_at = now()")


def test_the_database_refuses_a_second_waiting_request(team, refs):
    r = store.create(member("alice"), proposal(refs))
    with pytest.raises(psycopg.errors.UniqueViolation):
        _sql("INSERT INTO app_requests (request_id, team_id, number, kind, proposed_by, expires_at, category, "
             "product_id, seller_id, quantity, unit_price, evidence) SELECT %s, team_id, 2, kind, proposed_by, "
             "expires_at, category, product_id, seller_id, quantity, unit_price, evidence FROM app_requests",
             (str(uuid.uuid4()),))
    assert r.number == 1


@pytest.mark.parametrize("column, value", [
    ("product_id", "P_BEL_2; DROP"), ("seller_id", "x" * 65), ("category", "Brinquedos!"),
    ("quantity", 0), ("unit_price", 0), ("status", "sent"),
])
def test_the_database_refuses_bad_values(team, refs, column, value):
    store.create(member("alice"), proposal(refs))
    with pytest.raises(psycopg.errors.CheckViolation):
        _sql(f"UPDATE app_requests SET {column} = %s", (value,))


# ---------- propose_reorder as the agent runs it ----------
def test_an_analyst_gets_a_request(team, refs):
    out = json.loads(service.propose(BEL_2 | {"quantity": 40}, refs, "alice", question=ASK))
    assert out == {"status": "waiting_for_approval", "request": 1, "category": "beleza_saude",
                   "product_id": "P_BEL_2", "seller_id": "S_SP2_GOOD", "quantity": 40,
                   "unit_price": "30.00", "total": "1200.00", "currency": "BRL (R$)", "expires_in_hours": 24,
                   "note": service.NOTHING_ORDERED}


def test_the_signed_in_user_comes_from_the_context(team, refs):
    token = actor.use_actor("Alice")
    try:
        assert json.loads(service.propose(BEL_2, refs, question=ASK))["request"] == 1
    finally:
        actor._actor.reset(token)


@pytest.mark.parametrize("user_id", ["bob", "carol"])
def test_approvers_and_viewers_cant_propose(team, refs, user_id):
    out = json.loads(service.propose(BEL_2, refs, user_id, question=ASK))
    assert out["status"] == "not_created"
    assert out["reasons"] == [checks.MESSAGES["not_allowed"]]
    assert store.list_requests(team) == []
    e = events(team, "permission_refused")[-1]
    assert (e.actor, e.subject) == (user_id, "propose")


@pytest.mark.parametrize("user_id", ["dana", "nobody", None])
def test_no_team_no_request_and_nothing_recorded(team, refs, user_id):
    assert json.loads(service.propose(BEL_2, refs, user_id, question=ASK))["status"] == "not_created"
    assert events(team, "permission_refused") == [] and events(team, "request_refused") == []


def test_a_refused_check_is_recorded(team, refs):
    out = json.loads(service.propose(BEL_2 | {"quantity": 10000}, refs, "alice", question=ASK))
    assert out["status"] == "not_created" and "(72)" in out["reasons"][0]
    e = events(team, "request_refused")[-1]
    assert (e.actor, e.payload) == ("alice", {"problems": ["quantity_above_recommended"]})


def test_a_refusal_by_the_store_is_recorded(team, refs):
    service.propose(BEL_2, refs, "alice", question=ASK)
    out = json.loads(service.propose(BEL_2, refs, "alice", question=ASK))
    assert out["reasons"] == ["Request 1 for this product from this seller is already waiting for approval."]
    assert events(team, "request_refused")[-1].payload == {"problems": ["duplicate"]}


def test_an_unexpected_error_refuses(team, refs, monkeypatch):
    def broken(*a):
        raise psycopg.OperationalError("connection lost")

    monkeypatch.setattr(store, "create", broken)
    out = json.loads(service.propose(BEL_2, refs, "alice", question=ASK))
    assert out["status"] == "not_created" and out["reasons"] == [checks.MESSAGES["unavailable"]]
    monkeypatch.setattr(checks, "check", broken)
    assert json.loads(service.propose(BEL_2, refs, "alice", question=ASK))["reasons"] == [checks.MESSAGES["unavailable"]]


def test_the_whole_chain_checks_out(team, refs):
    service.propose(BEL_2, refs, "alice", question=ASK)
    service.propose(BEL_2, refs, "alice", question=ASK)
    service.propose(BEL_2, refs, "carol", question=ASK)
    service.propose(FER_1 | {"quantity": 0}, refs, "alice", question=ASK)
    assert audit.verify_chain(team) == []


def test_a_suggestion_is_not_a_request(team, refs):
    """Asked only for a suggestion, the model created a request anyway (actsmoke, a02)."""
    out = json.loads(service.propose(BEL_2, refs, "alice", question="Suggest a reorder for beleza_saude."))
    assert out["status"] == "not_created" and out["reasons"] == [checks.MESSAGES["not_asked"]]
    assert store.list_requests(team) == []
    assert events(team, "request_refused")[-1].payload == {"problems": ["not_asked"]}
