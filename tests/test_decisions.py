"""Approving, rejecting and withdrawing requests (actions/decide.py), the database's
guard on app_requests (actions/store.py), and the Requests view (ui/requests.py).

Separation of duties is the point: nobody decides their own request, only an approver
in the same team decides, another team's request is "not found", and the database
refuses the same things on its own. Every decision and every refusal is audited.

Needs DATABASE_URL (or TEST_DATABASE_URL); skipped without one, unless
REQUIRE_POSTGRES=1 (CI), where a missing database is a failure.
"""
import os
import threading
import uuid

import psycopg
import pytest

from opscompanion.auth import accounts, teams
from opscompanion.storage import audit
from opscompanion.actions import checks, decide, evidence, rules, store
from opscompanion.tools.data import suggest_reorder

URL = os.getenv("TEST_DATABASE_URL") or os.getenv("DATABASE_URL")
VERSION = "1234:5678"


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
    monkeypatch.setattr(evidence, "data_version", lambda: VERSION)   # the test data, unchanged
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
def other_team():
    """erin runs another team and approves there."""
    accounts.create_user("erin", "password-erin")
    team_id = teams.bootstrap_team("Other team", "erin")
    teams.set_roles("erin", "erin", ["admin", "analyst", "approver"])
    return team_id


REFS = None


def refs():
    global REFS
    if REFS is None:
        REFS = {"T1": {"tool_name": "suggest_reorder", "args": {"category": "beleza_saude"},
                       "content": suggest_reorder.invoke({"category": "beleza_saude"})}}
    return REFS


def request(user="alice", product="P_BEL_2", seller="S_SP2_GOOD", quantity=40) -> store.Request:
    p, problems = checks.check({"source_ref": "T1", "product_id": product, "seller_id": seller,
                                "quantity": quantity}, refs())
    assert problems == []
    return store.create(teams.membership(user), p)


def events(team_id, name=None):
    return [e for e in audit.entries(team_id) if name is None or e.event == name]


def status(r) -> str:
    return {x.request_id: x for x in store.list_requests(r.team_id)}[r.request_id].status


def _sql(sql, params=()):
    with accounts.connect() as conn:
        conn.execute(sql, params)


def refused(code, action, *args):
    with pytest.raises(decide.Refused) as e:
        action(*args)
    assert e.value.code == code
    assert e.value.message == rules.MESSAGES[code]


# ---------- approving ----------
def test_an_approver_approves_a_teammates_request(team):
    r = request()
    done = decide.approve("bob", r.request_id)
    assert (done.status, done.decided_by, done.quantity, str(done.total)) == ("approved", "bob", 40, "1200.00")
    assert done.decided_at is not None
    e = events(team, "request_approved")[-1]
    assert (e.actor, e.subject) == ("bob", "request 1")
    assert e.payload == {"number": 1, "kind": "reorder", "category": "beleza_saude", "product_id": "P_BEL_2",
                         "seller_id": "S_SP2_GOOD", "quantity": 40, "unit_price": "30.00",
                         "total": "1200.00", "proposed_by": "alice"}
    assert audit.verify_chain(team) == []


def test_nobody_approves_their_own_request_even_as_an_approver(team):
    teams.set_roles("alice", "alice", ["admin", "analyst", "approver"])
    r = request()
    refused("own_request", decide.approve, "alice", r.request_id)
    refused("own_request", decide.reject, "alice", r.request_id, "quantity")
    assert status(r) == "pending"
    assert [e.payload for e in events(team, "decision_refused")] == [
        {"action": "approve", "problem": "own_request", "number": 1},
        {"action": "reject", "problem": "own_request", "number": 1}]


@pytest.mark.parametrize("proposer, user_id", [
    ("alice", "carol"),     # a viewer
    ("alice", "frank"),     # an analyst
    ("frank", "alice"),     # an admin and analyst, not an approver
])
def test_only_approvers_decide(team, proposer, user_id):
    accounts.create_user("frank", "password-frank")
    teams.add_member("alice", "frank", ["analyst"])
    r = request(proposer)
    refused("forbidden", decide.approve, user_id, r.request_id)
    refused("forbidden", decide.reject, user_id, r.request_id, "price")
    assert status(r) == "pending"
    assert events(team, "decision_refused")[-1].payload["problem"] == "forbidden"


def test_another_teams_request_is_not_found(team, other_team):
    r = request()
    refused("not_found", decide.approve, "erin", r.request_id)
    assert status(r) == "pending"
    assert events(team, "decision_refused") == []                    # nothing about it in alice's log
    assert events(other_team, "decision_refused")[-1].payload == {
        "action": "approve", "problem": "not_found", "request_id": r.request_id}


@pytest.mark.parametrize("bad_id", ["1", "not-a-uuid", "", None, "00000000-0000-4000-8000-000000000000", "' OR 1=1 --"])
def test_a_made_up_id_is_not_found(team, bad_id):
    request()
    refused("not_found", decide.approve, "bob", bad_id)


def test_an_account_without_a_team_is_refused_and_nothing_is_logged(team):
    r = request()
    refused("not_found", decide.approve, "dana", r.request_id)
    refused("not_found", decide.approve, "", r.request_id)
    assert events(team, "decision_refused") == []


def test_a_disabled_approver_is_refused(team):
    r = request()
    _sql("UPDATE app_users SET disabled = true WHERE user_id = 'bob'")
    refused("not_found", decide.approve, "bob", r.request_id)
    assert status(r) == "pending"


def test_a_role_removed_counts_at_once(team):
    r = request()
    teams.set_roles("alice", "bob", ["viewer"])
    refused("forbidden", decide.approve, "bob", r.request_id)


def test_a_decision_is_made_once(team):
    accounts.create_user("gina", "password-gina")
    teams.add_member("alice", "gina", ["approver"])
    r = request()
    decide.approve("bob", r.request_id)
    refused("decided", decide.approve, "gina", r.request_id)
    refused("decided", decide.reject, "gina", r.request_id, "price")
    refused("decided", decide.withdraw, "alice", r.request_id)
    assert len(events(team, "request_approved")) == 1


def test_two_approvers_at_once_one_decision(team):
    accounts.create_user("gina", "password-gina")
    teams.add_member("alice", "gina", ["approver"])
    r = request()
    results, start = [], threading.Barrier(2)

    def go(user):
        start.wait()
        try:
            decide.approve(user, r.request_id)
            results.append("approved")
        except decide.Refused as e:
            results.append(e.code)

    threads = [threading.Thread(target=go, args=(u,)) for u in ("bob", "gina")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(results) == ["approved", "decided"]
    assert len(events(team, "request_approved")) == 1
    assert audit.verify_chain(team) == []


def test_an_out_of_date_request_is_refused_and_marked(team):
    r = request()
    _sql("UPDATE app_requests SET expires_at = now() - interval '1 minute'")
    refused("expired", decide.approve, "bob", r.request_id)
    assert status(r) == "expired"
    with accounts.connect() as conn:            # marked in the table, not only shown so
        assert conn.execute("SELECT status FROM app_requests").fetchone()[0] == "expired"
    assert events(team, "request_expired")[-1].payload == {"number": 1}
    assert events(team, "decision_refused")[-1].payload["problem"] == "expired"


@pytest.mark.parametrize("now", ["9999:1", "other database", "unknown"])
def test_no_approval_when_the_data_changed_or_cant_be_confirmed(team, monkeypatch, now):
    r = request()
    monkeypatch.setattr(evidence, "data_version", lambda: now)
    refused("data_changed", decide.approve, "bob", r.request_id)
    assert status(r) == "pending"
    decide.reject("bob", r.request_id, "other")       # rejecting doesn't need the same data


def test_no_approval_for_a_request_made_on_other_data(team, monkeypatch):
    monkeypatch.setattr(evidence, "data_version", lambda: "other database")
    r = request()
    refused("data_changed", decide.approve, "bob", r.request_id)


def test_no_change_without_its_audit_entry(team, monkeypatch):
    r = request()
    real = audit._append

    def failing(conn, team_id, event, *args):
        if event == "request_approved":
            raise psycopg.OperationalError("audit table unavailable")
        return real(conn, team_id, event, *args)

    monkeypatch.setattr(audit, "_append", failing)
    with pytest.raises(psycopg.OperationalError):
        decide.approve("bob", r.request_id)
    assert status(r) == "pending"


# ---------- rejecting ----------
def test_a_rejection_keeps_its_reason_and_a_tidy_masked_note(team):
    r = request()
    note = "  Too many;\n call me on +55 11 99876-5432 or bob@example.com\x07 " + "x" * 300
    done = decide.reject("bob", r.request_id, "quantity", note)
    assert (done.status, done.decided_by, done.decision_reason) == ("rejected", "bob", "quantity")
    assert done.decision_note.startswith("Too many; call me on [phone] or [email] xxx")
    assert len(done.decision_note) <= decide.NOTE_MAX and "\x07" not in done.decision_note
    e = events(team, "request_rejected")[-1]
    assert e.payload == {"number": 1, "reason": "quantity", "note": done.decision_note}


@pytest.mark.parametrize("reason", [None, "", "because", "QUANTITY"])
def test_a_rejection_needs_a_reason_from_the_list(team, reason):
    r = request()
    refused("bad_reason", decide.reject, "bob", r.request_id, reason)
    assert status(r) == "pending"


def test_an_empty_note_is_kept_as_none(team):
    r = request()
    done = decide.reject("bob", r.request_id, "not_needed", "   ")
    assert done.decision_note is None
    assert "note" not in events(team, "request_rejected")[-1].payload


def test_a_decided_request_makes_room_for_a_new_one(team):
    r = request()
    decide.reject("bob", r.request_id, "quantity")
    assert request(quantity=20).number == 2


# ---------- withdrawing ----------
def test_whoever_asked_can_withdraw(team):
    r = request()
    refused("not_yours", decide.withdraw, "bob", r.request_id)
    done = decide.withdraw("alice", r.request_id)
    assert (done.status, done.decided_by) == ("withdrawn", None)
    assert events(team, "request_withdrawn")[-1].actor == "alice"
    refused("decided", decide.approve, "bob", r.request_id)


def test_an_out_of_date_request_cant_be_withdrawn(team):
    r = request()
    _sql("UPDATE app_requests SET expires_at = now() - interval '1 minute'")
    refused("expired", decide.withdraw, "alice", r.request_id)
    assert status(r) == "expired"


# ---------- the rules on their own ----------
def test_withdraw_rules_in_order():
    from datetime import datetime, timedelta, timezone
    now = datetime.now(timezone.utc)
    alice = teams.Member("alice", "t1", frozenset({"analyst"}))
    view = rules.RequestView("t1", "alice", "pending", now + timedelta(hours=1))
    assert rules.withdraw_problem(alice, view, now) is None
    assert rules.withdraw_problem(None, view, now) == "not_found"
    assert rules.withdraw_problem(teams.Member("alice", "t2", frozenset()), view, now) == "not_found"
    assert rules.withdraw_problem(teams.Member("bob", "t1", frozenset({"approver"})), view, now) == "not_yours"
    assert rules.withdraw_problem(alice, rules.RequestView("t1", "alice", "approved", view.expires_at), now) == "decided"
    assert rules.withdraw_problem(alice, view, now + timedelta(hours=2)) == "expired"


def test_every_code_has_a_message():
    import typing
    assert set(typing.get_args(rules.Problem)) == set(rules.MESSAGES)


# ---------- the database on its own ----------
def _guard(sql, params=()):
    with pytest.raises(psycopg.errors.CheckViolation):
        _sql(sql, params)


@pytest.mark.parametrize("column, value", [
    ("quantity", 999), ("unit_price", 1), ("seller_id", "S_SP1_LATE"), ("product_id", "P_BEL_3"),
    ("proposed_by", "bob"), ("number", 7), ("evidence", '{"row": {}}'),
])
def test_what_a_request_asks_for_never_changes(team, column, value):
    request()
    _guard(f"UPDATE app_requests SET {column} = %s", (value,))


def test_the_database_lets_only_an_approver_in_the_team_decide(team, other_team):
    request()
    for who in ("carol", "alice", "erin", "dana"):      # viewer, proposer, other team, no team
        _guard("UPDATE app_requests SET status = 'approved', decided_by = %s, decided_at = now()", (who,))
    _sql("UPDATE app_users SET disabled = true WHERE user_id = 'bob'")
    _guard("UPDATE app_requests SET status = 'approved', decided_by = 'bob', decided_at = now()")


def test_the_database_refuses_incomplete_or_late_decisions(team):
    request()
    _guard("UPDATE app_requests SET status = 'approved'")                                  # no who
    _guard("UPDATE app_requests SET status = 'approved', decided_by = 'bob'")              # no when
    _guard("UPDATE app_requests SET status = 'rejected', decided_by = 'bob', decided_at = now()")  # no reason
    _guard("UPDATE app_requests SET status = 'withdrawn', decided_by = 'bob'")             # a decider
    _guard("UPDATE app_requests SET status = 'approved', decided_by = 'bob', decided_at = now(), "
           "decision_reason = 'price'")                                                    # a reason
    _guard("UPDATE app_requests SET decision_note = %s", ("x" * 201,))
    _sql("UPDATE app_requests SET expires_at = now() - interval '1 minute'")
    _guard("UPDATE app_requests SET status = 'approved', decided_by = 'bob', decided_at = now()")


def test_the_database_refuses_changing_a_decision(team):
    r = request()
    decide.approve("bob", r.request_id)
    for sql in ("UPDATE app_requests SET status = 'pending', decided_by = NULL, decided_at = NULL",
                "UPDATE app_requests SET status = 'rejected', decision_reason = 'price'",
                "UPDATE app_requests SET decided_by = 'alice'",
                "UPDATE app_requests SET decided_at = now() - interval '1 day'",
                "UPDATE app_requests SET status = 'expired'"):
        _guard(sql)


def test_expiry_still_works_under_the_guard(team):
    request()
    _sql("UPDATE app_requests SET expires_at = now() - interval '1 minute'")
    assert request().number == 2          # store.create marks the first one expired
