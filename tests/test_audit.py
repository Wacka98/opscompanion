"""The audit log against a real Postgres: the hash chain, append-only triggers,
detection of edited, removed and re-hashed entries, team scope, no free text,
concurrent writers, and writing inside the caller's transaction.

Each test uses its own throwaway schema. Needs DATABASE_URL (or TEST_DATABASE_URL);
skipped without one, unless REQUIRE_POSTGRES=1 (CI), where a missing database is a
failure.
"""
import os
import threading
import uuid

import psycopg
import pytest

from opscompanion.auth import accounts, teams
from opscompanion.storage import audit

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
def db(monkeypatch):
    schema = f"test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute(f'CREATE SCHEMA "{schema}"')
    monkeypatch.setattr(accounts, "connect",
                        lambda: psycopg.connect(URL, options=f"-c search_path={schema}"))
    teams.ensure_schema()
    yield
    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute(f'DROP SCHEMA "{schema}" CASCADE')


def _team(name="t") -> str:
    team_id = str(uuid.uuid4())
    with accounts.connect() as conn:
        conn.execute("INSERT INTO app_teams (team_id, name) VALUES (%s, %s)", (team_id, name))
    return team_id


@pytest.fixture
def team():
    return _team()


def _fill(team_id, n=5):
    for i in range(n):
        audit.append(team_id, "member_added", "alice", subject=f"user{i}", payload={"roles": ["viewer"], "n": i})


def _as_owner(sql, params=()):
    """What only the table's owner can do: switch the triggers off, change rows, switch back."""
    with accounts.connect() as conn:
        conn.execute("ALTER TABLE app_action_log DISABLE TRIGGER USER")
        conn.execute(sql, params)
        conn.execute("ALTER TABLE app_action_log ENABLE TRIGGER USER")


# ---------- the chain ----------
def test_entries_form_a_chain(team):
    _fill(team)
    log = audit.entries(team)
    assert [e.seq for e in log] == [1, 2, 3, 4, 5]
    assert log[0].prev_hash == audit.GENESIS
    assert all(b.prev_hash == a.hash for a, b in zip(log, log[1:]))
    assert audit.verify_chain(team) == []


def test_an_empty_log_checks_out(team):
    assert audit.verify_chain(team) == []


def test_each_team_has_its_own_chain(team):
    other = _team("other")
    _fill(team, 3)
    _fill(other, 2)
    assert [e.seq for e in audit.entries(other)] == [1, 2]
    assert all(e.team_id == other for e in audit.entries(other))
    assert audit.verify_chain(team) == [] and audit.verify_chain(other) == []


def test_unknown_team_is_refused():
    with pytest.raises(LookupError):
        audit.append(str(uuid.uuid4()), "member_added", "alice")


# ---------- append-only ----------
@pytest.mark.parametrize("sql", ["UPDATE app_action_log SET actor = 'mallory'",
                                 "DELETE FROM app_action_log",
                                 "TRUNCATE app_action_log"])
def test_the_database_refuses_changes(team, sql):
    _fill(team, 2)
    with pytest.raises(psycopg.errors.RaiseException, match="append-only"):
        with accounts.connect() as conn:
            conn.execute(sql)
    assert len(audit.entries(team)) == 2


# ---------- tampering by the table's owner is caught ----------
def test_an_edited_entry_is_caught(team):
    _fill(team)
    _as_owner("UPDATE app_action_log SET payload = %s WHERE team_id = %s AND seq = 3",
              (psycopg.types.json.Jsonb({"roles": ["admin"], "n": 2}), team))
    assert audit.verify_chain(team) == ["entry 3 was changed after it was written"]


def test_an_edited_and_rehashed_entry_is_caught_by_the_next(team):
    _fill(team)
    e = audit.entries(team)[2]
    forged = audit.entry_hash(e.team_id, e.seq, e.at, e.event, "mallory", e.subject, e.payload, e.prev_hash)
    _as_owner("UPDATE app_action_log SET actor = 'mallory', hash = %s WHERE team_id = %s AND seq = 3",
              (forged, team))
    assert audit.verify_chain(team) == ["entry 4 doesn't follow the entry before it"]


def test_a_removed_entry_is_caught(team):
    _fill(team)
    _as_owner("DELETE FROM app_action_log WHERE team_id = %s AND seq = 2", (team,))
    assert audit.verify_chain(team) == ["entries 2 to 2 are missing",
                                        "entry 3 doesn't follow the entry before it"]


def test_removing_the_newest_entries_is_not_caught(team):
    """The documented gap: a shorter chain still checks out."""
    _fill(team)
    _as_owner("DELETE FROM app_action_log WHERE team_id = %s AND seq > 3", (team,))
    assert audit.verify_chain(team) == []


def test_the_command_line_reports_a_broken_chain(team, capsys):
    _fill(team, 2)
    assert audit.main(["verify"]) == 0
    _as_owner("UPDATE app_action_log SET subject = 'x' WHERE team_id = %s AND seq = 1", (team,))
    assert audit.main(["verify"]) == 1
    assert "entry 1 was changed" in capsys.readouterr().out


# ---------- what may go in ----------
@pytest.mark.parametrize("kwargs, message", [
    ({"event": "order_sent"}, "unknown audit event"),
    ({"actor": ""}, "actor"),
    ({"actor": "x" * 65}, "actor"),
    ({"payload": {"price": 12.5}}, "floats are not allowed"),
    ({"payload": {"note": "x" * 201}}, "longer than 200"),
    ({"payload": {"nested": [{"text": "y" * 201}]}}, "longer than 200"),
    ({"payload": {"when": object()}}, "not allowed"),
    ({"payload": {1: "a"}}, "keys must be text"),
    ({"subject": "z" * 201}, "longer than 200"),
])
def test_no_free_text_or_floats(team, kwargs, message):
    args = {"event": "member_added", "actor": "alice", "subject": "", "payload": None} | kwargs
    with pytest.raises(ValueError, match=message):
        audit.append(team, **args)
    assert audit.entries(team) == []


def test_money_as_text_and_tuples_round_trip(team):
    audit.append(team, "member_added", "alice", payload={"price": "12.50", "roles": ("viewer",)})
    assert audit.entries(team)[0].payload == {"price": "12.50", "roles": ["viewer"]}
    assert audit.verify_chain(team) == []


# ---------- writers ----------
def test_concurrent_writers_get_distinct_numbers(team):
    errors = []

    def write(n):
        try:
            for i in range(10):
                audit.append(team, "member_added", f"writer{n}", subject=str(i))
        except Exception as e:   # pragma: no cover - reported below
            errors.append(e)

    workers = [threading.Thread(target=write, args=(n,)) for n in range(4)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    assert errors == []
    assert [e.seq for e in audit.entries(team)] == list(range(1, 41))
    assert audit.verify_chain(team) == []


def test_an_entry_in_a_rolled_back_transaction_is_gone(team):
    with pytest.raises(RuntimeError):
        with accounts.connect() as conn:
            audit.append(team, "member_added", "alice", conn=conn)
            raise RuntimeError("the step failed")
    assert audit.entries(team) == []
    audit.append(team, "member_added", "alice")
    assert [e.seq for e in audit.entries(team)] == [1]
