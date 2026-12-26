"""Teams, roles and permission checks against a real Postgres: who may change a team,
the last-admin rule, roles read fresh on every check, disabled accounts, refusals in
the audit log, and teammates keeping their own tenant.

Each test uses its own throwaway schema. Needs DATABASE_URL (or TEST_DATABASE_URL);
skipped without one, unless REQUIRE_POSTGRES=1 (CI), where a missing database is a
failure.
"""
import os
import uuid

import psycopg
import pytest

from opscompanion.auth import accounts, rbac, teams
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


@pytest.fixture
def users():
    return {u: accounts.create_user(u, f"password-{u}") for u in ("alice", "bob", "carol", "dana")}


@pytest.fixture
def team(users):
    """alice is the admin; bob is an approver."""
    team_id = teams.bootstrap_team("Demo team", "alice")
    teams.add_member("alice", "bob", ["approver"])
    return team_id


def _events(team_id):
    return [(e.event, e.actor, e.subject) for e in audit.entries(team_id)]


def _disable(user_id):
    with accounts.connect() as conn:
        conn.execute("UPDATE app_users SET disabled = true WHERE user_id = %s", (user_id,))


# ---------- creating a team and adding members ----------
def test_bootstrap_makes_the_first_admin(users):
    team_id = teams.bootstrap_team("  Demo team ", "Alice")
    assert teams.membership("alice") == teams.Member("alice", team_id, frozenset({"admin"}))
    assert _events(team_id) == [("team_created", audit.SYSTEM, team_id),
                                ("member_added", audit.SYSTEM, "alice")]


def test_admin_adds_a_member_and_it_is_audited(team):
    assert teams.membership("bob") == teams.Member("bob", team, frozenset({"approver"}))
    assert _events(team)[-1] == ("member_added", "alice", "bob")
    assert audit.entries(team)[-1].payload == {"roles": ["approver"]}
    assert [m.user_id for m in teams.members(team)] == ["alice", "bob"]


def test_teammates_keep_their_own_tenant(users, team):
    """Joining a team shares no memory, conversations or budgets: the tenant is unchanged."""
    assert accounts.authenticate("alice", "password-alice").tenant_id == users["alice"].tenant_id
    assert accounts.authenticate("bob", "password-bob").tenant_id == users["bob"].tenant_id
    assert users["alice"].tenant_id != users["bob"].tenant_id


def test_cant_add_gives_one_answer_whatever_the_reason(users, team):
    other = teams.bootstrap_team("Other team", "dana")
    for target in ("nobody", "dana", "bob"):      # unknown, in another team, already here
        with pytest.raises(ValueError, match=teams.CANT_ADD):
            teams.add_member("alice", target, ["viewer"])
    _disable("carol")
    with pytest.raises(ValueError, match=teams.CANT_ADD):
        teams.add_member("alice", "carol", ["viewer"])
    assert teams.membership("dana").team_id == other


@pytest.mark.parametrize("roles", [[], ["superuser"], ["viewer", "root"]])
def test_roles_must_be_the_agreed_ones(team, roles):
    with pytest.raises(ValueError, match="Choose at least one role"):
        teams.add_member("alice", "carol", roles)
    assert teams.membership("carol") is None


def test_the_database_refuses_an_unknown_role_too(team):
    with pytest.raises(psycopg.errors.CheckViolation):
        with accounts.connect() as conn:
            conn.execute("UPDATE app_team_members SET roles = %s WHERE user_id = 'bob'", (["superuser"],))


def test_one_team_per_account_in_the_database(team, users):
    other = teams.bootstrap_team("Other team", "dana")
    with pytest.raises(psycopg.errors.UniqueViolation):
        with accounts.connect() as conn:
            conn.execute("INSERT INTO app_team_members (user_id, team_id, roles) VALUES ('bob', %s, %s)",
                         (other, ["viewer"]))


# ---------- who may change a team ----------
@pytest.mark.parametrize("roles", [["viewer"], ["analyst"], ["approver"], ["analyst", "approver"]])
def test_only_admins_change_a_team(team, roles):
    teams.add_member("alice", "carol", roles)
    for change in (lambda: teams.add_member("carol", "dana", ["viewer"]),
                   lambda: teams.set_roles("carol", "bob", ["admin"]),
                   lambda: teams.set_roles("carol", "carol", ["admin"]),
                   lambda: teams.remove_member("carol", "bob")):
        with pytest.raises(rbac.Forbidden):
            change()
    assert teams.membership("dana") is None
    assert teams.membership("bob").roles == {"approver"}
    assert teams.membership("carol").roles == set(roles)
    refused = [e for e in audit.entries(team) if e.event == "permission_refused"]
    assert [(e.actor, e.subject, e.payload) for e in refused] == \
        [("carol", "manage_team", {"other_team": False})] * 4


def test_no_team_no_rights_and_nothing_recorded(team):
    with pytest.raises(rbac.Forbidden):
        teams.add_member("carol", "dana", ["viewer"])
    with pytest.raises(rbac.Forbidden):
        rbac.require("nobody-at-all", "view_requests")
    assert not any(e.event == "permission_refused" for e in audit.entries(team))


def test_an_admin_cant_touch_another_teams_members(team, users):
    teams.bootstrap_team("Other team", "dana")
    with pytest.raises(teams.NotFound, match=teams.NOT_A_MEMBER):
        teams.set_roles("dana", "bob", ["viewer"])
    with pytest.raises(teams.NotFound, match=teams.NOT_A_MEMBER):
        teams.remove_member("dana", "bob")
    with pytest.raises(teams.NotFound, match=teams.NOT_A_MEMBER):
        teams.set_roles("dana", "no-such-user", ["viewer"])    # same answer as for bob
    assert teams.membership("bob").roles == {"approver"}


def test_require_in_another_team_is_refused_and_recorded(team, users):
    other = teams.bootstrap_team("Other team", "dana")
    with pytest.raises(rbac.Forbidden):
        rbac.require("bob", "approve", team_id=other)
    assert rbac.require("bob", "approve", team_id=team).user_id == "bob"
    last = audit.entries(team)[-1]
    assert (last.event, last.actor, last.payload) == ("permission_refused", "bob", {"other_team": True})
    assert not any(e.actor == "bob" for e in audit.entries(other))   # nothing lands in their log


# ---------- roles change at once ----------
def test_a_removed_role_applies_at_once(team):
    assert rbac.require("bob", "approve").user_id == "bob"
    teams.set_roles("alice", "bob", ["viewer"])
    with pytest.raises(rbac.Forbidden):
        rbac.require("bob", "approve")
    last = audit.entries(team)[-1]
    assert (last.event, last.subject, last.payload) == \
        ("permission_refused", "approve", {"other_team": False})
    changed = [e for e in audit.entries(team) if e.event == "roles_changed"][-1]
    assert changed.payload == {"old": ["approver"], "new": ["viewer"]}


def test_a_removed_member_has_no_rights(team):
    teams.remove_member("alice", "bob")
    assert teams.membership("bob") is None
    with pytest.raises(rbac.Forbidden):
        rbac.require("bob", "view_requests")
    assert _events(team)[-1] == ("member_removed", "alice", "bob")


def test_a_disabled_account_has_no_membership(team):
    _disable("bob")
    assert teams.membership("bob") is None
    with pytest.raises(rbac.Forbidden):
        rbac.require("bob", "approve")
    assert [m.user_id for m in teams.members(team)] == ["alice"]


# ---------- the last admin ----------
def test_the_last_admin_stays(team):
    with pytest.raises(ValueError, match=teams.NEED_AN_ADMIN):
        teams.set_roles("alice", "alice", ["analyst"])
    with pytest.raises(ValueError, match=teams.NEED_AN_ADMIN):
        teams.remove_member("alice", "alice")
    assert teams.membership("alice").roles == {"admin"}
    assert not any(e.event in ("roles_changed", "member_removed") for e in audit.entries(team))


def test_a_disabled_admin_doesnt_count(team):
    teams.add_member("alice", "carol", ["admin"])
    _disable("carol")
    with pytest.raises(ValueError, match=teams.NEED_AN_ADMIN):
        teams.set_roles("alice", "alice", ["analyst"])


def test_with_a_second_admin_the_first_may_step_down(team):
    teams.set_roles("alice", "bob", ["approver", "admin"])
    teams.set_roles("alice", "alice", ["analyst"])
    assert teams.membership("alice").roles == {"analyst"}
    with pytest.raises(rbac.Forbidden):        # no longer an admin
        teams.add_member("alice", "carol", ["viewer"])
    teams.add_member("bob", "carol", ["viewer"])
    assert teams.membership("carol").roles == {"viewer"}


# ---------- every change is audited, or not made ----------
def test_a_change_isnt_made_if_its_audit_entry_fails(team, monkeypatch):
    real = audit._append

    def failing(conn, team_id, event, *args):
        if event in ("member_added", "roles_changed", "member_removed"):
            raise psycopg.OperationalError("audit table unavailable")
        return real(conn, team_id, event, *args)

    monkeypatch.setattr(audit, "_append", failing)
    with pytest.raises(psycopg.OperationalError):
        teams.add_member("alice", "carol", ["viewer"])
    with pytest.raises(psycopg.OperationalError):
        teams.set_roles("alice", "bob", ["viewer"])
    with pytest.raises(psycopg.OperationalError):
        teams.remove_member("alice", "bob")
    assert teams.membership("carol") is None
    assert teams.membership("bob").roles == {"approver"}
    monkeypatch.setattr(audit, "_append", real)
    assert audit.verify_chain(team) == []


def test_a_refusal_stands_even_if_it_cant_be_recorded(team, monkeypatch):
    def failing(*args, **kwargs):
        raise psycopg.OperationalError("audit table unavailable")

    monkeypatch.setattr(audit, "append", failing)
    with pytest.raises(rbac.Forbidden):
        rbac.require("bob", "manage_team")


def test_the_teams_chain_checks_out(team):
    teams.add_member("alice", "carol", ["analyst"])
    teams.set_roles("alice", "carol", ["analyst", "viewer"])
    teams.remove_member("alice", "carol")
    assert audit.verify_chain(team) == []


# ---------- the seed script ----------
def _seed_script():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "scripts" / "seed_teams.py"
    spec = importlib.util.spec_from_file_location("seed_teams", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_seed_script_builds_the_demo_team_through_the_checks(users, capsys):
    seed = _seed_script()
    assert seed.main([]) == 0
    team_id = teams.membership("alice").team_id
    assert {m.user_id: m.roles for m in teams.members(team_id)} == {
        "alice": {"admin", "analyst"}, "bob": {"approver"}, "carol": {"viewer"}}
    assert [e.actor for e in audit.entries(team_id)] == [audit.SYSTEM, audit.SYSTEM, "alice", "alice", "alice"]
    assert audit.verify_chain(team_id) == []
    assert seed.main([]) == 0                       # a second run changes nothing
    assert "already in a team" in capsys.readouterr().out
    assert len(audit.entries(team_id)) == 5


def test_seed_script_needs_the_admins_account(users, capsys):
    assert _seed_script().main(["--name", "Ops", "--admin", "nobody"]) == 1
    assert "seed_users.py nobody" in capsys.readouterr().out
