"""Teams: several accounts working together, each member with a set of roles.

A team has its own random team_id. It scopes only what members share: requests,
approvals and the audit log (opscompanion/storage/audit.py). Each account keeps its own
tenant_id, so memory, conversations, the personal data vault and usage budgets stay
private even from teammates (tests/test_accounts.py pins that two accounts never share
a tenant).

An account is in at most one team. Roles are viewer, analyst, approver and admin; what
each one allows is in opscompanion/auth/rbac.py. Membership is read from Postgres on every
check and a disabled account has none, so its rights end at once.

Every change goes through the manage_team permission (admins). It is checked once
before the change, which records a refused attempt, and again inside the change's own
transaction, after the team's row is locked, so two admins can't race each other past
the last-admin rule. Each change and its audit entry are committed together: if the
audit write fails, the change isn't made. The one exception is bootstrap_team(), for
the admin scripts only, which creates a team with its first admin (actor audit.SYSTEM).
"""
import uuid
from dataclasses import dataclass

import psycopg

from opscompanion.auth import accounts, rbac
from opscompanion.storage import audit

MAX_NAME = 60

SCHEMA = """
CREATE TABLE IF NOT EXISTS app_teams (
    team_id     uuid PRIMARY KEY,
    name        text NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now()
);
-- One team per account: user_id is the key.
CREATE TABLE IF NOT EXISTS app_team_members (
    user_id     text PRIMARY KEY REFERENCES app_users (user_id),
    team_id     uuid NOT NULL REFERENCES app_teams (team_id),
    roles       text[] NOT NULL
                CHECK (cardinality(roles) > 0
                       AND roles <@ ARRAY['viewer', 'analyst', 'approver', 'admin']::text[]),
    added_at    timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS app_team_members_team ON app_team_members (team_id);
"""

# What admins (and the scripts) see. Same words whatever the cause, so no message
# says whether an account exists or which team it's in.
CANT_ADD = "This account can't be added to your team."
NOT_A_MEMBER = "No such member in your team."
NEED_AN_ADMIN = "Your team needs at least one admin."
CHOOSE_ROLES = "Choose at least one role: viewer, analyst, approver or admin."


class NotFound(LookupError):
    pass


@dataclass(frozen=True)
class Member:
    user_id: str
    team_id: str
    roles: frozenset[str]


def ensure_schema() -> None:
    accounts.ensure_schema()   # members reference app_users
    with accounts.connect() as conn:
        conn.execute(SCHEMA)
        audit.ensure_schema(conn)


def _roles(roles) -> list[str]:
    chosen = sorted(set(roles or ()))
    if not chosen or any(r not in rbac.ROLES for r in chosen):
        raise ValueError(CHOOSE_ROLES)
    return chosen


def _membership(conn, user_id: str) -> Member | None:
    row = conn.execute(
        "SELECT m.user_id, m.team_id, m.roles FROM app_team_members m "
        "JOIN app_users u USING (user_id) WHERE m.user_id = %s AND NOT u.disabled",
        (accounts.normalize_user_id(user_id),)).fetchone()
    return Member(row[0], str(row[1]), frozenset(row[2])) if row else None


def membership(user_id: str) -> Member | None:
    """The account's team and roles, read now; None if it has no team or is disabled."""
    with accounts.connect() as conn:
        return _membership(conn, user_id)


def members(team_id: str) -> list[Member]:
    """The team's enabled members, by user_id."""
    with accounts.connect() as conn:
        rows = conn.execute(
            "SELECT m.user_id, m.team_id, m.roles FROM app_team_members m "
            "JOIN app_users u USING (user_id) WHERE m.team_id = %s AND NOT u.disabled "
            "ORDER BY m.user_id", (str(team_id),)).fetchall()
    return [Member(r[0], str(r[1]), frozenset(r[2])) for r in rows]


def _admin_in_transaction(conn, actor: str, team_id: str) -> Member:
    """Lock the team, then check the actor again: their role may have changed since
    rbac.require ran."""
    conn.execute("SELECT 1 FROM app_teams WHERE team_id = %s FOR UPDATE", (team_id,))
    me = _membership(conn, actor)
    if me is None or me.team_id != team_id or not rbac.allowed(me.roles, "manage_team"):
        raise rbac.Forbidden()
    return me


def _enabled_admins(conn, team_id: str) -> int:
    return conn.execute(
        "SELECT count(*) FROM app_team_members m JOIN app_users u USING (user_id) "
        "WHERE m.team_id = %s AND 'admin' = ANY (m.roles) AND NOT u.disabled",
        (team_id,)).fetchone()[0]


def bootstrap_team(name: str, admin_user_id: str) -> str:
    """Admin scripts only: a new team whose first member is its admin. Returns team_id."""
    name = (name or "").strip()
    if not 1 <= len(name) <= MAX_NAME:
        raise ValueError(f"A team name needs 1 to {MAX_NAME} characters.")
    uid = accounts.normalize_user_id(admin_user_id)
    team_id = str(uuid.uuid4())
    with accounts.connect() as conn:
        ok = conn.execute(
            "SELECT 1 FROM app_users u WHERE u.user_id = %s AND NOT u.disabled "
            "AND NOT EXISTS (SELECT 1 FROM app_team_members m WHERE m.user_id = u.user_id)",
            (uid,)).fetchone()
        if not ok:
            raise ValueError(CANT_ADD)
        conn.execute("INSERT INTO app_teams (team_id, name) VALUES (%s, %s)", (team_id, name))
        conn.execute("INSERT INTO app_team_members (user_id, team_id, roles) VALUES (%s, %s, %s)",
                     (uid, team_id, ["admin"]))
        audit.append(team_id, "team_created", audit.SYSTEM, subject=team_id, conn=conn)
        audit.append(team_id, "member_added", audit.SYSTEM, subject=uid,
                     payload={"roles": ["admin"]}, conn=conn)
    return team_id


def add_member(actor: str, user_id: str, roles) -> Member:
    """The actor (an admin) adds an account with no team to their own team."""
    team_id = rbac.require(actor, "manage_team").team_id
    chosen = _roles(roles)
    uid = accounts.normalize_user_id(user_id)
    try:
        with accounts.connect() as conn:
            me = _admin_in_transaction(conn, actor, team_id)
            ok = conn.execute(
                "SELECT 1 FROM app_users u WHERE u.user_id = %s AND NOT u.disabled "
                "AND NOT EXISTS (SELECT 1 FROM app_team_members m WHERE m.user_id = u.user_id)",
                (uid,)).fetchone()
            if not ok:
                raise ValueError(CANT_ADD)
            conn.execute("INSERT INTO app_team_members (user_id, team_id, roles) VALUES (%s, %s, %s)",
                         (uid, team_id, chosen))
            audit.append(team_id, "member_added", me.user_id, subject=uid,
                         payload={"roles": chosen}, conn=conn)
    except psycopg.errors.UniqueViolation:   # added to a team by someone else meanwhile
        raise ValueError(CANT_ADD) from None
    return Member(uid, team_id, frozenset(chosen))


def set_roles(actor: str, user_id: str, roles) -> Member:
    """The actor (an admin) replaces a member's roles. The team keeps at least one
    enabled admin."""
    team_id = rbac.require(actor, "manage_team").team_id
    chosen = _roles(roles)
    uid = accounts.normalize_user_id(user_id)
    with accounts.connect() as conn:
        me = _admin_in_transaction(conn, actor, team_id)
        row = conn.execute("SELECT roles FROM app_team_members WHERE user_id = %s AND team_id = %s",
                           (uid, team_id)).fetchone()
        if row is None:
            raise NotFound(NOT_A_MEMBER)
        old = sorted(row[0])
        conn.execute("UPDATE app_team_members SET roles = %s WHERE user_id = %s", (chosen, uid))
        if _enabled_admins(conn, team_id) == 0:
            raise ValueError(NEED_AN_ADMIN)      # rolls the change back
        audit.append(team_id, "roles_changed", me.user_id, subject=uid,
                     payload={"old": old, "new": chosen}, conn=conn)
    return Member(uid, team_id, frozenset(chosen))


def remove_member(actor: str, user_id: str) -> None:
    """The actor (an admin) takes a member out of their team. The team keeps at least
    one enabled admin."""
    team_id = rbac.require(actor, "manage_team").team_id
    uid = accounts.normalize_user_id(user_id)
    with accounts.connect() as conn:
        me = _admin_in_transaction(conn, actor, team_id)
        row = conn.execute("DELETE FROM app_team_members WHERE user_id = %s AND team_id = %s "
                           "RETURNING roles", (uid, team_id)).fetchone()
        if row is None:
            raise NotFound(NOT_A_MEMBER)
        if _enabled_admins(conn, team_id) == 0:
            raise ValueError(NEED_AN_ADMIN)
        audit.append(team_id, "member_removed", me.user_id, subject=uid,
                     payload={"roles": sorted(row[0])}, conn=conn)
