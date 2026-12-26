"""The eval's team for ACTION_PROPOSALS sweeps.

start() creates a throwaway Postgres schema (DATABASE_URL) holding a team with an
analyst (eval-analyst) and an approver, points the app's account connections at it, and
signs in as the analyst for this context, so the agent is offered propose_reorder just
as an analyst in the app is. reset() clears the requests before each run, because a
request left from an earlier run would make the same proposal a duplicate (the audit
log is kept). stop() drops the schema. Nothing touches the app's own tables.
"""
import secrets
import uuid

import psycopg

from opscompanion.auth import accounts, teams
from opscompanion.actions import actor, store

ANALYST, APPROVER = "eval-analyst", "eval-approver"
_schema: str | None = None


def start() -> str:
    global _schema
    url = accounts.database_url()
    _schema = f"eval_actions_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(f'CREATE SCHEMA "{_schema}"')
    accounts.connect = lambda: psycopg.connect(url, options=f"-c search_path={_schema}")
    store.ensure_schema()
    for user in (ANALYST, APPROVER):
        accounts.create_user(user, secrets.token_urlsafe(16))
    teams.bootstrap_team("Eval team", ANALYST)
    teams.set_roles(ANALYST, ANALYST, ["admin", "analyst"])
    teams.add_member(ANALYST, APPROVER, ["approver"])
    actor.use_actor(ANALYST)
    return _schema


def reset() -> None:
    with accounts.connect() as conn:
        conn.execute("DELETE FROM app_requests")


def stop() -> None:
    if _schema:
        with psycopg.connect(accounts.database_url(), autocommit=True) as conn:
            conn.execute(f'DROP SCHEMA "{_schema}" CASCADE')
