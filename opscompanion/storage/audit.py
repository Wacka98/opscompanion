"""Audit log: every step of a team's actions, in order, and hard to change afterwards.

One table, app_action_log. Each entry belongs to one team and has that team's next
sequence number and a SHA-256 hash of its own content plus the previous entry's hash,
so each team's entries form a chain:

  * The database refuses UPDATE, DELETE and TRUNCATE on the table, through triggers
    that bind a superuser too. Only the table's owner can switch them off, and then the
    chain still shows the change.
  * verify_chain() recomputes every hash and reports the entries that don't match. An
    edited, removed or reordered entry is caught. Removing the *newest* entries leaves a
    shorter chain that still checks out; catching that would need the latest hash kept
    somewhere else (not done).

What goes in: an event from EVENTS, the actor (a user_id, or SYSTEM for the admin
scripts), a subject (the member, request or draft the event is about) and a small
payload of IDs, codes, numbers and flags. Free text never goes in: each string is
capped at MAX_STRING characters, and floats are refused (keep money and rates as text),
so the hash computed now is the one computed from the stored row later. Erasing a
user's personal data never has to touch this log.

append() locks the team's row, so two writers in one team can't take the same sequence
number. Given the caller's connection, it writes inside the caller's transaction, so
the step and its entry are committed together or not at all. It raises on any failure,
and the step must fail with it: the action path fails closed, unlike the answer
guardrails, which never block an answer.

Reading the log is not permission-checked here; callers check first (rbac, view_audit).
The command line below is for admins on the server:

    uv run python -m opscompanion.storage.audit verify      # check every team's chain
"""
import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone

import psycopg
from psycopg.types.json import Jsonb

from opscompanion.auth import accounts

SYSTEM = "(system)"     # the admin scripts; parentheses can't appear in a user_id
GENESIS = "0" * 64      # prev_hash of a team's first entry
MAX_STRING = 200
MAX_ACTOR = 64

EVENTS = frozenset({
    "team_created",        # bootstrap_team, by SYSTEM
    "member_added",        # payload: roles
    "roles_changed",       # payload: old, new
    "member_removed",      # payload: roles
    "permission_refused",  # subject: the permission; payload: other_team
    "request_proposed",    # a checked request saved; payload: its fields, price as text
    "request_refused",     # the checks or the store refused it; payload: problems (codes)
    "request_expired",     # by SYSTEM, when its time ran out
    "request_approved",    # payload: number and what was approved, price and total as text
    "request_rejected",    # payload: number, reason (a code from the fixed list), note (masked)
    "request_withdrawn",   # by whoever asked for it; payload: number
    "decision_refused",    # approve, reject or withdraw refused; subject: the action; payload: problem
    "draft_written",       # a draft order saved for an approved request; payload: number, source, language, attempts, tokens
    "draft_checked",       # the saved draft matched the request; payload: number, passed, problems
    "draft_refused",       # preparing a draft refused; subject: prepare_draft; payload: problem
})

SCHEMA = """
CREATE TABLE IF NOT EXISTS app_action_log (
    team_id     uuid NOT NULL REFERENCES app_teams (team_id),
    seq         bigint NOT NULL,
    at          timestamptz NOT NULL,
    event       text NOT NULL,
    actor       text NOT NULL,
    subject     text NOT NULL DEFAULT '',
    payload     jsonb NOT NULL DEFAULT '{}'::jsonb,
    prev_hash   text NOT NULL,
    hash        text NOT NULL,
    PRIMARY KEY (team_id, seq)
);
CREATE OR REPLACE FUNCTION app_action_log_append_only() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'app_action_log is append-only';
END $$;
CREATE OR REPLACE TRIGGER app_action_log_no_change
    BEFORE UPDATE OR DELETE ON app_action_log
    FOR EACH ROW EXECUTE FUNCTION app_action_log_append_only();
CREATE OR REPLACE TRIGGER app_action_log_no_truncate
    BEFORE TRUNCATE ON app_action_log
    FOR EACH STATEMENT EXECUTE FUNCTION app_action_log_append_only();
"""


@dataclass(frozen=True)
class Entry:
    team_id: str
    seq: int
    at: datetime
    event: str
    actor: str
    subject: str
    payload: dict
    prev_hash: str
    hash: str


def ensure_schema(conn: psycopg.Connection | None = None) -> None:
    """Needs app_teams (teams.ensure_schema creates both, in order)."""
    if conn is not None:
        conn.execute(SCHEMA)
        return
    with accounts.connect() as c:
        c.execute(SCHEMA)


def _check_value(value, where: str) -> None:
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, float):
        raise ValueError(f"{where}: floats are not allowed (keep money and rates as text)")
    if isinstance(value, str):
        if len(value) > MAX_STRING:
            raise ValueError(f"{where}: longer than {MAX_STRING} characters (no free text in the log)")
        return
    if isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            _check_value(v, f"{where}[{i}]")
        return
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError(f"{where}: keys must be text")
            _check_value(v, f"{where}.{k}")
        return
    raise ValueError(f"{where}: {type(value).__name__} is not allowed")


def entry_hash(team_id: str, seq: int, at: datetime, event: str, actor: str,
               subject: str, payload: dict, prev_hash: str) -> str:
    """SHA-256 over one entry in canonical JSON (sorted keys, UTC time)."""
    body = json.dumps({
        "team_id": str(team_id), "seq": seq, "at": at.astimezone(timezone.utc).isoformat(),
        "event": event, "actor": actor, "subject": subject, "payload": payload,
        "prev_hash": prev_hash,
    }, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _append(conn, team_id: str, event: str, actor: str, subject: str, payload: dict) -> Entry:
    if conn.execute("SELECT 1 FROM app_teams WHERE team_id = %s FOR UPDATE",
                    (team_id,)).fetchone() is None:
        raise LookupError("no such team")
    last = conn.execute("SELECT seq, hash FROM app_action_log WHERE team_id = %s "
                        "ORDER BY seq DESC LIMIT 1", (team_id,)).fetchone()
    seq, prev = (last[0] + 1, last[1]) if last else (1, GENESIS)
    at = datetime.now(timezone.utc)
    h = entry_hash(team_id, seq, at, event, actor, subject, payload, prev)
    conn.execute(
        "INSERT INTO app_action_log (team_id, seq, at, event, actor, subject, payload, prev_hash, hash) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
        (team_id, seq, at, event, actor, subject, Jsonb(payload), prev, h))
    return Entry(team_id, seq, at, event, actor, subject, payload, prev, h)


def append(team_id: str, event: str, actor: str, subject: str = "", payload: dict | None = None,
           conn: psycopg.Connection | None = None) -> Entry:
    """Add one entry to a team's log. With conn, inside the caller's transaction;
    without, in its own. Raises on a bad entry, an unknown team or a database error."""
    if event not in EVENTS:
        raise ValueError(f"unknown audit event {event!r}")
    if not actor or len(actor) > MAX_ACTOR:
        raise ValueError("actor must be a user_id or SYSTEM")
    _check_value(subject, "subject")
    payload = dict(payload or {})
    _check_value(payload, "payload")
    payload = json.loads(json.dumps(payload))   # tuples become lists, as stored
    team_id = str(team_id)
    if conn is not None:
        return _append(conn, team_id, event, actor, subject or "", payload)
    with accounts.connect() as c:
        return _append(c, team_id, event, actor, subject or "", payload)


def entries(team_id: str) -> list[Entry]:
    """One team's log, oldest first."""
    with accounts.connect() as conn:
        rows = conn.execute(
            "SELECT team_id, seq, at, event, actor, subject, payload, prev_hash, hash "
            "FROM app_action_log WHERE team_id = %s ORDER BY seq", (str(team_id),)).fetchall()
    return [Entry(str(r[0]), r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]) for r in rows]


def verify_chain(team_id: str) -> list[str]:
    """Problems with one team's chain, as short messages; [] if it checks out."""
    problems, prev, expected = [], GENESIS, 1
    for e in entries(team_id):
        if e.seq != expected:
            problems.append(f"entries {expected} to {e.seq - 1} are missing")
        if e.prev_hash != prev:
            problems.append(f"entry {e.seq} doesn't follow the entry before it")
        if entry_hash(e.team_id, e.seq, e.at, e.event, e.actor, e.subject, e.payload,
                      e.prev_hash) != e.hash:
            problems.append(f"entry {e.seq} was changed after it was written")
        prev, expected = e.hash, e.seq + 1
    return problems


def main(argv: list[str]) -> int:
    if argv != ["verify"]:
        print(__doc__.rsplit("\n\n", 1)[-1].strip())
        return 2
    with accounts.connect() as conn:
        teams = [str(r[0]) for r in conn.execute("SELECT team_id FROM app_teams ORDER BY created_at")]
    bad = 0
    for team_id in teams:
        problems = verify_chain(team_id)
        bad += bool(problems)
        print(f"{team_id}: {'OK' if not problems else '; '.join(problems)}")
    print(f"{len(teams)} team(s), {bad} with problems")
    return 1 if bad else 0


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    sys.exit(main(sys.argv[1:]))
