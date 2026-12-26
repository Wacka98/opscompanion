"""Requests in Postgres (app_requests), scoped to a team.

A request is created only from a checked Proposal (actions/checks.py), by a member who
may propose, read again inside the transaction after the team's row is locked. Each
request gets the team's next number ("Request 12" is what people see), waits for
approval for ACTION_REQUEST_HOURS (24 by default), and is written to the audit log in the
same transaction: if the audit write fails, there is no request.

Rules the database also enforces:
  * one waiting request per (team, product, seller): a unique index on pending rows
  * IDs and the category are plain identifiers, quantity >= 1, price > 0
  * whoever decides a request isn't the person who proposed it (a CHECK)
  * a trigger on every UPDATE (app_requests_guard), so a mistake in the app can't
    get round the rules in actions/decide.py:
      - what a request asks for (team, number, who asked, category, product, seller,
        quantity, price, evidence) never changes after it is saved
      - only a waiting request changes, and only once: to approved, rejected,
        withdrawn or expired
      - approved or rejected needs who decided and when; the decider must be an
        approver in the same team whose account isn't disabled, at that moment
      - nothing is approved after its time has run out
      - a rejection has a reason from the fixed list; withdrawn and expired have no decider
    The guard's refusals are check violations, like the CHECKs. Timestamps other than
    decided_at aren't guarded (the app never changes them; tests age requests that way).

A team may create ACTION_DAILY_REQUESTS (20 by default) a day, counted in Postgres
under the same lock, so the count is exact and fails with the database, not open.
Before each new request, waiting requests past their time are marked expired, each with
an audit entry.

Reading is not permission-checked here: callers check first (rbac, view_requests).
"""
import os
import uuid
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from psycopg.types.json import Jsonb

from opscompanion.auth import accounts, rbac, teams
from opscompanion.storage import audit
from opscompanion.actions.checks import Problem, Proposal

EXPIRY_HOURS = int(os.getenv("ACTION_REQUEST_HOURS", "24"))
DAILY_LIMIT = int(os.getenv("ACTION_DAILY_REQUESTS", "20"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS app_requests (
    request_id   uuid PRIMARY KEY,
    team_id      uuid NOT NULL REFERENCES app_teams (team_id),
    number       integer NOT NULL,
    kind         text NOT NULL CHECK (kind IN ('reorder')),
    status       text NOT NULL DEFAULT 'pending'
                 CHECK (status IN ('pending', 'approved', 'rejected', 'withdrawn', 'expired')),
    proposed_by  text NOT NULL REFERENCES app_users (user_id),
    proposed_at  timestamptz NOT NULL DEFAULT now(),
    expires_at   timestamptz NOT NULL,
    category     text NOT NULL CHECK (category ~ '^[a-z0-9_]{1,64}$'),
    product_id   text NOT NULL CHECK (product_id ~ '^[A-Za-z0-9_-]{1,64}$'),
    seller_id    text NOT NULL CHECK (seller_id ~ '^[A-Za-z0-9_-]{1,64}$'),
    quantity     integer NOT NULL CHECK (quantity >= 1),
    unit_price   numeric(12, 2) NOT NULL CHECK (unit_price > 0),
    evidence     jsonb NOT NULL,
    decided_by   text REFERENCES app_users (user_id),
    decided_at   timestamptz,
    UNIQUE (team_id, number),
    CHECK (decided_by IS NULL OR decided_by <> proposed_by)
);
CREATE UNIQUE INDEX IF NOT EXISTS app_requests_one_waiting
    ON app_requests (team_id, product_id, seller_id) WHERE status = 'pending';
ALTER TABLE app_requests
    ADD COLUMN IF NOT EXISTS decision_reason text
        CHECK (decision_reason IN ('quantity', 'seller', 'price', 'not_needed', 'other')),
    ADD COLUMN IF NOT EXISTS decision_note text
        CHECK (char_length(decision_note) <= 200);
CREATE OR REPLACE FUNCTION app_requests_guard() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        IF OLD.status <> 'pending' THEN
            RAISE EXCEPTION 'request % is decided and stays on record', OLD.number
                USING ERRCODE = 'check_violation';
        END IF;
        RETURN OLD;
    END IF;
    IF TG_OP = 'INSERT' THEN
        IF NEW.status <> 'pending' OR NEW.decided_by IS NOT NULL OR NEW.decided_at IS NOT NULL
           OR NEW.decision_reason IS NOT NULL OR NEW.decision_note IS NOT NULL THEN
            RAISE EXCEPTION 'a request starts undecided' USING ERRCODE = 'check_violation';
        END IF;
        IF NOT EXISTS (SELECT 1 FROM app_team_members m JOIN app_users u USING (user_id)
                       WHERE m.user_id = NEW.proposed_by AND m.team_id = NEW.team_id
                         AND 'analyst' = ANY (m.roles) AND NOT u.disabled) THEN
            RAISE EXCEPTION 'only an analyst in the team asks' USING ERRCODE = 'check_violation';
        END IF;
        RETURN NEW;
    END IF;
    IF NEW.expires_at > OLD.expires_at OR NEW.proposed_at > OLD.proposed_at THEN
        RAISE EXCEPTION 'a request never gets more time' USING ERRCODE = 'check_violation';
    END IF;
    IF (NEW.request_id, NEW.team_id, NEW.number, NEW.kind, NEW.proposed_by, NEW.category,
        NEW.product_id, NEW.seller_id, NEW.quantity, NEW.unit_price, NEW.evidence)
       IS DISTINCT FROM
       (OLD.request_id, OLD.team_id, OLD.number, OLD.kind, OLD.proposed_by, OLD.category,
        OLD.product_id, OLD.seller_id, OLD.quantity, OLD.unit_price, OLD.evidence) THEN
        RAISE EXCEPTION 'a request never changes what it asks for' USING ERRCODE = 'check_violation';
    END IF;
    IF NEW.status IS DISTINCT FROM OLD.status
       OR (NEW.decided_by, NEW.decided_at, NEW.decision_reason, NEW.decision_note)
          IS DISTINCT FROM (OLD.decided_by, OLD.decided_at, OLD.decision_reason, OLD.decision_note) THEN
        IF OLD.status <> 'pending' THEN
            RAISE EXCEPTION 'request % is already decided', OLD.number USING ERRCODE = 'check_violation';
        END IF;
        IF NEW.status IN ('approved', 'rejected') THEN
            IF NEW.decided_by IS NULL OR NEW.decided_at IS NULL THEN
                RAISE EXCEPTION 'a decision needs who and when' USING ERRCODE = 'check_violation';
            END IF;
            IF NOT EXISTS (SELECT 1 FROM app_team_members m JOIN app_users u USING (user_id)
                           WHERE m.user_id = NEW.decided_by AND m.team_id = OLD.team_id
                             AND 'approver' = ANY (m.roles) AND NOT u.disabled) THEN
                RAISE EXCEPTION 'only an approver in the team decides' USING ERRCODE = 'check_violation';
            END IF;
        ELSIF NEW.decided_by IS NOT NULL OR NEW.decision_reason IS NOT NULL THEN
            RAISE EXCEPTION 'withdrawn and expired have no decider' USING ERRCODE = 'check_violation';
        END IF;
        IF NEW.status = 'approved' AND now() >= OLD.expires_at THEN
            RAISE EXCEPTION 'request % is out of date', OLD.number USING ERRCODE = 'check_violation';
        END IF;
        IF NEW.status = 'rejected' AND NEW.decision_reason IS NULL THEN
            RAISE EXCEPTION 'a rejection needs a reason' USING ERRCODE = 'check_violation';
        END IF;
        IF NEW.status <> 'rejected' AND NEW.decision_reason IS NOT NULL THEN
            RAISE EXCEPTION 'only a rejection has a reason' USING ERRCODE = 'check_violation';
        END IF;
    END IF;
    RETURN NEW;
END $$;
CREATE OR REPLACE TRIGGER app_requests_guard
    BEFORE INSERT OR UPDATE OR DELETE ON app_requests FOR EACH ROW EXECUTE FUNCTION app_requests_guard();
"""

_COLUMNS = ("request_id, team_id, number, status, proposed_by, proposed_at, expires_at, "
            "category, product_id, seller_id, quantity, unit_price, evidence, "
            "decided_by, decided_at, decision_reason, decision_note")
# The same, with a waiting request past its time shown as expired.
_SHOWN_COLUMNS = _COLUMNS.replace(
    "status", "CASE WHEN status = 'pending' AND expires_at <= now() THEN 'expired' ELSE status END", 1)


class Refused(Exception):
    def __init__(self, problem: Problem):
        super().__init__(problem.code)
        self.problem = problem


@dataclass(frozen=True)
class Request:
    request_id: str
    team_id: str
    number: int
    status: str
    proposed_by: str
    proposed_at: datetime
    expires_at: datetime
    category: str
    product_id: str
    seller_id: str
    quantity: int
    unit_price: Decimal
    evidence: dict
    decided_by: str | None = None
    decided_at: datetime | None = None
    decision_reason: str | None = None
    decision_note: str | None = None

    @property
    def total(self) -> Decimal:
        return self.unit_price * self.quantity


def ensure_schema() -> None:
    teams.ensure_schema()   # accounts, teams and the audit log first
    with accounts.connect() as conn:
        conn.execute(SCHEMA)


def _request(row) -> Request:
    return Request(str(row[0]), str(row[1]), *row[2:])


def expire_due(conn, team_id: str) -> None:
    due = conn.execute("UPDATE app_requests SET status = 'expired' WHERE team_id = %s "
                       "AND status = 'pending' AND expires_at <= now() RETURNING number",
                       (team_id,)).fetchall()
    for (number,) in sorted(due):
        audit.append(team_id, "request_expired", audit.SYSTEM, subject=f"request {number}",
                     payload={"number": number}, conn=conn)


def create(member: teams.Member, proposal: Proposal) -> Request:
    """Save a checked proposal as a waiting request, or raise Refused."""
    team_id = member.team_id
    with accounts.connect() as conn:
        conn.execute("SELECT 1 FROM app_teams WHERE team_id = %s FOR UPDATE", (team_id,))
        me = teams._membership(conn, member.user_id)   # roles may have changed since the check
        if me is None or me.team_id != team_id or not rbac.allowed(me.roles, "propose"):
            raise Refused(Problem("not_allowed"))
        expire_due(conn, team_id)
        today = conn.execute(
            "SELECT count(*) FROM app_requests WHERE team_id = %s "
            "AND proposed_at >= date_trunc('day', now() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC'",
            (team_id,)).fetchone()[0]
        if today >= DAILY_LIMIT:
            raise Refused(Problem("daily_limit", {"limit": DAILY_LIMIT}))
        waiting = conn.execute(
            "SELECT number FROM app_requests WHERE team_id = %s AND status = 'pending' "
            "AND product_id = %s AND seller_id = %s",
            (team_id, proposal.product_id, proposal.seller_id)).fetchone()
        if waiting:
            raise Refused(Problem("duplicate", {"number": waiting[0]}))
        number = conn.execute("SELECT coalesce(max(number), 0) + 1 FROM app_requests WHERE team_id = %s",
                              (team_id,)).fetchone()[0]
        row = conn.execute(
            f"INSERT INTO app_requests (request_id, team_id, number, kind, proposed_by, expires_at, "
            f"category, product_id, seller_id, quantity, unit_price, evidence) "
            f"VALUES (%s, %s, %s, 'reorder', %s, now() + make_interval(hours => %s), "
            f"%s, %s, %s, %s, %s, %s) RETURNING {_COLUMNS}",
            (str(uuid.uuid4()), team_id, number, me.user_id, EXPIRY_HOURS,
             proposal.category, proposal.product_id, proposal.seller_id, proposal.quantity,
             proposal.unit_price, Jsonb(proposal.evidence))).fetchone()
        audit.append(team_id, "request_proposed", me.user_id, subject=f"request {number}", payload={
            "number": number, "kind": "reorder", "category": proposal.category,
            "product_id": proposal.product_id, "seller_id": proposal.seller_id,
            "quantity": proposal.quantity, "unit_price": str(proposal.unit_price),
            "recommended_qty": proposal.recommended_qty, "confidence": proposal.confidence,
            "source_ref": proposal.source_ref}, conn=conn)
    return _request(row)


def list_requests(team_id: str, limit: int = 20) -> list[Request]:
    """The team's newest requests. A waiting request past its time shows as expired."""
    with accounts.connect() as conn:
        rows = conn.execute(
            f"SELECT {_SHOWN_COLUMNS} FROM app_requests WHERE team_id = %s ORDER BY number DESC LIMIT %s",
            (str(team_id), limit)).fetchall()
    return [_request(r) for r in rows]
