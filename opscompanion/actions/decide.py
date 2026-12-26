"""Approving, rejecting and withdrawing requests: the only code that decides one.

approve(user_id, request_id)                   an approver in the team, never on their own request
reject(user_id, request_id, reason, note="")   the same, with a reason from rules.REASONS
withdraw(user_id, request_id)                  whoever asked for it, while it's waiting

Each runs in one transaction:
  1. read the member's team, lock the team's row (the same lock store.create takes, so a
     decision and a new request never interleave), and read the member again under it:
     a role removed a moment ago counts at once
  2. read the request by its ID within that team only, locked: another team's request is
     "not found", exactly like one that doesn't exist
  3. rules.decision_problem or rules.withdraw_problem, with the database's clock
  4. approve only: the sales data must be the version the request was checked against
     (evidence.data_version), or its figures may no longer hold
  5. the change and its audit entry, together: if the audit write fails, nothing changes

A request found out of date is marked expired (with its audit entry) as the refusal is
given. Every refusal of a member of a team is audited as decision_refused, on its own
connection after the transaction, so the entry stays even though nothing changed; the
refusal is raised as Refused with a code from rules.MESSAGES.

The database's guard on app_requests (actions/store.py) checks the same rules again,
so a mistake here fails as a database error, not as a wrong decision.

The rejection note is free text from a person: whitespace is collapsed, control
characters dropped, email addresses, tax IDs and phone numbers masked, and it is cut to
NOTE_MAX characters. It is shown to the team and kept in the audit log; nothing passes
it to a model.
"""
import re
import uuid

from opscompanion.auth import accounts, teams
from opscompanion.storage import audit
from opscompanion.actions import evidence, rules, store
from opscompanion.guardrails.safety import mask_pii

NOTE_MAX = 200
_VERSION = re.compile(r"\d+:\d+")


class Refused(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code

    @property
    def message(self) -> str:
        return rules.MESSAGES[self.code]


def clean_note(note: str | None) -> str:
    text = "".join(ch if ch.isprintable() else " " for ch in str(note or ""))
    text = mask_pii(" ".join(text.split()))
    return text[:NOTE_MAX].rstrip()


def data_unchanged(request: store.Request) -> bool:
    """The default sales database is the version the request was checked against.
    A request made against another database, or of unknown version, can't be confirmed."""
    then = str(request.evidence.get("data_version") or "")
    return bool(_VERSION.fullmatch(then)) and then == evidence.data_version()


def _request_id(value) -> str | None:
    try:
        return str(uuid.UUID(str(value)))
    except (ValueError, TypeError, AttributeError):
        return None


def _approved_payload(r: store.Request) -> dict:
    return {"number": r.number, "kind": "reorder", "category": r.category,
            "product_id": r.product_id, "seller_id": r.seller_id, "quantity": r.quantity,
            "unit_price": str(r.unit_price), "total": str(r.total), "proposed_by": r.proposed_by}


def _decide(user_id: str, request_id, action: str, reason: str | None = None,
            note: str = "") -> store.Request:
    user_id = accounts.normalize_user_id(user_id) if user_id else ""
    rid = _request_id(request_id)
    problem, team_id, found, decided = None, None, None, None
    with accounts.connect() as conn:
        me = teams._membership(conn, user_id) if user_id else None
        if me is not None:
            team_id = me.team_id
            conn.execute("SELECT 1 FROM app_teams WHERE team_id = %s FOR UPDATE", (team_id,))
            me = teams._membership(conn, user_id)
            if me is not None and me.team_id != team_id:
                me = None
        if me is not None and rid is not None:
            row = conn.execute(f"SELECT {store._COLUMNS} FROM app_requests "
                               "WHERE request_id = %s AND team_id = %s FOR UPDATE",
                               (rid, team_id)).fetchone()
            found = store._request(row) if row else None
        now = conn.execute("SELECT now()").fetchone()[0]
        view = (rules.RequestView(found.team_id, found.proposed_by, found.status, found.expires_at)
                if found else None)
        if action == "withdraw":
            problem = rules.withdraw_problem(me, view, now)
        else:
            problem = rules.decision_problem(me, view, now)
        if problem is None and action == "reject" and reason not in rules.REASONS:
            problem = "bad_reason"
        if problem is None and action == "approve" and not data_unchanged(found):
            problem = "data_changed"

        if problem == "expired":
            store.expire_due(conn, team_id)
        elif problem is None:
            subject = f"request {found.number}"
            if action == "approve":
                row = conn.execute(
                    f"UPDATE app_requests SET status = 'approved', decided_by = %s, decided_at = now() "
                    f"WHERE request_id = %s RETURNING {store._COLUMNS}", (me.user_id, rid)).fetchone()
                decided = store._request(row)
                audit.append(team_id, "request_approved", me.user_id, subject=subject,
                             payload=_approved_payload(decided), conn=conn)
            elif action == "reject":
                text = clean_note(note)
                row = conn.execute(
                    f"UPDATE app_requests SET status = 'rejected', decided_by = %s, decided_at = now(), "
                    f"decision_reason = %s, decision_note = %s "
                    f"WHERE request_id = %s RETURNING {store._COLUMNS}",
                    (me.user_id, reason, text or None, rid)).fetchone()
                decided = store._request(row)
                payload = {"number": decided.number, "reason": reason} | ({"note": text} if text else {})
                audit.append(team_id, "request_rejected", me.user_id, subject=subject,
                             payload=payload, conn=conn)
            else:
                row = conn.execute(
                    f"UPDATE app_requests SET status = 'withdrawn' "
                    f"WHERE request_id = %s RETURNING {store._COLUMNS}", (rid,)).fetchone()
                decided = store._request(row)
                audit.append(team_id, "request_withdrawn", me.user_id, subject=subject,
                             payload={"number": decided.number}, conn=conn)

    if problem is not None:
        if team_id is not None and me is not None:
            payload = {"action": action, "problem": problem}
            if found is not None:
                payload["number"] = found.number
            elif problem == "not_found":
                payload["request_id"] = rid or "not an ID"
            audit.append(team_id, "decision_refused", me.user_id, subject=action, payload=payload)
        raise Refused(problem)
    return decided


def approve(user_id: str, request_id) -> store.Request:
    return _decide(user_id, request_id, "approve")


def reject(user_id: str, request_id, reason: str, note: str = "") -> store.Request:
    return _decide(user_id, request_id, "reject", reason=reason, note=note)


def withdraw(user_id: str, request_id) -> store.Request:
    return _decide(user_id, request_id, "withdraw")
