"""Draft purchase orders for approved requests (app_drafts): one per request.

prepare(user_id, request_id, language) is the only way a draft is made:
  1. Read the member and the request (within the member's team only) and check: an
     approver, not the person who asked for it, and the request is approved. A draft
     already saved is returned as it is: one draft per request, never rewritten.
  2. With no lock held, the action agent writes the body (actions/action_agent.py),
     or the template does (ACTION_AGENT off, or the agent's draft failed its check).
  3. Code fills in the approved values and adds the header and footer
     (drafting.document), then checks the finished document on its own against the
     request (drafting.verify_document). If that fails, the template is used.
  4. In one transaction, with the request locked and the checks made again: the draft,
     and two audit entries, draft_written and draft_checked. If another approver saved a
     draft in the meantime, theirs is returned and this one is dropped.

The model's tokens count against the approver's own usage budget (tenant_id).
Refusals are raised as Refused with a code from MESSAGES, and audited as draft_refused.

What the database enforces on its own (a trigger on app_drafts): a draft is only for an
approved request of the same team, written by an approver in that team whose account
isn't disabled and who didn't ask for the request, and a saved draft never changes.
Deleting isn't guarded (the eval clears its throwaway schema between runs).
"""
from dataclasses import dataclass, field
from datetime import datetime

from psycopg.types.json import Jsonb

from opscompanion.auth import accounts, rbac, teams
from opscompanion.storage import audit
from opscompanion.usage import limits
from opscompanion.actions import action_agent, decide, drafting, store

MESSAGES = {
    "not_found": "Request not found.",
    "forbidden": "Only an approver can prepare the draft order.",
    "own_request": "You can't prepare the draft for your own request. Ask another approver on your team.",
    "not_approved": "A draft order can only be prepared for an approved request.",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS app_drafts (
    request_id  uuid PRIMARY KEY REFERENCES app_requests (request_id),
    team_id     uuid NOT NULL REFERENCES app_teams (team_id),
    number      integer NOT NULL,
    language    text NOT NULL CHECK (language IN ('en', 'pt')),
    source      text NOT NULL CHECK (source IN ('agent', 'template')),
    body        text NOT NULL CHECK (char_length(body) <= 1200),
    document    text NOT NULL CHECK (char_length(document) <= 3000),
    attempts    jsonb NOT NULL,
    created_by  text NOT NULL REFERENCES app_users (user_id),
    created_at  timestamptz NOT NULL DEFAULT now()
);
CREATE OR REPLACE FUNCTION app_drafts_guard() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP <> 'INSERT' THEN
        RAISE EXCEPTION 'a saved draft never changes and stays on record' USING ERRCODE = 'check_violation';
    END IF;
    IF NOT EXISTS (SELECT 1 FROM app_requests r
                   WHERE r.request_id = NEW.request_id AND r.team_id = NEW.team_id
                     AND r.number = NEW.number AND r.status = 'approved'
                     AND r.proposed_by <> NEW.created_by) THEN
        RAISE EXCEPTION 'a draft is only for an approved request, not by whoever asked for it'
            USING ERRCODE = 'check_violation';
    END IF;
    IF NOT EXISTS (SELECT 1 FROM app_team_members m JOIN app_users u USING (user_id)
                   WHERE m.user_id = NEW.created_by AND m.team_id = NEW.team_id
                     AND 'approver' = ANY (m.roles) AND NOT u.disabled) THEN
        RAISE EXCEPTION 'only an approver in the team writes a draft' USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END $$;
CREATE OR REPLACE TRIGGER app_drafts_guard
    BEFORE INSERT OR UPDATE OR DELETE ON app_drafts FOR EACH ROW EXECUTE FUNCTION app_drafts_guard();
"""

_COLUMNS = "request_id, team_id, number, language, source, body, document, attempts, created_by, created_at"


class Refused(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code

    @property
    def message(self) -> str:
        return MESSAGES[self.code]


@dataclass(frozen=True)
class SavedDraft:
    request_id: str
    team_id: str
    number: int
    language: str
    source: str
    body: str
    document: str
    attempts: list = field(default_factory=list)
    created_by: str = ""
    created_at: datetime | None = None


def ensure_schema() -> None:
    store.ensure_schema()
    with accounts.connect() as conn:
        conn.execute(SCHEMA)


def _draft(row) -> SavedDraft:
    return SavedDraft(str(row[0]), str(row[1]), *row[2:])


def _saved(conn, request_id: str) -> SavedDraft | None:
    row = conn.execute(f"SELECT {_COLUMNS} FROM app_drafts WHERE request_id = %s", (request_id,)).fetchone()
    return _draft(row) if row else None


def _problem(me, found: store.Request | None) -> str | None:
    if me is None or found is None:
        return "not_found"
    if not rbac.allowed(me.roles, "approve"):
        return "forbidden"
    if found.proposed_by == me.user_id:
        return "own_request"
    if found.status != "approved":
        return "not_approved"
    return None


def _read(conn, user_id: str, request_id: str | None, lock: bool = False):
    me = teams._membership(conn, user_id) if user_id else None
    found = None
    if me is not None and request_id is not None:
        row = conn.execute(f"SELECT {store._COLUMNS} FROM app_requests "
                           f"WHERE request_id = %s AND team_id = %s" + (" FOR UPDATE" if lock else ""),
                           (request_id, me.team_id)).fetchone()
        found = store._request(row) if row else None
    return me, found


def _refuse(me, found, code: str):
    if me is not None:
        payload = {"action": "prepare_draft", "problem": code}
        if found is not None:
            payload["number"] = found.number
        audit.append(me.team_id, "draft_refused", me.user_id, subject="prepare_draft", payload=payload)
    raise Refused(code)


def values_of(r: store.Request) -> drafting.Values:
    return drafting.Values(r.number, r.product_id, r.seller_id, r.category, r.quantity, r.unit_price)


def prepare(user_id: str, request_id, language: str = "en", use_agent: bool = False,
            tenant_id: str | None = None) -> SavedDraft:
    """The request's draft: the saved one, or a new one. The model's tokens count against
    tenant_id's usage budget (the approver's own account), as a question's do."""
    if language not in drafting.LANGUAGES:
        language = "en"
    user_id = accounts.normalize_user_id(user_id) if user_id else ""
    rid = decide._request_id(request_id)

    with accounts.connect() as conn:                       # 1. check, and return a saved draft
        me, found = _read(conn, user_id, rid)
        problem = _problem(me, found)
        existing = _saved(conn, rid) if problem is None else None
    if problem:
        _refuse(me, found, problem)
    if existing:
        return existing

    draft = action_agent.write(language, drafting.delivery_record(found.evidence), use_agent)  # 2.
    if tenant_id:
        limits.add_tokens(tenant_id, draft.tokens)         # logs, never raises
    v = values_of(found)                                   # 3. fill in, check the document
    attempts = list(draft.attempts)
    source, body = draft.source, draft.body
    text = drafting.document(body, v, language, found.decided_by, found.decided_at)
    problems = drafting.verify_document(text, v, language, found.decided_by, found.decided_at)
    if problems:
        attempts.append([f"document:{p}" for p in problems])
        source, body = "template", drafting.TEMPLATE[language]
        text = drafting.document(body, v, language, found.decided_by, found.decided_at)
        if drafting.verify_document(text, v, language, found.decided_by, found.decided_at):
            raise RuntimeError("the template failed its own check")

    with accounts.connect() as conn:                       # 4. save, with its audit entries
        conn.execute("SELECT 1 FROM app_teams WHERE team_id = %s FOR UPDATE", (found.team_id,))
        me, again = _read(conn, user_id, rid, lock=True)
        problem = _problem(me, again)
        existing = _saved(conn, rid) if problem is None else None
        if problem is None and existing is None:
            row = conn.execute(
                f"INSERT INTO app_drafts ({_COLUMNS}) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, now()) "
                f"RETURNING {_COLUMNS}",
                (rid, again.team_id, again.number, language, source, body, text, Jsonb(attempts),
                 me.user_id)).fetchone()
            saved = _draft(row)
            subject = f"request {again.number}"
            audit.append(again.team_id, "draft_written", me.user_id, subject=subject, payload={
                "number": again.number, "source": source, "language": language,
                "attempts": len(attempts), "tokens": draft.tokens}, conn=conn)
            audit.append(again.team_id, "draft_checked", me.user_id, subject=subject, payload={
                "number": again.number, "passed": True, "problems": attempts}, conn=conn)
    if problem:
        _refuse(me, again, problem)
    return existing or saved


def for_team(team_id: str) -> dict[str, SavedDraft]:
    """The team's drafts by request ID. Reading isn't permission-checked here."""
    with accounts.connect() as conn:
        rows = conn.execute(f"SELECT {_COLUMNS} FROM app_drafts WHERE team_id = %s", (str(team_id),)).fetchall()
    return {d.request_id: d for d in map(_draft, rows)}
