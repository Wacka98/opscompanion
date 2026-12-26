"""Who may decide a request: pure rules, with no database and no model.

decision_problem(member, request, now) returns None if the member may approve or
reject the request, otherwise a reason code. MESSAGES gives each code the sentence
users see. The checks run in this order, so a request from another team gets the same
answer as one that doesn't exist, and nothing else about it:

  not_found    no such request, or another team's, or the member has no team
  forbidden    the member isn't an approver
  own_request  the member proposed it: nobody approves or rejects their own request
  decided      it's no longer waiting (approved, rejected, withdrawn or expired)
  expired      it's still waiting, but its time has run out

The caller passes a member read fresh from Postgres (rbac.require or
teams.membership), so the roles are current. actions/decide.py calls this before every
approve and reject, inside the transaction that makes the change; the database's guard
on app_requests (actions/store.py) checks the same rules a second time.

withdraw_problem(member, request, now) is the same for taking back a request: only
whoever asked for it, and only while it's waiting (not_found, not_yours, decided, expired).

Two more codes come from actions/decide.py, which needs the database for them:
  data_changed  the sales data changed since the request was made, so its figures may
                no longer hold (approve only)
  bad_reason    a rejection without a reason from REASONS
"""
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from opscompanion.auth import rbac
from opscompanion.auth.teams import Member

Status = Literal["pending", "approved", "rejected", "withdrawn", "expired"]
Problem = Literal["not_found", "forbidden", "own_request", "decided", "expired",
                  "not_yours", "data_changed", "bad_reason"]

MESSAGES: dict[str, str] = {
    "not_found":   "Request not found.",
    "forbidden":   "You don't have permission to approve or reject requests.",
    "own_request": "You can't approve or reject your own request. Ask another approver on your team.",
    "decided":     "This request has already been decided.",
    "expired":     "This request is out of date. Ask for a fresh one.",
    "not_yours":   "Only the person who asked for a request can withdraw it.",
    "data_changed": "The sales data has changed since this request was made, so its figures may "
                    "be out of date. Ask for a fresh one.",
    "bad_reason":  "Choose a reason for rejecting the request.",
}

# Why a request was rejected: a fixed list, so what is stored and audited is a code.
REASONS: dict[str, str] = {
    "quantity":   "The quantity isn't right",
    "seller":     "The seller isn't right",
    "price":      "The price is too high",
    "not_needed": "Not needed now",
    "other":      "Another reason",
}


@dataclass(frozen=True)
class RequestView:
    """What the rules need to know about a request."""
    team_id: str
    proposed_by: str
    status: Status
    expires_at: datetime     # timezone-aware


def decision_problem(member: Member | None, request: RequestView | None,
                     now: datetime) -> Problem | None:
    if member is None or request is None or str(request.team_id) != member.team_id:
        return "not_found"
    if not rbac.allowed(member.roles, "approve"):
        return "forbidden"
    if request.proposed_by == member.user_id:
        return "own_request"
    if request.status != "pending":
        return "decided"
    if now >= request.expires_at:    # a naive datetime raises TypeError: never guess a zone
        return "expired"
    return None


def can_decide(member: Member | None, request: RequestView | None, now: datetime) -> bool:
    return decision_problem(member, request, now) is None


def withdraw_problem(member: Member | None, request: RequestView | None,
                     now: datetime) -> Problem | None:
    if member is None or request is None or str(request.team_id) != member.team_id:
        return "not_found"
    if request.proposed_by != member.user_id:
        return "not_yours"
    if request.status != "pending":
        return "decided"
    if now >= request.expires_at:
        return "expired"
    return None
