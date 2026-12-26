"""propose_reorder, as graph.tool_node runs it: permission, code checks, then the store.

  1. The caller must be allowed to propose (rbac.require reads their roles now). The
     tool is offered only to analysts, but a model can name a tool it wasn't offered, so
     this check doesn't rely on that.
  2. The user's own latest message asks for a request, and the code checks build the
     request from the cited row (actions/checks.py).
  3. The store saves it as waiting for approval, with its audit entry (actions/store.py).

A refusal at step 2 or 3 is written to the team's audit log (request_refused) on its own
connection, after the refused step has rolled back. Any unexpected error refuses too
("unavailable"): the action path fails closed.

The model gets plain JSON back, either the request (its number, and the fields code
copied, so the answer can quote and cite them) or the reasons no request was made.
Nothing is ordered in either case.
"""
import json
import logging

from opscompanion.storage import audit
from opscompanion.auth import rbac
from opscompanion.actions import actor, checks, replies, store
from opscompanion.actions.checks import Problem

log = logging.getLogger(__name__)

NOTHING_ORDERED = ("Nothing has been ordered. A teammate who approves requests must approve "
                   "it first, and approving only allows a draft order to be prepared: it "
                   "places no order, so never say one will be placed. The approver sees only "
                   "these figures: a note or message from the user isn't passed on, so say that "
                   "if they gave one.")


def _refused(problems: list[Problem]) -> str:
    return json.dumps({"status": "not_created", "reasons": [p.message for p in problems],
                       "note": "No request was created. Nothing has been ordered."})


def _record_refusal(member, problems: list[Problem]) -> None:
    try:
        audit.append(member.team_id, "request_refused", member.user_id, subject="reorder",
                     payload={"problems": [p.code for p in problems]})
    except Exception:   # the refusal stands even if it can't be recorded
        log.exception("could not record a refused request by %s", member.user_id)


def propose(args: dict, tool_refs: dict, user_id: str | None = None, question: str = "") -> str:
    """question: the user's own latest message; a request is made only if it asks for one."""
    user_id = user_id or actor.current_actor()
    try:
        member = rbac.require(user_id, "propose") if user_id else None
    except rbac.Forbidden:
        member = None
    except Exception:
        log.exception("could not check whether %s may propose", user_id)
        return _refused([Problem("unavailable")])
    if member is None:
        return _refused([Problem("not_allowed")])

    try:
        if replies.chat_action(question):
            proposal, problems = None, [Problem("decided_elsewhere")]
        elif not checks.asked_for_request(question):
            proposal, problems = None, [Problem("not_asked")]
        else:
            proposal, problems = checks.check(args, tool_refs)
    except Exception:
        log.exception("request checks failed")
        proposal, problems = None, [Problem("unavailable")]
    if problems:
        _record_refusal(member, problems)
        return _refused(problems)

    try:
        request = store.create(member, proposal)
    except store.Refused as r:
        _record_refusal(member, [r.problem])
        return _refused([r.problem])
    except Exception:
        log.exception("could not save a request by %s", member.user_id)
        return _refused([Problem("unavailable")])

    return json.dumps({
        "status": "waiting_for_approval", "request": request.number,
        "category": request.category, "product_id": request.product_id,
        "seller_id": request.seller_id, "quantity": request.quantity,
        "unit_price": str(request.unit_price), "total": str(request.total), "currency": "BRL (R$)",
        "expires_in_hours": store.EXPIRY_HOURS,
        "note": NOTHING_ORDERED})
