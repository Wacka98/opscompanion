"""Who is asking, for the action tools: the signed-in user_id, set by the app for each turn
(ui/jobs.start_job) and copied into the worker thread with the rest of the context.

may_propose() decides whether the analyst agent is offered propose_reorder on this
model call: only with ACTION_PROPOSALS on, only for a signed-in account that is an
analyst in a team, read fresh from Postgres. Anything else, including a database error,
means no: the tool isn't offered, and the model input is exactly as without the switch.
Being offered the tool decides nothing by itself; graph.tool_node checks permission
again when the tool is called (actions/service.py).
"""
import logging
from contextvars import ContextVar

from opscompanion.auth import accounts, rbac, teams
from opscompanion.settings import enabled

log = logging.getLogger(__name__)

_actor: ContextVar[str | None] = ContextVar("actor", default=None)


def use_actor(user_id: str | None):
    """Set the signed-in user for this context; returns the token to reset it."""
    return _actor.set(accounts.normalize_user_id(user_id) or None)


def current_actor() -> str | None:
    return _actor.get()


def in_team() -> bool:
    """The signed-in account is in a team, in any role (ACTION_PROPOSALS). False on an error."""
    user_id = current_actor() if enabled("ACTION_PROPOSALS") else None
    if not user_id:
        return False
    try:
        return teams.membership(user_id) is not None
    except Exception:
        log.exception("could not read the team of %s", user_id)
        return False


def may_propose() -> bool:
    if not enabled("ACTION_PROPOSALS"):
        return False
    user_id = current_actor()
    if not user_id:
        return False
    try:
        member = teams.membership(user_id)
    except Exception:   # Postgres down: offer nothing
        log.exception("could not read the team of %s; propose_reorder not offered", user_id)
        return False
    return member is not None and rbac.allowed(member.roles, "propose")
