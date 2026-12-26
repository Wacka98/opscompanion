"""Who may do what in a team. Checked in server code on every request, never by a model.

Roles are a set, not a ladder: a member may do what any of their roles allows, and
anything not in PERMISSIONS is refused.

  viewer    see the team's requests
  analyst   + propose requests
  approver  + approve or reject requests from other members, never their own
              (opscompanion/actions/rules.py)
  admin     + manage the team's members and roles, and read the audit log

Admin doesn't include approver: an admin who should approve gets both roles. Asking
questions needs no team and no role, as before.

require() reads the member's roles from Postgres every time; nothing is cached in the
session, so a removed role applies at once, even in a tab that is still open. A refusal
always raises Forbidden with the same plain message, so it never reveals whether a
team, member or role exists. A refused member's attempt is written to their own team's
audit log.
"""
import logging

log = logging.getLogger(__name__)

ROLES = ("viewer", "analyst", "approver", "admin")

# permission -> the roles that grant it
PERMISSIONS: dict[str, frozenset[str]] = {
    "view_requests": frozenset({"viewer", "analyst", "approver", "admin"}),
    "propose":       frozenset({"analyst"}),
    "approve":       frozenset({"approver"}),     # approve and reject
    "view_audit":    frozenset({"admin"}),
    "manage_team":   frozenset({"admin"}),
}

FORBIDDEN_MESSAGE = "You don't have permission to do that."


class Forbidden(PermissionError):
    def __init__(self, message: str = FORBIDDEN_MESSAGE):
        super().__init__(message)


def allowed(roles, permission: str) -> bool:
    """True if any of these roles grants the permission. An unknown permission raises
    KeyError, so a typo fails loudly instead of refusing quietly."""
    return bool(PERMISSIONS[permission] & set(roles or ()))


def permissions(roles) -> frozenset[str]:
    return frozenset(p for p in PERMISSIONS if allowed(roles, p))


def require(user_id: str, permission: str, team_id: str | None = None):
    """The member (teams.Member) if user_id may do this, in team_id when given;
    otherwise Forbidden. Reads membership and roles fresh from Postgres."""
    from opscompanion.storage import audit
    from opscompanion.auth import teams   # teams imports this module

    if permission not in PERMISSIONS:
        raise KeyError(permission)
    member = teams.membership(user_id)
    other_team = member is not None and team_id is not None and str(team_id) != member.team_id
    if member is not None and not other_team and allowed(member.roles, permission):
        return member
    if member is not None:
        try:
            audit.append(member.team_id, "permission_refused", member.user_id,
                         subject=permission, payload={"other_team": other_team})
        except Exception:   # the refusal stands even if it can't be recorded
            log.exception("could not record a refused %s by %s", permission, member.user_id)
    raise Forbidden()
