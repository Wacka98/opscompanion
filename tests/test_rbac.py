"""Roles and permissions: the whole table, written out here so any change to
rbac.PERMISSIONS has to change this test too. No database (require() is tested
against Postgres in test_teams.py)."""
import pytest

from opscompanion.auth import rbac

# role -> exactly the permissions it grants on its own
EXPECTED = {
    "viewer":   {"view_requests"},
    "analyst":  {"view_requests", "propose"},
    "approver": {"view_requests", "approve"},
    "admin":    {"view_requests", "view_audit", "manage_team"},
}


def test_roles_are_the_four_agreed():
    assert set(rbac.ROLES) == set(EXPECTED)


@pytest.mark.parametrize("role", sorted(EXPECTED))
@pytest.mark.parametrize("permission", sorted(rbac.PERMISSIONS))
def test_every_role_against_every_permission(role, permission):
    assert rbac.allowed({role}, permission) == (permission in EXPECTED[role])


def test_permissions_of_each_role():
    for role, expected in EXPECTED.items():
        assert rbac.permissions({role}) == expected


def test_roles_add_up():
    assert rbac.permissions({"analyst", "approver"}) == EXPECTED["analyst"] | EXPECTED["approver"]


def test_admin_does_not_approve_or_propose():
    assert not rbac.allowed({"admin"}, "approve")
    assert not rbac.allowed({"admin"}, "propose")


def test_only_approvers_approve_and_only_analysts_propose():
    assert [r for r in rbac.ROLES if rbac.allowed({r}, "approve")] == ["approver"]
    assert [r for r in rbac.ROLES if rbac.allowed({r}, "propose")] == ["analyst"]


def test_no_roles_no_permissions():
    assert rbac.permissions(set()) == frozenset()
    assert rbac.permissions(None) == frozenset()
    assert not rbac.allowed({"superuser"}, "approve")   # an unknown role grants nothing


def test_unknown_permission_fails_loudly():
    with pytest.raises(KeyError):
        rbac.allowed({"admin"}, "aprove")


def test_refusal_message_is_plain():
    assert str(rbac.Forbidden()) == "You don't have permission to do that."
