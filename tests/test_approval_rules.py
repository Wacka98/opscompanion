"""Who may approve or reject a request: separation of duties, team scope, role,
status and expiry. Pure rules, no database."""
import re
from datetime import datetime, timedelta, timezone

import pytest

from opscompanion.actions.rules import MESSAGES, RequestView, can_decide, decision_problem
from opscompanion.auth.teams import Member

NOW = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)
TEAM, OTHER_TEAM = "11111111-1111-1111-1111-111111111111", "22222222-2222-2222-2222-222222222222"


def member(user_id="bob", roles=("approver",), team=TEAM):
    return Member(user_id, team, frozenset(roles))


def request(proposed_by="alice", status="pending", team=TEAM, expires_in=timedelta(hours=24)):
    return RequestView(team, proposed_by, status, NOW + expires_in)


def test_an_approver_may_decide_a_teammates_waiting_request():
    assert decision_problem(member(), request(), NOW) is None
    assert can_decide(member(), request(), NOW)


@pytest.mark.parametrize("roles", [("approver",), ("approver", "analyst"), ("approver", "admin")])
def test_nobody_decides_their_own_request(roles):
    assert decision_problem(member("alice", roles), request(proposed_by="alice"), NOW) == "own_request"


@pytest.mark.parametrize("roles", [("viewer",), ("analyst",), ("admin",), ("viewer", "analyst", "admin")])
def test_only_approvers_decide(roles):
    assert decision_problem(member(roles=roles), request(), NOW) == "forbidden"


def test_another_teams_request_looks_like_no_request():
    assert decision_problem(member(), request(team=OTHER_TEAM), NOW) == "not_found"
    assert decision_problem(member(), None, NOW) == "not_found"
    assert decision_problem(None, request(), NOW) == "not_found"    # no team, or disabled


def test_team_is_checked_before_anything_else():
    """A viewer, or the proposer, of another team learns nothing about the request."""
    assert decision_problem(member(roles=("viewer",)), request(team=OTHER_TEAM), NOW) == "not_found"
    assert decision_problem(member("alice"), request(team=OTHER_TEAM), NOW) == "not_found"


@pytest.mark.parametrize("status", ["approved", "rejected", "withdrawn", "expired"])
def test_a_decided_request_stays_decided(status):
    assert decision_problem(member(), request(status=status), NOW) == "decided"


def test_a_waiting_request_expires_at_its_time():
    assert decision_problem(member(), request(expires_in=timedelta(0)), NOW) == "expired"
    assert decision_problem(member(), request(expires_in=-timedelta(seconds=1)), NOW) == "expired"
    assert decision_problem(member(), request(expires_in=timedelta(seconds=1)), NOW) is None


def test_a_time_without_a_zone_is_refused():
    with pytest.raises(TypeError):
        decision_problem(member(), request(), NOW.replace(tzinfo=None))


def test_every_reason_has_a_plain_message():
    assert set(MESSAGES) == {"not_found", "forbidden", "own_request", "decided", "expired",
                             "not_yours", "data_changed", "bad_reason"}
    technical = re.compile(r"tenant|team_id|user_id|rbac|role|status|\[T\d|json|null|uuid", re.I)
    for code, text in MESSAGES.items():
        assert not technical.search(text), (code, text)
        assert text.endswith(".")
