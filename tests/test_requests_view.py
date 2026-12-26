"""The Requests view (ui/requests.py) through Streamlit's AppTest, on Postgres: who sees
which buttons, that the buttons decide through actions/decide.py, and that a refusal
reaches the person as a plain sentence.

The page only chooses what to show; test_decisions.py covers the decisions themselves.
Needs DATABASE_URL (or TEST_DATABASE_URL); skipped without one, unless
REQUIRE_POSTGRES=1 (CI), where a missing database is a failure.
"""
import os
import uuid

import psycopg
import pytest

from opscompanion.auth import accounts, teams
from opscompanion.actions import checks, decide, drafts, evidence, rules, store
from opscompanion.tools.data import suggest_reorder

URL = os.getenv("TEST_DATABASE_URL") or os.getenv("DATABASE_URL")


def _reachable() -> bool:
    if not URL:
        return False
    try:
        psycopg.connect(URL, connect_timeout=3).close()
        return True
    except psycopg.Error:
        return False


if not _reachable():
    if os.getenv("REQUIRE_POSTGRES") == "1":
        raise RuntimeError("REQUIRE_POSTGRES=1 but Postgres is not reachable at DATABASE_URL")
    pytestmark = pytest.mark.skip(reason="needs Postgres (DATABASE_URL)")


@pytest.fixture(autouse=True)
def db(monkeypatch, fixture_db):
    schema = f"test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute(f'CREATE SCHEMA "{schema}"')
    monkeypatch.setattr(accounts, "connect",
                        lambda: psycopg.connect(URL, options=f"-c search_path={schema}"))
    monkeypatch.setattr(evidence, "data_version", lambda: "1234:5678")
    monkeypatch.setenv("ACTION_PROPOSALS", "1")
    monkeypatch.setenv("ACTION_AGENT", "0")   # the template; tests that need the agent turn it on
    drafts.ensure_schema()          # requests, then drafts, as at sign-in
    for u in ("alice", "bob", "carol", "dana"):
        accounts.create_user(u, f"password-{u}")
    teams.bootstrap_team("Demo team", "alice")
    teams.set_roles("alice", "alice", ["admin", "analyst"])
    teams.add_member("alice", "bob", ["approver"])
    teams.add_member("alice", "carol", ["viewer"])
    yield
    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute(f'DROP SCHEMA "{schema}" CASCADE')


def request(quantity=40) -> store.Request:
    refs = {"T1": {"tool_name": "suggest_reorder", "args": {"category": "beleza_saude"},
                   "content": suggest_reorder.invoke({"category": "beleza_saude"})}}
    p, problems = checks.check({"source_ref": "T1", "product_id": "P_BEL_2",
                                "seller_id": "S_SP2_GOOD", "quantity": quantity}, refs)
    assert problems == []
    return store.create(teams.membership("alice"), p)


def _page():
    from ui.requests import render_requests_view
    render_requests_view()


def page(user_id):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_function(_page, default_timeout=30)
    at.session_state["user_id"] = user_id
    return at.run()


def button(at, label):
    found = [b for b in at.button if b.label == label]
    return found[0] if found else None


def text(at) -> str:
    return " ".join([m.value for m in at.markdown] + [c.value for c in at.caption] + [t.value for t in at.text]
                    + [e.value for e in at.error] + [s.value for s in at.success] + [i.value for i in at.info])


def stored(r) -> store.Request:
    return {x.request_id: x for x in store.list_requests(r.team_id)}[r.request_id]


def test_an_approver_sees_the_figures_and_approves_after_ticking(monkeypatch):
    r = request()
    at = page("bob")
    shown = text(at)
    assert "Request 1" in shown and "40 units" in shown and "R$ 1,200.00 in all" in shown
    assert "R$ 30.00 each" in shown and "Asked for by alice" in shown
    assert "recommended up to 72 units" in shown and "Confidence: high." in shown
    assert button(at, "Approve").disabled                     # not before the box is ticked
    at.checkbox(key=f"req_ok_{r.request_id}").check().run()
    button(at, "Approve").click().run()
    assert stored(r).status == "approved" and stored(r).decided_by == "bob"
    assert at.success[0].value == "Request 1 approved. Nothing is ordered automatically. " \
                                  "You can now prepare the draft order."
    assert "Approved by bob" in text(at) and button(at, "Approve") is None


def test_a_rejection_needs_a_reason_and_keeps_the_note():
    r = request()
    at = page("bob")
    assert button(at, "Reject").disabled
    at.selectbox(key=f"req_reason_{r.request_id}").set_value("price")
    at.text_input(key=f"req_note_{r.request_id}").input("ask for a quote first").run()
    button(at, "Reject").click().run()
    assert (stored(r).status, stored(r).decision_reason, stored(r).decision_note) == \
           ("rejected", "price", "ask for a quote first")
    assert "Reason: the price is too high." in text(at) and "Note: ask for a quote first" in text(at)


def test_whoever_asked_sees_withdraw_not_approve():
    r = request()
    teams.set_roles("alice", "alice", ["admin", "analyst", "approver"])   # even as an approver
    at = page("alice")
    assert button(at, "Approve") is None and button(at, "Reject") is None
    assert "nobody approves their own request" in text(at)
    button(at, "Withdraw").click().run()
    assert stored(r).status == "withdrawn"
    assert at.success[0].value == "Request 1 withdrawn."


def test_a_viewer_sees_requests_and_no_buttons():
    request()
    at = page("carol")
    assert "Request 1" in text(at) and "Waiting for an approver." in text(at)
    assert [b.label for b in at.button] == []


def test_an_account_without_a_team_sees_nothing():
    request()
    at = page("dana")
    assert at.info[0].value == "Requests aren't available for this account."
    assert "Request 1" not in text(at)


def test_requests_are_off_with_the_switch(monkeypatch):
    request()
    monkeypatch.setenv("ACTION_PROPOSALS", "0")
    at = page("bob")
    assert "Request 1" not in text(at)


def test_a_refusal_after_the_page_was_drawn_is_shown_in_plain_words():
    r = request()
    at = page("bob")
    at.checkbox(key=f"req_ok_{r.request_id}").check().run()
    teams.set_roles("alice", "bob", ["viewer"])                # the role goes while the page is open
    button(at, "Approve").click().run()
    assert stored(r).status == "pending"
    assert at.error[0].value == rules.MESSAGES["forbidden"]


def test_an_error_is_shown_without_details(monkeypatch):
    r = request()
    at = page("bob")
    at.checkbox(key=f"req_ok_{r.request_id}").check().run()
    monkeypatch.setattr(decide, "_decide", lambda *a, **k: (_ for _ in ()).throw(psycopg.OperationalError("db down")))
    button(at, "Approve").click().run()
    assert at.error[0].value == "That can't be done right now. Try again in a moment."
    assert "db down" not in text(at)


def approved(at_user="bob"):
    r = request()
    decide.approve("bob", r.request_id)
    return r, page(at_user)


def test_an_approver_prepares_the_draft_and_everyone_sees_it():
    r, at = approved()
    at.selectbox(key=f"req_lang_{r.request_id}").select("pt").run()
    button(at, "Prepare the draft order").click().run()
    assert at.success[0].value == "The draft order for request 1 is ready."
    assert "Quantidade: 40 unidades" in at.code[0].value and "Total: R$ 1.200,00" in at.code[0].value
    assert "It hasn't been sent." in text(at) and button(at, "Prepare the draft order") is None
    assert drafts.for_team(r.team_id)[r.request_id].source == "template"      # the test turns the agent off
    assert "Quantidade: 40 unidades" in page("carol").code[0].value


@pytest.mark.parametrize("user", ["alice", "carol"])
def test_only_another_approver_can_prepare_a_draft(user):
    _, at = approved(user)
    assert button(at, "Prepare the draft order") is None
    assert "An approver can prepare the draft order." in text(at) and not at.code


def test_the_switch_decides_who_writes_the_draft(monkeypatch):
    seen = []
    monkeypatch.setattr(drafts, "prepare", lambda *a, **kw: seen.append(a))
    for value in ("0", "1"):
        monkeypatch.setenv("ACTION_AGENT", value)
        r, at = approved()
        button(at, "Prepare the draft order").click().run()
        decided = seen[-1]
        assert decided[:4] == ("bob", r.request_id, "en", value == "1")


def test_a_refused_draft_is_shown_in_plain_words(monkeypatch):
    r, at = approved()

    def refuse(*args, **kw):                                  # the role went away after the click
        raise drafts.Refused("forbidden")

    monkeypatch.setattr(drafts, "prepare", refuse)
    button(at, "Prepare the draft order").click().run()
    assert at.error[0].value == drafts.MESSAGES["forbidden"]
    assert drafts.for_team(r.team_id) == {}
