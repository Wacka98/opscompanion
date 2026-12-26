# Requests (ACTION_PROPOSALS): a short list in the sidebar, and the Requests view where
# approvers approve or reject and whoever asked can withdraw. Shown to team members only.
#
# The page only chooses which buttons to show (rules.can_decide on a fresh read of the
# member); every button goes through actions/decide.py, which reads the roles and the
# request again under a lock and decides for itself, and the database checks once more.
# Everything shown is a field code checked or looked up, in plain words: never the
# conversation the request came from.
#
# An approved request gets its draft purchase order here (actions/drafts.py): an approver
# who didn't ask for it presses "Prepare the draft order", the assistant (ACTION_AGENT) or
# the standard template writes it, and code fills in and checks the approved figures.
import streamlit as st

from opscompanion.auth import accounts, rbac
from opscompanion.actions import decide, drafts, rules, store
from opscompanion.settings import enabled
from opscompanion.auth.teams import Member

ss = st.session_state

STATUS = {
    "pending": "Waiting for approval",
    "approved": "Approved",
    "rejected": "Rejected",
    "withdrawn": "Withdrawn",
    "expired": "Out of date",
}
CONFIDENCE = {"HIGH_CONFIDENCE": "high", "MEDIUM_CONFIDENCE": "medium"}
APPROVED = ("Request {n} approved. Nothing is ordered automatically. You can now prepare "
            "the draft order.")
REJECTED = "Request {n} rejected."
WITHDRAWN = "Request {n} withdrawn."
UNAVAILABLE = "That can't be done right now. Try again in a moment."
LANGUAGES = {"en": "English", "pt": "Português"}
DRAFT_SOURCE = {
    "agent": "Written by the assistant. The quantity, product, seller and prices were filled in "
             "and checked against the approved request.",
    "template": "From the standard wording. The quantity, product, seller and prices were filled "
                "in and checked against the approved request.",
}


def money(value) -> str:
    return f"R$ {value:,.2f}"


def describe(r: store.Request) -> str:
    """One request in a line or three, for the sidebar."""
    category = r.category.replace("_", " ")
    return (f"**Request {r.number}** · {STATUS.get(r.status, r.status)}  \n"
            f"{r.quantity} units of product {r.product_id[:8]} ({category}) from seller "
            f"{r.seller_id[:8]}, about {money(r.unit_price)} each  \n"
            f"Asked for by {r.proposed_by}, {r.proposed_at:%d %b %H:%M}")


def why(r: store.Request) -> str:
    """The figures behind a request, from the evidence saved with it."""
    row = r.evidence.get("row") or {}
    days = (r.evidence.get("args") or {}).get("days_lookback")
    parts = []
    if row.get("recommended_qty") is not None and row.get("units_sold_lookback") is not None:
        parts.append(f"The reorder suggestion recommended up to {int(float(row['recommended_qty']))} "
                     f"units: {row['units_sold_lookback']} sold in the last {days:,} days, plus 30%.")
    if row.get("seller_review_score") is not None:
        parts.append(f"The seller's review score is {row['seller_review_score']} out of 5.")
    delay = row.get("seller_avg_delay")
    if delay is not None:
        delay = float(delay)
        parts.append(f"Their deliveries arrive {abs(delay):.1f} days "
                     f"{'early' if delay <= 0 else 'late'} on average.")
    if row.get("confidence") in CONFIDENCE:
        parts.append(f"Confidence: {CONFIDENCE[row['confidence']]}.")
    return " ".join(parts)


def decision_line(r: store.Request) -> str:
    if r.status in ("approved", "rejected") and r.decided_by:
        line = f"{STATUS[r.status]} by {r.decided_by}, {r.decided_at:%d %b %H:%M}."
        if r.status == "rejected" and r.decision_reason:
            line += f" Reason: {rules.REASONS.get(r.decision_reason, r.decision_reason).lower()}."
        return line
    return f"{STATUS.get(r.status, r.status)}."


def team_member() -> Member | None:
    """The signed-in account's team and roles, read now, if requests are on and it has a team."""
    if not enabled("ACTION_PROPOSALS") or not ss.get("user_id"):
        return None
    try:
        return rbac.require(ss.user_id, "view_requests")
    except rbac.Forbidden:      # not in a team
        return None
    except Exception:
        return None


def render_requests():
    """The sidebar list."""
    member = team_member()
    if member is None:
        return
    try:
        items = store.list_requests(member.team_id, limit=10)
    except Exception:
        st.caption("Requests can't be shown right now.")
        return
    waiting = sum(r.status == "pending" for r in items)
    with st.expander(f"Requests ({waiting} waiting)" if waiting else "Requests"):
        if not items:
            st.caption("No requests yet. Ask the assistant to prepare a reorder for approval.")
        for r in items:
            st.markdown(describe(r))
        if items:
            st.caption("Open **Requests** above the chat to approve, reject or withdraw.")


# ---------- the Requests view ----------
def _run(action, number: int, message: str, *args):
    """A button's callback: decide on the server, then leave a notice for the next draw."""
    try:
        action(ss.user_id, *args)
        ss.request_notice = ("success", message.format(n=number))
    except (decide.Refused, drafts.Refused) as refused:
        ss.request_notice = ("error", refused.message)
    except Exception:
        ss.request_notice = ("error", UNAVAILABLE)


def _approve(r: store.Request):
    _run(decide.approve, r.number, APPROVED, r.request_id)


def _reject(r: store.Request):
    reason = ss.get(f"req_reason_{r.request_id}")
    note = ss.get(f"req_note_{r.request_id}", "")
    _run(decide.reject, r.number, REJECTED, r.request_id, reason, note)


def _withdraw(r: store.Request):
    _run(decide.withdraw, r.number, WITHDRAWN, r.request_id)


def _prepare(r: store.Request):
    language = ss.get(f"req_lang_{r.request_id}") or "en"
    with st.spinner("Writing the draft order…"):
        _run(drafts.prepare, r.number, "The draft order for request {n} is ready.", r.request_id,
             language, enabled("ACTION_AGENT"), ss.get("tenant_id"))


def _draft_section(r: store.Request, member: Member, draft: drafts.SavedDraft | None):
    if draft is not None:
        st.markdown("**Draft order**")
        st.code(draft.document, language=None, wrap_lines=True)
        st.caption(DRAFT_SOURCE[draft.source] + " It hasn't been sent.")
        st.download_button("Download the draft", draft.document, key=f"req_dl_{r.request_id}",
                           file_name=f"request-{r.number}-draft-order.txt", mime="text/plain")
        return
    if rbac.allowed(member.roles, "approve") and r.proposed_by != member.user_id:
        st.selectbox("Language of the draft", list(LANGUAGES), format_func=LANGUAGES.get,
                     key=f"req_lang_{r.request_id}")
        if st.button("Prepare the draft order", key=f"req_draft_{r.request_id}"):
            _prepare(r)
            st.rerun()
    else:
        st.caption("An approver can prepare the draft order.")


def _card(r: store.Request, member: Member, now, draft: drafts.SavedDraft | None = None):
    category = r.category.replace("_", " ")
    with st.container(border=True):
        st.markdown(f"**Request {r.number}** · {r.quantity} units · {money(r.total)} in all  \n"
                    f"{STATUS.get(r.status, r.status)}")
        st.markdown(f"Product {r.product_id} ({category})  \n"
                    f"Seller {r.seller_id}  \n"
                    f"{money(r.unit_price)} each: this seller's average price for the product "
                    f"over the same period")
        reasons = why(r)
        if reasons:
            st.caption(reasons)
        st.caption(f"Asked for by {r.proposed_by}, {r.proposed_at:%d %b %H:%M}")
        if r.status != "pending":
            st.caption(decision_line(r))
            if r.decision_note:
                st.text(f"Note: {r.decision_note}")     # not Markdown: someone typed it
            if r.status == "approved":
                _draft_section(r, member, draft)
            return

        hours = max(0, int((r.expires_at - now).total_seconds() // 3600))
        st.caption(f"Goes out of date in about {hours} hours." if hours else
                   "Goes out of date within the hour.")
        view = rules.RequestView(r.team_id, r.proposed_by, r.status, r.expires_at)
        if rules.can_decide(member, view, now):
            checked = st.checkbox("I've checked the quantity, seller and price",
                                  key=f"req_ok_{r.request_id}")
            st.button("Approve", key=f"req_approve_{r.request_id}", type="primary",
                      disabled=not checked, on_click=_approve, args=(r,))
            with st.expander("Reject"):
                st.selectbox("Reason", list(rules.REASONS), index=None,
                             format_func=rules.REASONS.get, placeholder="Choose a reason",
                             key=f"req_reason_{r.request_id}")
                st.text_input("Note for the team (optional)", max_chars=decide.NOTE_MAX,
                              key=f"req_note_{r.request_id}")
                st.button("Reject", key=f"req_reject_{r.request_id}",
                          disabled=not ss.get(f"req_reason_{r.request_id}"),
                          on_click=_reject, args=(r,))
        elif r.proposed_by == member.user_id:
            st.caption("Waiting for another approver on your team: nobody approves their own request.")
            st.button("Withdraw", key=f"req_withdraw_{r.request_id}", on_click=_withdraw, args=(r,))
        else:
            st.caption("Waiting for an approver.")


def render_requests_view():
    member = team_member()
    if member is None:
        st.info("Requests aren't available for this account.")
        return
    notice = ss.pop("request_notice", None)
    if notice:
        (st.success if notice[0] == "success" else st.error)(notice[1])
    try:
        items = store.list_requests(member.team_id, limit=30)
        saved = drafts.for_team(member.team_id)
        now = _now()
    except Exception:
        st.error("Requests can't be shown right now.")
        return
    st.caption("Approving a request doesn't place an order: it records that the order may go ahead.")
    waiting = [r for r in items if r.status == "pending"]
    decided = [r for r in items if r.status != "pending"]
    st.markdown(f"#### Waiting for approval ({len(waiting)})")
    if not waiting:
        st.caption("Nothing is waiting. Ask the assistant to prepare a reorder for approval.")
    for r in waiting:
        _card(r, member, now)
    if decided:
        st.markdown("#### Decided")
        for r in decided:
            _card(r, member, now, saved.get(r.request_id))


def _now():
    """The database's clock, the one decide.py and the expiry use."""
    with accounts.connect() as conn:
        return conn.execute("SELECT now()").fetchone()[0]
