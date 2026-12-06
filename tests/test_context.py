from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from opscompanion.prompting.context import prepare_context, split_turns


def _turn(q, a, args=None, tc_id="c1"):
    msgs = [HumanMessage(content=q)]
    if args:
        msgs.append(AIMessage(content="", tool_calls=[
            {"name": "check_stock_risk", "args": args, "id": tc_id}]))
        msgs.append(ToolMessage(content="[T1] [{}]", tool_call_id=tc_id, name="check_stock_risk"))
    msgs.append(AIMessage(content=f"answer to {q}"))
    return msgs


def _convo(n, first_args=None):
    msgs = []
    for i in range(n):
        msgs += _turn(f"q{i}", "a", first_args if i == 0 else None, tc_id=f"c{i}")
    return msgs


def test_short_conversation_untouched():
    msgs = _convo(3)
    out, digest = prepare_context(msgs)
    assert out == msgs and digest == ""


def test_old_turns_dropped_and_recent_kept():
    out, _ = prepare_context(_convo(6))
    questions = [m.content for m in out if isinstance(m, HumanMessage)]
    assert questions == ["q3", "q4", "q5"]


def test_no_orphaned_tool_messages():
    out, _ = prepare_context(_convo(6, {"category": "toys"}))
    call_ids = {tc["id"] for m in out if isinstance(m, AIMessage)
                for tc in (m.tool_calls or [])}
    for m in out:
        if isinstance(m, ToolMessage):
            assert m.tool_call_id in call_ids


def test_digest_carries_old_arguments():
    _, digest = prepare_context(_convo(6, {"category": "toys", "days_lookback": 90}))
    assert "category=toys" in digest and "days_lookback=90" in digest


def test_important_old_turn_survives_without_tool_results():
    msgs = [HumanMessage(content="I prefer the SP region"), AIMessage(content="noted")]
    msgs += _convo(5)
    out, _ = prepare_context(msgs)
    assert any("I prefer" in str(m.content) for m in out)
    assert not any(isinstance(m, ToolMessage) and m.tool_call_id == "c0" for m in out)

from opscompanion.prompting.context import IMPORTANT


def test_importance_filter_catches_preferences():
    for s in ["We mainly sell in the moveis_decoracao category.",
              "For context: my team is responsible for the SP region.",
              "Our main category is beleza_saude.",
              "I prefer weekly summaries."]:
        assert IMPORTANT.search(s), s


def test_importance_filter_ignores_plain_questions():
    for s in ["What's the stock risk for cama_mesa_banho?",
              "Which suppliers have the best review scores?"]:
        assert not IMPORTANT.search(s), s
