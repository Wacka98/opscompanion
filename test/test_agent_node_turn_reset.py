from langchain_core.messages import HumanMessage, ToolMessage, AIMessage


def _is_new_turn(last_message):
    return isinstance(last_message, HumanMessage)


def test_human_message_is_new_turn():
    assert _is_new_turn(HumanMessage(content="hi")) is True


def test_tool_message_is_not_new_turn():
    assert _is_new_turn(ToolMessage(content="result", tool_call_id="1", name="t")) is False


def test_ai_message_is_not_new_turn():
    assert _is_new_turn(AIMessage(content="answer")) is False