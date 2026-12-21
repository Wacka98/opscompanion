"""TOOL_CALL_RETRY: a tool call Ollama can't parse is asked for once more, with a note."""
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from ollama import ResponseError

import opscompanion.graph as graph_module

# The error Ollama returned in q48 (base16, keyed: 10 of 10 thinking-off runs on 18 Dec)
PARSE_ERROR = ResponseError(
    "error parsing tool call: raw='{\"fact\":\"We only work with sellers that have an average review "
    "score of at least 4.\"', err=unexpected end of JSON input")
SAVE = AIMessage(content="", tool_calls=[{"name": "save_memory", "id": "c1", "type": "tool_call",
                                           "args": {"fact": "Only sellers with reviews of at least 4."}}])


@pytest.fixture
def model(monkeypatch):
    """_model_call replaced by a script: each entry is raised if it is an exception, else returned."""
    state = {"script": [], "calls": []}

    def fake(make_llm, messages, timeout=None, budget=False, accounting=True):
        state["calls"].append(list(messages))
        step = state["script"].pop(0)
        if isinstance(step, BaseException):
            raise step
        return step

    monkeypatch.setattr(graph_module, "_model_call", fake)
    monkeypatch.delenv("TOOL_CALL_RETRY", raising=False)
    return state


def _call():
    return graph_module._agent_model_call(None, [HumanMessage("We only work with sellers ...")])


def test_on_by_default():
    from opscompanion.settings import SWITCHES
    assert SWITCHES["TOOL_CALL_RETRY"] is True


def test_retry_returns_the_repaired_call(model):
    model["script"] = [PARSE_ERROR, SAVE]
    assert _call() is SAVE
    note = model["calls"][1][-1]
    assert isinstance(note, HumanMessage) and note.content.startswith("[automatic check]")
    assert '{"fact":"We only work with sellers' in note.content   # the cut-off call is shown
    assert model["calls"][1][:-1] == model["calls"][0]              # same input plus the note


def test_two_failures_give_a_plain_answer_not_an_error(model):
    model["script"] = [PARSE_ERROR, PARSE_ERROR]
    assert _call().content == graph_module.TOOL_CALL_FAILED_ANSWER
    assert len(model["calls"]) == 2                                 # one retry, no more


def test_other_errors_are_not_retried(model):
    model["script"] = [ValueError("something else")]
    with pytest.raises(ValueError):
        _call()
    assert len(model["calls"]) == 1


def test_a_different_error_on_the_retry_is_raised(model):
    model["script"] = [PARSE_ERROR, TimeoutError("hung")]
    with pytest.raises(TimeoutError):
        _call()


def test_switch_off_raises_as_before(model, monkeypatch):
    monkeypatch.setenv("TOOL_CALL_RETRY", "0")
    model["script"] = [PARSE_ERROR]
    with pytest.raises(ResponseError):
        _call()


def test_parse_error_is_not_a_backend_failure():
    # so with MODEL_FALLBACK the call isn't sent to Groq and the breaker isn't tripped
    from opscompanion.llm.circuit_breaker import is_backend_failure
    assert not is_backend_failure(PARSE_ERROR)


def test_agent_turn_recovers_and_the_note_is_not_kept(model, monkeypatch):
    monkeypatch.setattr(graph_module, "MEMORY_FIRST", False)
    monkeypatch.setattr(graph_module, "_retrieve_and_format_memories", lambda q: None)
    model["script"] = [PARSE_ERROR, SAVE]
    out = graph_module.agent_node({"messages": [HumanMessage(
        "We only work with sellers that have an average review score of at least 4.")], "thinking": False})
    assert out["messages"] == [SAVE]
    assert not any("[automatic check]" in str(m.content) for m in out["messages"])
