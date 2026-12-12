"""OLD_RESULT_STUBS: data-tool results from earlier turns reach the model as a one-line
stub (tool and arguments, no figures, no tag). Off by default, and then the model input
is unchanged."""
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import opscompanion.graph as graph_module
from opscompanion.prompting.context import stub_earlier_results
from opscompanion.settings import SWITCHES
from opscompanion.tools.tool_registry import is_memory_tool

OLD_ROW = '[{"seller_id":"4a3ca9315b744ce9f8e9374361493884","avg_delay_days":-8.8,"late_pct":11.0}]'
NEW_ROW = '[{"seller_id":"48efc9d94a9834137efd9ea76b065a38","avg_delay_days":-23.8,"late_pct":0.0}]'


def _call(name, args, cid):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": cid, "type": "tool_call"}])


def _thread():
    """Turn 1 (memory + data result, answer), then turn 2 in progress with its own result."""
    return [
        HumanMessage("How late is seller 4a3ca9315b744ce9f8e9374361493884?"),
        _call("search_memory", {"query_text": "seller 4a3c"}, "m1"),
        ToolMessage(content="[M1] Relevant memories:\n- Team covers SP", tool_call_id="m1", name="search_memory"),
        _call("get_delivery_performance", {"seller_id": "4a3ca9315b744ce9f8e9374361493884", "state": ""}, "c1"),
        ToolMessage(content=f"[T2] {OLD_ROW}", tool_call_id="c1", name="get_delivery_performance"),
        AIMessage(content="It is late on 11.0 % of orders [T2]."),
        HumanMessage("Top supplier rankings?"),
        _call("analyze_supplier_quality", {"top_n": 10}, "c2"),
        ToolMessage(content=f"[T1] {NEW_ROW}", tool_call_id="c2", name="analyze_supplier_quality"),
    ]


def _tool_msgs(msgs):
    return {m.tool_call_id: m.content for m in msgs if isinstance(m, ToolMessage)}


def test_off_by_default():
    assert SWITCHES["OLD_RESULT_STUBS"] is False


def test_earlier_data_result_becomes_a_stub_without_figures_or_tag():
    out = _tool_msgs(stub_earlier_results(_thread(), is_memory_tool))
    stub = out["c1"]
    assert "get_delivery_performance(seller_id=4a3ca9315b744ce9f8e9374361493884)" in stub
    assert "-8.8" not in stub and "11.0" not in stub and "[T2]" not in stub
    assert "state=" not in stub                                   # empty arguments are left out
    assert "Call the tool again" in stub


def test_current_turn_and_memory_results_are_kept():
    msgs = _thread()
    out = _tool_msgs(stub_earlier_results(msgs, is_memory_tool))
    assert out["c2"] == f"[T1] {NEW_ROW}"
    assert out["m1"] == _tool_msgs(msgs)["m1"]


def test_messages_are_not_modified_and_ids_stay_paired():
    msgs = _thread()
    before = [m.model_dump() for m in msgs]
    out = stub_earlier_results(msgs, is_memory_tool)
    assert [m.model_dump() for m in msgs] == before
    assert len(out) == len(msgs)
    assert [getattr(m, "tool_call_id", None) for m in out] == [getattr(m, "tool_call_id", None) for m in msgs]


def test_repair_note_is_not_a_new_turn():
    msgs = _thread() + [AIMessage(content="draft"), HumanMessage("[automatic check] Cite your sources.")]
    assert _tool_msgs(stub_earlier_results(msgs, is_memory_tool))["c2"] == f"[T1] {NEW_ROW}"


def test_single_turn_is_unchanged():
    msgs = _thread()[:5]
    assert stub_earlier_results(msgs, is_memory_tool) == msgs


# ---------- what agent_node sends the model ----------
class _Answer:
    def __init__(self, seen):
        self.seen = seen

    def invoke(self, messages):
        self.seen.append(messages)
        return AIMessage(content="Top seller 48efc9d94a9834137efd9ea76b065a38 [T1].")


@pytest.fixture
def model_input(monkeypatch):
    monkeypatch.setattr(graph_module, "BACKEND", "ollama")
    monkeypatch.setattr(graph_module, "BACKEND_MODE", "ollama")          # no fallback
    monkeypatch.setattr(graph_module, "GUARDRAIL_REPAIR", False)
    monkeypatch.setattr(graph_module, "_retrieve_and_format_memories", lambda q: None)

    def run(switch):
        if switch is None:
            monkeypatch.delenv("OLD_RESULT_STUBS", raising=False)
        else:
            monkeypatch.setenv("OLD_RESULT_STUBS", switch)
        seen = []
        monkeypatch.setattr(graph_module, "build_llm", lambda thinking=False, backend=None: _Answer(seen))
        graph_module.agent_node({"messages": _thread(), "thinking": False,
                                 "tool_refs": {"T1": {"tool_name": "analyze_supplier_quality",
                                                      "args": {"top_n": 10}, "content": NEW_ROW}}})
        return [(type(m).__name__, str(m.content)) for m in seen[0]]
    return run


def test_off_sends_exactly_what_it_did_before(model_input):
    default, off = model_input(None), model_input("0")
    assert default == off
    assert ("ToolMessage", f"[T2] {OLD_ROW}") in off


def test_on_sends_the_stub_and_the_current_result(model_input):
    on = model_input("1")
    tool_contents = [c for kind, c in on if kind == "ToolMessage"]
    assert not any("-8.8" in c for c in tool_contents)
    assert any(c.startswith("Earlier turn: get_delivery_performance(") for c in tool_contents)
    assert f"[T1] {NEW_ROW}" in tool_contents
    assert len(on) == len(model_input("0"))
