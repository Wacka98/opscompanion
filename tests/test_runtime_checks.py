"""Runtime checks (opscompanion/guardrails/runtime_checks.py): log-only spans for
tool output contracts and numeric grounding, recorded by the real graph nodes."""
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

import opscompanion.graph as graph_module
from opscompanion.guardrails import runtime_checks


@pytest.fixture
def spans(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(runtime_checks, "tracer", provider.get_tracer("test"))
    return lambda name: [s for s in exporter.get_finished_spans() if s.name == name]


def _call(name, args, call_id="c1"):
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


# ---------- tool output contracts, from tool_node ----------
def test_every_data_tool_call_gets_a_contract_span(fixture_db, spans):
    calls = [_call("get_delivery_performance", {"state": "SP"}, "c1"),
             _call("check_stock_risk", {"category": "artes"}, "c2")]     # no-data reply
    graph_module.tool_node({"messages": [AIMessage(content="", tool_calls=calls)]})
    got = spans("tool_output_contract")
    assert [(s.attributes["tool.name"], s.attributes["tool.ref"]) for s in got] == [
        ("get_delivery_performance", "T1"), ("check_stock_risk", "T2")]
    assert all(s.attributes["contract.ok"] for s in got)
    assert all(s.status.status_code != StatusCode.ERROR for s in got)


def test_broken_contract_is_an_error_span_and_the_model_still_gets_the_result(fixture_db, spans,
                                                                              monkeypatch):
    broken = json.dumps([{"region": "SP", "total_orders": "12"}])   # text count, missing fields
    tool = graph_module.TOOLS_BY_NAME["get_regional_demand"]
    monkeypatch.setattr(type(tool), "invoke", lambda self, args, config=None: broken)
    out = graph_module.tool_node({"messages": [AIMessage(content="", tool_calls=[
        _call("get_regional_demand", {})])]})
    assert out["messages"][0].content == f"[T1] {broken}"           # unchanged for the model
    (s,) = spans("tool_output_contract")
    assert s.status.status_code == StatusCode.ERROR and s.attributes["contract.ok"] is False
    assert any("total_orders" in v for v in s.attributes["contract.violations"])


def test_memory_tools_have_no_contract_span(spans):
    assert runtime_checks.record_contract("search_memory", "M1", "No relevant memories found.") == []
    assert spans("tool_output_contract") == []


# ---------- numeric grounding, from agent_node ----------
class _Answer:
    def __init__(self, text, seen):
        self.text, self.seen = text, seen

    def invoke(self, messages):
        self.seen.append([str(m.content) for m in messages])
        return AIMessage(content=self.text)


@pytest.fixture
def answer_with(monkeypatch):
    monkeypatch.setattr(graph_module, "BACKEND", "ollama")
    monkeypatch.setattr(graph_module, "BACKEND_MODE", "ollama")          # no fallback
    monkeypatch.setattr(graph_module, "GUARDRAIL_REPAIR", False)
    monkeypatch.setattr(graph_module, "_retrieve_and_format_memories", lambda q: None)
    seen = []

    def run(text):
        monkeypatch.setattr(graph_module, "build_llm",
                            lambda thinking=False, backend=None: _Answer(text, seen))
        content = '[{"seller_id":"S1","late_pct":64.3,"total_orders":14}]'
        state = {"messages": [HumanMessage("Which SP seller is latest?"),
                              AIMessage(content="", tool_calls=[_call("get_delivery_performance",
                                                                      {"state": "SP"})]),
                              ToolMessage(content=f"[T1] {content}", tool_call_id="c1",
                                          name="get_delivery_performance")],
                 "thinking": False,
                 "tool_refs": {"T1": {"tool_name": "get_delivery_performance",
                                      "args": {"state": "SP"}, "content": content}}}
        return graph_module.agent_node(state), seen
    return run


def test_grounded_answer_is_ok(answer_with, spans):
    out, _ = answer_with("S1 is late on 64.3 % of its 14 orders [T1].")
    (s,) = spans("numeric_grounding")
    assert s.attributes["grounding.ok"] is True and s.attributes["grounding.checked"] == 1
    assert s.status.status_code != StatusCode.ERROR


def test_ungrounded_number_is_flagged_but_not_an_error(answer_with, spans):
    out, _ = answer_with("S1 is late on 64.3 % of orders, about 24 % of all late orders [T1].")
    (s,) = spans("numeric_grounding")
    assert s.attributes["grounding.ok"] is False
    assert list(s.attributes["grounding.ungrounded"]) == ["24"]
    assert s.status.status_code != StatusCode.ERROR
    assert out["messages"][0].content.startswith("S1 is late")       # the answer is unchanged


def test_checks_do_not_change_what_the_model_sees(answer_with, spans, monkeypatch):
    _, seen_on = answer_with("64.3 % [T1]")
    monkeypatch.setattr(runtime_checks, "record_grounding", lambda *a, **k: [])
    _, seen_off = answer_with("64.3 % [T1]")
    assert seen_on[0] == seen_off[1]


def test_tool_call_turns_are_not_grounded(spans, monkeypatch, answer_with):
    monkeypatch.setattr(graph_module, "MEMORY_FIRST", False)             # the model runs this turn
    calls = []
    monkeypatch.setattr(graph_module, "build_llm", lambda thinking=False, backend=None: type(
        "M", (), {"invoke": lambda self, m: calls.append(1) or AIMessage(content="", tool_calls=[
            _call("check_stock_risk", {})])})())
    out = graph_module.agent_node({"messages": [HumanMessage("stock risk 2018?")], "thinking": False})
    assert calls == [1] and out["messages"][0].tool_calls
    assert spans("numeric_grounding") == []
