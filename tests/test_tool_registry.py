import types

import pytest

from opscompanion.graph import TOOLS
from opscompanion.guardrails.guardrail_rules import load_contracts
from opscompanion.actions.tool import ACTION_TOOLS as ACTION_TOOL_OBJECTS
from opscompanion.tools.tool_registry import (ACTION_TOOLS, TOOL_NAMES, REGISTRY, bind_order,
                                              prompt_tool_list, tools_in_bind_order)


def test_registry_matches_bound_tools():
    assert {t.name for t in TOOLS} == set(TOOL_NAMES) - ACTION_TOOLS
    assert [t.name for t in TOOLS] == bind_order()


def test_bind_order_is_the_shipped_order():
    """Memory tools first, then data tools: the order the model has always been given
    (the tool schema snapshot holds the whole schema; this names the rule)."""
    assert bind_order() == ["save_memory", "search_memory", "check_stock_risk",
                            "get_delivery_performance", "analyze_supplier_quality",
                            "get_regional_demand", "suggest_reorder"]


def test_a_registered_tool_missing_from_the_code_is_named():
    with pytest.raises(LookupError, match="suggest_reorder"):
        tools_in_bind_order(types.SimpleNamespace(__name__="stub", **{
            n: object() for n in bind_order() if n != "suggest_reorder"}))


def test_every_entry_is_complete():
    for t in REGISTRY:
        assert t["kind"] in ("data", "memory", "action"), t
        assert t.get("summary"), t


def test_contracts_reference_registered_tools():
    for c in load_contracts():
        assert c["requires_tool"] in TOOL_NAMES, c["name"]


def test_action_tools_are_registered_but_not_bound():
    """propose_reorder is registered, never in TOOLS (graph.build_llm adds it when offered),
    and listed in the prompt only when offered."""
    assert ACTION_TOOLS == {"propose_reorder"} == {t.name for t in ACTION_TOOL_OBJECTS}
    assert not ACTION_TOOLS & {t.name for t in TOOLS}
    assert "propose_reorder" not in [t["name"] for t in prompt_tool_list()]
    assert [t["name"] for t in prompt_tool_list(actions=True)][-1] == "propose_reorder"
