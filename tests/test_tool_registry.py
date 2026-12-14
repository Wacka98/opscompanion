import types

import pytest

from opscompanion.graph import TOOLS
from opscompanion.guardrails.guardrail_rules import load_contracts
from opscompanion.tools.tool_registry import TOOL_NAMES, REGISTRY, bind_order, tools_in_bind_order


def test_registry_matches_bound_tools():
    assert {t.name for t in TOOLS} == set(TOOL_NAMES)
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
        assert t["kind"] in ("data", "memory"), t
        assert t.get("summary"), t


def test_contracts_reference_registered_tools():
    for c in load_contracts():
        assert c["requires_tool"] in TOOL_NAMES, c["name"]
