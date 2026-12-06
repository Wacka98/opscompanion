from opscompanion.graph import TOOLS
from opscompanion.guardrails.guardrail_rules import load_contracts
from opscompanion.tools.tool_registry import TOOL_NAMES, REGISTRY


def test_registry_matches_bound_tools():
    assert {t.name for t in TOOLS} == set(TOOL_NAMES)


def test_every_entry_is_complete():
    for t in REGISTRY:
        assert t["kind"] in ("data", "memory"), t
        assert t.get("summary"), t


def test_contracts_reference_registered_tools():
    for c in load_contracts():
        assert c["requires_tool"] in TOOL_NAMES, c["name"]
