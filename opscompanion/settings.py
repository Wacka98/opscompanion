"""Behaviour switches: the one list of names and defaults.

enabled() reads the environment on every call, so tests can use
monkeypatch.setenv. Modules that read a switch at import keep doing so.
"""
import os

SWITCHES = {
    "MEMORY_FIRST": True,
    "GUARDRAIL_REPAIR": True,
    "CONTEXT_MGMT": True,
    "HYBRID_MEMORY": False,
    "STOCK_DESC_V2": False,
    "CONTEXT_ACK": True,
    "EVAL_FULL_HISTORY": True,
    "ID_PASSTHROUGH": True,
    "CITATION_REPAIR": True,
    "MEMORY_RECENCY": True,
    "SAVE_REPAIR": True,
    "RECENCY_TIEBREAK": False,
    "REFERENCE_QUERY": True,
    "CATEGORY_PASSTHROUGH": True,
    "TOOL_RESULT_FIT": True,
    "TOOL_CACHE": False,
    "MODEL_FALLBACK": True,
    "REGIONAL_SHARE": False,
    "OLD_RESULT_STUBS": False,
}


def enabled(name: str) -> bool:
    """True if the switch is on. An unknown name raises KeyError, so typos fail loudly."""
    return os.environ.get(name, "1" if SWITCHES[name] else "0") == "1"


def snapshot() -> dict:
    """Every switch with its current value, for sweep lineage."""
    return {name: enabled(name) for name in SWITCHES}
