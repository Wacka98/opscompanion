"""Behaviour switches: the one list of names and defaults.

enabled() reads the environment on every call, so tests can use
monkeypatch.setenv. Modules that read a switch at import keep doing so.
"""
import os

SWITCHES = {
    "MEMORY_FIRST": True,
    "GUARDRAIL_REPAIR": True,
    "CONTEXT_MGMT": False,
    "HYBRID_MEMORY": False,
    "STOCK_DESC_V2": False,
    "CONTEXT_ACK": False,
    "EVAL_FULL_HISTORY": False,
}


def enabled(name: str) -> bool:
    """True if the switch is on. An unknown name raises KeyError, so typos fail loudly."""
    return os.environ.get(name, "1" if SWITCHES[name] else "0") == "1"


def snapshot() -> dict:
    """Every switch with its current value, for sweep lineage."""
    return {name: enabled(name) for name in SWITCHES}
