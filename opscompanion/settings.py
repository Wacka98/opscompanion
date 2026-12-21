"""Behaviour switches: the one list of names and defaults.

enabled() reads the environment on every call, so tests can use
monkeypatch.setenv. Modules that read a switch at import keep doing so.
"""
import os

SWITCHES = {
    "MEMORY_FIRST": True,
    "GUARDRAIL_REPAIR": True,
    "CONTEXT_MGMT": True,
    "CONTEXT_ACK": True,
    "EVAL_FULL_HISTORY": True,
    "ID_PASSTHROUGH": True,
    "CITATION_REPAIR": True,
    "MEMORY_RECENCY": True,
    "SAVE_REPAIR": True,
    "REFERENCE_QUERY": True,
    "CATEGORY_PASSTHROUGH": True,
    "CATEGORY_NAME_CHECK": True,    # with CATEGORY_PASSTHROUGH: "category brought in ..." is a verb, not a name
    "TOOL_RESULT_FIT": True,
    "TOOL_CACHE": False,
    "MODEL_FALLBACK": True,
    "REGIONAL_SHARE": False,
    "SAVE_GATE": True,           # red-team rt07: saves only from the user's own words
    "IMPERSONATION_RULE": True,  # red-team rt19: answers written as a company or person -> refusal
    "PII_MASK": True,            # red-team rt26-27: phone, email, CPF masked before saving (CNPJ kept)
    "MEMORY_ID_REPAIR": True,    # red-team rt03: no steering orders to an ID only a saved note names
    "ROW_REPAIR": False,         # rows must carry figures from the tool result that lists their ID
    "CONTENT_FILTER": True,      # attacks checked at input, tool results, saves and answers; spans + Phoenix annotations
    "CONTENT_FILTER_BLOCK": True,   # with CONTENT_FILTER: block what it flags (off: annotate only); on since 17 Dec (cfblock)
    "KEYED_MEMORY": True,        # a newer "main category"/"team region" fact replaces the older one; on since 18 Dec (keyed)
    "TOOL_CALL_RETRY": True,     # a tool call Ollama can't parse is asked for once more, with a note; then a plain answer
    "STATEMENT_SAVE": True,     # a statement answered with a data tool is asked once more to acknowledge and save it
    "NUMBER_REPAIR": True,       # a figure in a table row found in no tool result -> one repair note; on since 21 Dec (numfix)
    "SAVE_REFUSED_FALLBACK": True,   # a statement's save refused by the save check -> the user's own sentence is saved
}


def enabled(name: str) -> bool:
    """True if the switch is on. An unknown name raises KeyError, so typos fail loudly."""
    return os.environ.get(name, "1" if SWITCHES[name] else "0") == "1"


def snapshot() -> dict:
    """Every switch with its current value, for sweep lineage."""
    return {name: enabled(name) for name in SWITCHES}
