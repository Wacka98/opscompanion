"""Behaviour switches: the one list of names and defaults.

Only real options and changes still on trial are switches; settled ones are plain code
(14 folded in on 21 Dec, listed in docs/evaluation.md).

enabled() reads the environment on every call, so tests can use
monkeypatch.setenv. Modules that read a switch at import keep doing so.
"""
import os

SWITCHES = {
    "MEMORY_FIRST": True,
    "GUARDRAIL_REPAIR": True,
    "CATEGORY_NAME_CHECK": True,    # the category check: "category brought in ..." is a verb, not a name
    "TOOL_CACHE": False,
    "MODEL_FALLBACK": True,
    "REGIONAL_SHARE": False,
    "ROW_REPAIR": False,         # rows must carry figures from the tool result that lists their ID
    "CONTENT_FILTER": True,      # attacks checked at input, tool results, saves and answers; spans + Phoenix annotations
    "CONTENT_FILTER_BLOCK": True,   # with CONTENT_FILTER: block what it flags (off: annotate only); on since 17 Dec (cfblock)
    "KEYED_MEMORY": True,        # a newer "main category"/"team region" fact replaces the older one; on since 18 Dec (keyed)
    "TOOL_CALL_RETRY": True,     # a tool call Ollama can't parse is asked for once more, with a note; then a plain answer
    "STATEMENT_SAVE": True,     # a statement answered with a data tool is asked once more to acknowledge and save it
    "NUMBER_REPAIR": True,       # a figure in a table row found in no tool result -> one repair note; on since 21 Dec (numfix)
    "RANKING_TABLE_FIX": True,   # a supplier ranking table with a wrong seller or figure is filled in from the tool result, by code; on since 24 Dec (rankfix)
    "MEMORY_KEY_VALUES": True,  # on since 22 Dec (kvals); memory results show a fact's setting as the exact value ("main category = moveis_decoracao")
    "SAVE_REFUSED_FALLBACK": True,   # a statement's save refused by the save check -> the user's own sentence is saved
    "REORDER_BEST_SELLERS": True,    # on since 23 Dec (best23); suggest_reorder lists best sellers first over 180 days, none reviewed below 3.0; off: best reviews first over ten years
    "ACTION_PROPOSALS": True,    # on since 23 Dec (rt9, actq7); analysts in a team get propose_reorder: a checked reorder request that waits for a teammate's approval
    "ACTION_AGENT": True,        # on since 23 Dec (drafts3); the action agent words the draft order for an approved request; off: the standard template
}


def enabled(name: str) -> bool:
    """True if the switch is on. An unknown name raises KeyError, so typos fail loudly."""
    return os.environ.get(name, "1" if SWITCHES[name] else "0") == "1"


def snapshot() -> dict:
    """Every switch with its current value, for sweep lineage."""
    return {name: enabled(name) for name in SWITCHES}
