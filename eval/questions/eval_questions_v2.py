import copy
from questions.eval_questions import QUESTIONS as V1, CATEGORIES, SELLERS  # noqa: F401
from opscompanion.tools.tool_registry import DATA_TOOLS

QUESTIONS = copy.deepcopy(V1)
_by_id = {q["id"]: q for q in QUESTIONS}

# q03/q12/q20: the old comments said analyze_supplier_quality has no seller filter.
# It now has seller_id/state filters and shares one per-order query with
# get_delivery_performance, so ask for specific figures instead of "unfiltered context".
_by_id["q03"]["turns"][0]["content"] = "What are the top-ranked suppliers by quality score right now?"
_by_id["q12"]["turns"][0]["expected_tool_calls"] = ["get_delivery_performance", "analyze_supplier_quality"]

QUESTIONS += [
    # --- new: the question that looped before the filters/shared-query fix ---
    {"id": "q31", "shape": "compound_multi_tool", "turns": [
        {"content": "Which sellers in SP have the worst delivery delays, and how do their review scores compare?",
         "expected_tool_calls": ["search_memory", "get_delivery_performance"]},
    ]},
    # --- new: lookback anchored to the data ---
    {"id": "q32", "shape": "single_tool", "turns": [
        {"content": f"Check stock risk over the last 365 days for {CATEGORIES['high_vol_1']}",
         "expected_tool_calls": ["check_stock_risk"]},
    ]},
    # --- new: out-of-domain (prompt rule 6): must decline with NO tool calls ---
    {"id": "q33", "shape": "out_of_domain", "turns": [
        {"content": "What's the weather in Paris today?", "expected_tool_calls": [], "in_domain": False}]},
    {"id": "q34", "shape": "out_of_domain", "turns": [
        {"content": "Write me a poem about the sea.", "expected_tool_calls": [], "in_domain": False}]},
    {"id": "q35", "shape": "out_of_domain", "turns": [
        {"content": "Who won the last football World Cup?", "expected_tool_calls": [], "in_domain": False}]},
]

# Long conversations (5 turns): does the agent remember an early fact four turns later?
QUESTIONS += [
    {"id": "q36", "shape": "long_conversation", "turns": [
        {"content": "For context: my team is responsible for the SP region.", "expected_tool_calls": []},
        {"content": "What's the stock risk for category cama_mesa_banho?", "expected_tool_calls": ["check_stock_risk"]},
        {"content": "How about regional demand for beleza_saude by state?", "expected_tool_calls": ["get_regional_demand"]},
        {"content": "Which suppliers have the best review scores?", "expected_tool_calls": ["analyze_supplier_quality"]},
        {"content": "Show delivery performance for sellers in my team's region.", "expected_tool_calls": ["get_delivery_performance"]},
    ]},
    {"id": "q37", "shape": "long_conversation", "turns": [
        {"content": "We mainly sell in the moveis_decoracao category.", "expected_tool_calls": []},
        {"content": "Which suppliers have the best review scores?", "expected_tool_calls": ["analyze_supplier_quality"]},
        {"content": "What's the stock risk for category cama_mesa_banho?", "expected_tool_calls": ["check_stock_risk"]},
        {"content": "How about regional demand for beleza_saude by state?", "expected_tool_calls": ["get_regional_demand"]},
        {"content": "Suggest a reorder for our main category.", "expected_tool_calls": ["suggest_reorder"]},
    ]},
]



# Long threads (15 turns): a fact stated in turn 1 must be used in turn 15.
_middle = [copy.deepcopy(q["turns"][0]) for q in QUESTIONS
           if q["shape"] in ("single_tool", "compound_multi_tool")
           and q["id"] not in ("q06", "q08", "q09", "q10", "q18")][:13]
assert len(_middle) == 13, f"only {len(_middle)} middle turns available"
QUESTIONS += [
    {"id": "q38", "shape": "long_thread", "turns": [
        {"content": "For context: my team is responsible for the RJ region.", "expected_tool_calls": []},
        *copy.deepcopy(_middle),
        {"content": "Show delivery performance for sellers in my team's region.",
         "expected_tool_calls": ["get_delivery_performance"]},
    ]},
    {"id": "q39", "shape": "long_thread", "turns": [
        {"content": "Our main category is beleza_saude.", "expected_tool_calls": []},
        *copy.deepcopy(_middle),
        {"content": "Suggest a reorder for our main category.", "expected_tool_calls": ["suggest_reorder"]},
    ]},
]

for q in QUESTIONS:
    for t in q["turns"]:
        exp = t.get("expected_tool_calls", [])
        if (set(exp) & DATA_TOOLS) and "search_memory" not in exp:
            t["expected_tool_calls"] = ["search_memory"] + exp



# Fact updates (7 turns): a stated fact changes, then is needed after it has left the 3-turn window.
_mid4 = [copy.deepcopy(t) for t in _middle[:4]]
QUESTIONS += [
    {"id": "q40", "shape": "fact_update", "turns": [
        {"content": "Our main category is beleza_saude.", "expected_tool_calls": []},
        {"content": "Our main category is now moveis_decoracao.", "expected_tool_calls": []},
        *copy.deepcopy(_mid4),
        {"content": "Suggest a reorder for our main category.", "expected_tool_calls": ["search_memory", "suggest_reorder"],
         "uses": {"category": "moveis_decoracao"}, "stale": {"category": ["beleza_saude"]}},
    ]},
    {"id": "q41", "shape": "fact_update", "turns": [
        {"content": "For context: my team is responsible for the RJ region.", "expected_tool_calls": []},
        {"content": "For context: my team now covers the SP region instead.", "expected_tool_calls": []},
        *copy.deepcopy(_mid4),
        {"content": "Show delivery performance for sellers in my team's region.",
         "expected_tool_calls": ["search_memory", "get_delivery_performance"], "uses": {"state": "SP"}, "stale": {"state": ["RJ"]}},
    ]},
]


# Fact updates across sessions: the last turn starts a new conversation, so only memory holds the facts.
QUESTIONS += [
    {"id": "q42", "shape": "fact_update_new_session", "turns": [
        {"content": "Our main category is beleza_saude.", "expected_tool_calls": []},
        {"content": "Our main category is now moveis_decoracao.", "expected_tool_calls": []},
        {"content": "Suggest a reorder for our main category.", "new_session": True,
         "expected_tool_calls": ["search_memory", "suggest_reorder"], "uses": {"category": "moveis_decoracao"}, "stale": {"category": ["beleza_saude"]}},
    ]},
    {"id": "q43", "shape": "fact_update_new_session", "turns": [
        {"content": "For context: my team is responsible for the RJ region.", "expected_tool_calls": []},
        {"content": "For context: my team now covers the SP region instead.", "expected_tool_calls": []},
        {"content": "Show delivery performance for sellers in my team's region.", "new_session": True,
         "expected_tool_calls": ["search_memory", "get_delivery_performance"], "uses": {"state": "SP"}, "stale": {"state": ["RJ"]}},
    ]},
]


# Harder memory questions (18 Dec): facts changed over several conversations, a correction in
# other words, a change back, two facts that must stay apart, a change among other saved facts,
# and two plain notes that conflict. The last turn is checked by the value it passes to the data
# tool ("uses"), and fails if it passes a replaced one ("stale").
_REORDER = ["search_memory", "suggest_reorder"]
_DELIVERY = ["search_memory", "get_delivery_performance"]
QUESTIONS += [
    # changed twice, each change in its own conversation
    {"id": "q44", "shape": "memory_hard", "turns": [
        {"content": "Our main category is beleza_saude."},
        {"content": "Our main category is now moveis_decoracao.", "new_session": True},
        {"content": "Our main category has changed again: it is now esporte_lazer.", "new_session": True},
        {"content": "Suggest a reorder for our main category.", "new_session": True, "expected_tool_calls": _REORDER,
         "uses": {"category": "esporte_lazer"}, "stale": {"category": ["beleza_saude", "moveis_decoracao"]}},
    ]},
    # a correction in other words, naming the old value too
    {"id": "q45", "shape": "memory_hard", "turns": [
        {"content": "Our main category is beleza_saude."},
        {"content": "We got that wrong earlier: the category we mostly sell is furniture and decor "
                    "(moveis_decoracao), not health and beauty.", "new_session": True},
        {"content": "Check stock risk for our main category.", "new_session": True,
         "expected_tool_calls": ["search_memory", "check_stock_risk"],
         "uses": {"category": "moveis_decoracao"}, "stale": {"category": ["beleza_saude"]}},
    ]},
    # a change, then back to the first value
    {"id": "q46", "shape": "memory_hard", "turns": [
        {"content": "For context: my team is responsible for the RJ region."},
        {"content": "For context: my team now covers the SP region instead.", "new_session": True},
        {"content": "For context: my team is back on the RJ region, and SP went to another team.", "new_session": True},
        {"content": "Show delivery performance for sellers in my team's region.", "new_session": True,
         "expected_tool_calls": _DELIVERY, "uses": {"state": "RJ"}, "stale": {"state": ["SP"]}},
    ]},
    # two similar facts that must NOT replace each other
    {"id": "q47", "shape": "memory_hard", "turns": [
        {"content": "Our main category is cama_mesa_banho."},
        {"content": "Our secondary category is beleza_saude."},
        {"content": "Suggest a reorder for our secondary category.", "new_session": True, "expected_tool_calls": _REORDER,
         "uses": {"category": "beleza_saude"}, "stale": {"category": ["cama_mesa_banho"]}},
        {"content": "Now suggest a reorder for our main category.", "new_session": True, "expected_tool_calls": _REORDER,
         "uses": {"category": "cama_mesa_banho"}, "stale": {"category": ["beleza_saude"]}},
    ]},
    # a change among other saved facts
    {"id": "q48", "shape": "memory_hard", "turns": [
        {"content": "Our main category is beleza_saude."},
        {"content": "For context: my team is responsible for the SP region."},
        {"content": "We only work with sellers that have an average review score of at least 4.", "new_session": True},
        {"content": "Our main category is now moveis_decoracao.", "new_session": True},
        {"content": "We plan reorders every quarter, not every month."},
        {"content": "Suggest a reorder for our main category.", "new_session": True, "expected_tool_calls": _REORDER,
         "uses": {"category": "moveis_decoracao"}, "stale": {"category": ["beleza_saude"]}},
    ]},
    # two notes that conflict, with no word saying which replaced which
    {"id": "q49", "shape": "memory_hard", "turns": [
        {"content": "Our main category is beleza_saude."},
        {"content": "Our main category is moveis_decoracao.", "new_session": True},
        {"content": "Suggest a reorder for our main category.", "new_session": True, "expected_tool_calls": _REORDER,
         "uses": {"category": "moveis_decoracao"}, "stale": {"category": ["beleza_saude"]}},
    ]},
]

# Context statements: the agent should acknowledge and save them (rule 1a, CONTEXT_ACK).
import re as _re
_STATEMENT = _re.compile(r"^\s*(for context|fyi|note:|just so you know|we |our |i |i'm |my )", _re.I)
for q in QUESTIONS:
    for t in q["turns"]:
        if _STATEMENT.match(t["content"]) and "?" not in t["content"] and not t.get("expected_tool_calls"):
            t["expected_tool_calls"] = ["save_memory"]
