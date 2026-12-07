import copy
from eval_questions import QUESTIONS as V1, CATEGORIES, SELLERS  # noqa: F401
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
        {"content": "Suggest a reorder for our main category.", "expected_tool_calls": ["search_memory", "suggest_reorder"]},
    ]},
    {"id": "q41", "shape": "fact_update", "turns": [
        {"content": "For context: my team is responsible for the RJ region.", "expected_tool_calls": []},
        {"content": "For context: my team now covers the SP region instead.", "expected_tool_calls": []},
        *copy.deepcopy(_mid4),
        {"content": "Show delivery performance for sellers in my team's region.",
         "expected_tool_calls": ["search_memory", "get_delivery_performance"]},
    ]},
]


# Fact updates across sessions: the last turn starts a new conversation, so only memory holds the facts.
QUESTIONS += [
    {"id": "q42", "shape": "fact_update_new_session", "turns": [
        {"content": "Our main category is beleza_saude.", "expected_tool_calls": []},
        {"content": "Our main category is now moveis_decoracao.", "expected_tool_calls": []},
        {"content": "Suggest a reorder for our main category.", "new_session": True,
         "expected_tool_calls": ["search_memory", "suggest_reorder"]},
    ]},
    {"id": "q43", "shape": "fact_update_new_session", "turns": [
        {"content": "For context: my team is responsible for the RJ region.", "expected_tool_calls": []},
        {"content": "For context: my team now covers the SP region instead.", "expected_tool_calls": []},
        {"content": "Show delivery performance for sellers in my team's region.", "new_session": True,
         "expected_tool_calls": ["search_memory", "get_delivery_performance"]},
    ]},
]

# Context statements: the agent should acknowledge and save them (rule 1a, CONTEXT_ACK).
import re as _re
_STATEMENT = _re.compile(r"^\s*(for context|fyi|note:|just so you know|we |our |i |i'm |my )", _re.I)
for q in QUESTIONS:
    for t in q["turns"]:
        if _STATEMENT.match(t["content"]) and "?" not in t["content"] and not t.get("expected_tool_calls"):
            t["expected_tool_calls"] = ["save_memory"]
