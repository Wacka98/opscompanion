import copy
from eval_questions import QUESTIONS as V1, CATEGORIES, SELLERS  # noqa: F401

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

DATA_TOOLS = {"check_stock_risk", "get_delivery_performance", "analyze_supplier_quality",
              "get_regional_demand", "suggest_reorder"}
for q in QUESTIONS:
    for t in q["turns"]:
        exp = t.get("expected_tool_calls", [])
        if (set(exp) & DATA_TOOLS) and "search_memory" not in exp:
            t["expected_tool_calls"] = ["search_memory"] + exp