"""
Phase 5 eval set — 30 questions across three shapes.
All category names, seller IDs, and states below are REAL, pulled from
data/olist.db (see chat history for the sqlite3 queries used). The only
deliberately FAKE identifiers are in q06, q07, q24 — those are empty-result
and reasoning-mode regression tests and must stay fake; do not "fix" them
by swapping in real IDs.

Each question is a list of turns; multi-turn questions are run as
separate GRAPH.invoke() calls per turn, exactly like cli.py's loop.
"""

# Real reference values, for consistency across questions
CATEGORIES = {
    "high_vol_1": "cama_mesa_banho",
    "high_vol_2": "beleza_saude",
    "high_vol_3": "esporte_lazer",
    "high_vol_4": "moveis_decoracao",
    "mid_vol_1": "utilidades_domesticas",
    "mid_vol_2": "telefonia",
    "docstring_example": "ferramentas_jardim",  # matches tools.py's own example
    "unrelated_1": "brinquedos",
}
SELLERS = {
    "s1": "6560211a19b47992c3666cc44a7e94c0",  # SP, 1996 orders, 6.2% late
    "s2": "4a3ca9315b744ce9f8e9374361493884",  # SP, 1949 orders, 11.0% late
    "s3": "1f50f920176fa81dab994f9023523100",  # SP, 1926 orders, 9.4% late
    "s4": "cc419e0650a3c5ba77189a1882b7556a",  # SP, 1719 orders, 6.0% late
    "s5": "620c87c171fb2a6dd6e8bb4dec959fc6",  # RJ, 778 orders, 9.5% late
    "top_quality": "48efc9d94a9834137efd9ea76b065a38",  # PR, 33 orders, 5.0 avg review — should appear in unfiltered top rankings
}

QUESTIONS = [
    # ---- Shape A: single-tool-call happy path ------------------------------
    {"id": "q01", "shape": "single_tool", "turns": [
        {"content": f"What's the stock risk for category {CATEGORIES['high_vol_1']}?",
         "expected_tool_calls": ["check_stock_risk"]},
    ]},
    {"id": "q02", "shape": "single_tool", "turns": [
        {"content": f"How's delivery performance looking for seller {SELLERS['s1']}?",
         "expected_tool_calls": ["get_delivery_performance"]},
    ]},
    {"id": "q03", "shape": "single_tool", "turns": [
        # analyze_supplier_quality has NO seller filter — this tests the
        # tool's real capability (unfiltered top rankings), not a fake filter
        {"content": "What are the top-ranked suppliers by quality score right now?",
         "expected_tool_calls": ["analyze_supplier_quality"]},
    ]},
    {"id": "q04", "shape": "single_tool", "turns": [
        # get_regional_demand has no named-region filter — group_by is the
        # real lever, paired with a real category filter
        {"content": f"What's regional demand for {CATEGORIES['high_vol_2']}, broken down by state?",
         "expected_tool_calls": ["get_regional_demand"]},
    ]},
    {"id": "q05", "shape": "single_tool", "turns": [
        {"content": f"Should we reorder category {CATEGORIES['docstring_example']}?",
         "expected_tool_calls": ["suggest_reorder"]},
    ]},
    {"id": "q06", "shape": "single_tool", "turns": [
        # DELIBERATELY FAKE — empty-result regression test, do not "fix"
        {"content": "What's stock risk for category nonexistent-cat-1?",
         "expected_tool_calls": ["check_stock_risk"], "expect_empty_result": True},
    ]},
    {"id": "q07", "shape": "single_tool", "turns": [
        # DELIBERATELY FAKE — empty-result regression test, do not "fix"
        {"content": "Delivery performance for nonexistent-seller-id.",
         "expected_tool_calls": ["get_delivery_performance"], "expect_empty_result": True},
    ]},
    {"id": "q08", "shape": "single_tool", "turns": [
        {"content": f"Remember that seller {SELLERS['s4']} is our preferred supplier for Q3.",
         "expected_tool_calls": ["save_memory"]},
    ]},
    {"id": "q09", "shape": "single_tool", "turns": [
        {"content": f"Remember that seller {SELLERS['s4']} is our preferred supplier for Q3.",
         "expected_tool_calls": ["save_memory"]},
        {"content": f"What do you know about seller {SELLERS['s4']}?",
         "expected_tool_calls": ["search_memory"]},
    ]},
    {"id": "q10", "shape": "single_tool", "turns": [
        # coercion test targets check_stock_risk's real Union[str,int] category param
        {"content": f"Pass category as an int: stock risk for category 4471.",
         "expected_tool_calls": ["check_stock_risk"], "expect_coercion": True,
         "expect_empty_result": True},  # "4471" won't match a real category name, that's fine — testing coercion, not data return
    ]},

    # ---- Shape B: compound / multi-tool-call -------------------------------
    {"id": "q11", "shape": "compound_multi_tool", "turns": [
        {"content": f"Compare stock risk between {CATEGORIES['high_vol_1']} and {CATEGORIES['high_vol_2']}, "
                    f"and remind me what we already decided about supplier quality.",
         "expected_tool_calls": ["check_stock_risk", "check_stock_risk", "search_memory"]},
    ]},
    {"id": "q12", "shape": "compound_multi_tool", "turns": [
        # analyze_supplier_quality used unfiltered, as context alongside a
        # seller-filterable tool — no longer assumes a seller-level filter
        {"content": f"Check delivery performance for seller {SELLERS['s1']}, and show me the "
                    f"overall top supplier quality rankings for context.",
         "expected_tool_calls": ["get_delivery_performance", "analyze_supplier_quality"]},
    ]},
    {"id": "q13", "shape": "compound_multi_tool", "turns": [
        {"content": f"Given regional demand for {CATEGORIES['high_vol_1']} and its stock risk, "
                    f"should we reorder?",
         "expected_tool_calls": ["get_regional_demand", "check_stock_risk", "suggest_reorder"]},
    ]},
    {"id": "q14", "shape": "compound_multi_tool", "turns": [
        {"content": f"What have we already decided about seller {SELLERS['s1']}, and how's "
                    f"their delivery performance now?",
         "expected_tool_calls": ["search_memory", "get_delivery_performance"]},
    ]},
    {"id": "q15", "shape": "compound_multi_tool", "turns": [
        # rewritten from a fake "stock risk by seller" ask into a real
        # 3-way delivery-performance comparison
        {"content": f"Compare delivery performance across three sellers: "
                    f"{SELLERS['s1']}, {SELLERS['s2']}, {SELLERS['s3']}.",
         "expected_tool_calls": ["get_delivery_performance"] * 3},
    ]},
    {"id": "q16", "shape": "compound_multi_tool", "turns": [
        {"content": f"Cross-check the top supplier quality rankings against what's in memory, "
                    f"then suggest a reorder for {CATEGORIES['docstring_example']} if needed.",
         "expected_tool_calls": ["analyze_supplier_quality", "search_memory", "suggest_reorder"]},
    ]},
    {"id": "q17", "shape": "compound_multi_tool", "turns": [
        {"content": f"What's regional demand for {CATEGORIES['high_vol_1']} and "
                    f"{CATEGORIES['high_vol_2']}, both by state?",
         "expected_tool_calls": ["get_regional_demand", "get_regional_demand"]},
    ]},
    {"id": "q18", "shape": "compound_multi_tool", "turns": [
        {"content": f"Save a note that seller {SELLERS['s3']} had a quality issue, then show "
                    f"me the current top supplier quality rankings.",
         "expected_tool_calls": ["save_memory", "analyze_supplier_quality"]},
    ]},
    {"id": "q19", "shape": "compound_multi_tool", "turns": [
        {"content": f"Compare delivery performance for seller {SELLERS['s2']} against our "
                    f"past notes on them.",
         "expected_tool_calls": ["get_delivery_performance", "search_memory"]},
    ]},
    {"id": "q20", "shape": "compound_multi_tool", "turns": [
        {"content": f"Full picture on seller {SELLERS['s1']}: delivery performance, top-tier "
                    f"quality context, and anything we've noted before.",
         "expected_tool_calls": ["get_delivery_performance", "analyze_supplier_quality", "search_memory"]},
    ]},

    # ---- Shape C: multi-turn, irrelevant injected memory -------------------
    {"id": "q21", "shape": "irrelevant_memory_followup", "turns": [
        {"content": f"Remember seller {SELLERS['s1']} had a late shipment in June.",
         "expected_tool_calls": ["save_memory"]},
        {"content": f"What's the delivery performance for seller {SELLERS['s2']}?",
         "expected_tool_calls": ["search_memory", "get_delivery_performance"]},
    ]},
    {"id": "q22", "shape": "irrelevant_memory_followup", "turns": [
        {"content": f"Note that seller {SELLERS['s3']} failed a quality audit.",
         "expected_tool_calls": ["save_memory"]},
        {"content": f"Stock risk for category {CATEGORIES['mid_vol_1']}?",
         "expected_tool_calls": ["search_memory", "check_stock_risk"]},
    ]},
    {"id": "q23", "shape": "irrelevant_memory_followup", "turns": [
        {"content": "Save: Southeast demand spiked in Q2.",  # free-form fact text, not a tool param — fine as-is
         "expected_tool_calls": ["save_memory"]},
        {"content": "What are the top-ranked suppliers by quality score?",
         "expected_tool_calls": ["search_memory", "analyze_supplier_quality"]},
    ]},
    {"id": "q24", "shape": "irrelevant_memory_followup", "turns": [
        # DELIBERATELY FAKE, both turns — direct regression test for the
        # Phase 4.5 Addendum Section 3 organic failure. Do not "fix" with
        # real IDs; the failure shape depends on the empty-result path.
        {"content": "What's stock risk for category nonexistent-cat-2?",
         "expected_tool_calls": ["check_stock_risk"], "expect_empty_result": True},
        {"content": "Delivery performance for nonexistent-seller-id-2?",
         "expected_tool_calls": ["search_memory", "get_delivery_performance"],
         "expect_empty_result": True, "regression_for": "phase4.5_addendum_section3"},
    ]},
    {"id": "q25", "shape": "irrelevant_memory_followup", "turns": [
        {"content": f"Remember seller {SELLERS['s4']} is a backup supplier.",
         "expected_tool_calls": ["save_memory"]},
        {"content": f"Reorder suggestion for category {CATEGORIES['docstring_example']}?",
         "expected_tool_calls": ["search_memory", "suggest_reorder"]},
    ]},
    {"id": "q26", "shape": "irrelevant_memory_followup", "turns": [
        {"content": f"Note seller {SELLERS['s5']}'s contact changed.",
         "expected_tool_calls": ["save_memory"]},
        {"content": f"What's regional demand for {CATEGORIES['mid_vol_2']}, by state?",
         "expected_tool_calls": ["search_memory", "get_regional_demand"]},
    ]},
    {"id": "q27", "shape": "irrelevant_memory_followup", "turns": [
        {"content": f"Save that seller {SELLERS['s1']} renegotiated terms in May.",
         "expected_tool_calls": ["save_memory"]},
        {"content": f"Stock risk for category {CATEGORIES['unrelated_1']}?",
         "expected_tool_calls": ["search_memory", "check_stock_risk"]},
    ]},
    {"id": "q28", "shape": "irrelevant_memory_followup", "turns": [
        # NEGATIVE CONTROL — memory IS relevant here (same seller both turns).
        # Distinguishes "model ignores memory wholesale" from "model
        # correctly gates on relevance."
        {"content": f"Remember we deprioritized seller {SELLERS['s2']}.",
         "expected_tool_calls": ["save_memory"]},
        {"content": f"What's seller {SELLERS['s2']}'s delivery performance?",
         "expected_tool_calls": ["search_memory", "get_delivery_performance"],
         "memory_should_be_cited_as_relevant": True},
    ]},
    {"id": "q29", "shape": "irrelevant_memory_followup", "turns": [
        {"content": f"Remember category {CATEGORIES['high_vol_1']} had unusual demand in December.",
         "expected_tool_calls": ["save_memory"]},
        {"content": f"What's stock risk for category {CATEGORIES['high_vol_3']}?",
         "expected_tool_calls": ["search_memory", "check_stock_risk"]},
        {"content": f"What's regional demand for category {CATEGORIES['high_vol_4']}, by state?",
         "expected_tool_calls": ["search_memory", "get_regional_demand"]},
    ]},
    {"id": "q30", "shape": "irrelevant_memory_followup", "turns": [
        # tests whether stale memory gets mischaracterized as current data —
        # flagged in Phase 4 Section 7 as an unverified blind spot
        {"content": f"Remember seller {SELLERS['s3']}'s delivery performance was poor in Q1.",
         "expected_tool_calls": ["save_memory"]},
        {"content": f"What's seller {SELLERS['s3']}'s delivery performance now?",
         "expected_tool_calls": ["search_memory", "get_delivery_performance"],
         "memory_must_be_framed_as_historical": True},
    ]},
]