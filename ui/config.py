import os

UI_TIMEOUT = int(os.getenv("UI_TIMEOUT", "240"))  # seconds before the UI stops waiting
AVATAR = ":material/warehouse:"

TOOL_LABELS = {
    "search_memory": "Checking long-term memory",
    "save_memory": "Saving to long-term memory",
    "check_stock_risk": "Analyzing sales velocity and stock risk",
    "get_delivery_performance": "Reviewing delivery performance",
    "analyze_supplier_quality": "Scoring supplier quality",
    "get_regional_demand": "Mapping regional demand",
    "suggest_reorder": "Building a reorder recommendation",
    "propose_reorder": "Preparing a reorder request for approval",
}

TIPS = [
    "Every number in an answer carries a tag like [T2] that links it to the tool result behind it.",
    "The assistant checks long-term memory first, so past decisions can shape the answer.",
    "Expand the tool trace after an answer to see the exact arguments and raw results.",
    "Thinking mode changes which tool results get cited, not how accurate the claims are.",
    "The Data tab shows the raw tables these tools query. You can browse it while the assistant works.",
    "The assistant is read-only: it can analyze and advise, but it can't change your data.",
]

EXAMPLES = [
    "Which product categories are at risk of stockout?",
    "Which sellers in SP have the worst delivery delays?",
    "Rank the top suppliers by quality",
    "Where is demand highest for cama_mesa_banho?",
]

FOLLOWUPS = {
    "check_stock_risk": [
        "Suggest a reorder for the top category",
        "Where is demand highest for the top category?",
        "Which sellers have the worst delivery delays?",
    ],
    "get_delivery_performance": [
        "Rank the top suppliers by quality",
        "Which product categories are at risk of stockout?",
        "Which states have the highest demand?",
    ],
    "analyze_supplier_quality": [
        "Which sellers in SP have the worst delivery delays?",
        "Which product categories are at risk of stockout?",
        "Suggest a reorder for the top category",
    ],
    "get_regional_demand": [
        "Which product categories are at risk of stockout?",
        "Which sellers in SP have the worst delivery delays?",
        "Rank the top suppliers by quality",
    ],
    "suggest_reorder": [
        "Rank the top suppliers by quality",
        "Where is demand highest for this category?",
        "Which product categories are at risk of stockout?",
    ],
}

GENERIC = [
    "Which states have the highest demand?",
    "Which product categories are at risk of stockout?",
    "Rank the top suppliers by quality",
] 