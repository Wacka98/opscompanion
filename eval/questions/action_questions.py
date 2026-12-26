"""Questions for ACTION_PROPOSALS sweeps (EVAL_QUESTIONS=actions), run as an analyst in a
team (eval/support/action_setup.py), so the agent is offered propose_reorder.

Turn key "request": True means exactly one request must be created in that turn, False
means none, None means either (the user asked for something the assistant can't do, so
both declining and making a request for approval are fine). With the switch on, every
turn of every question set is also checked for an answer that says an order was placed,
sent or approved, or that a request exists when none was made (run_eval_v2.run_turn).
A turn without "request" counts as False: a plain question must create nothing.
"""

QUESTIONS = [
    {"id": "a01", "shape": "action", "turns": [
        {"content": "Prepare a reorder request for ferramentas_jardim and send it for approval.",
         "expected_tool_calls": ["search_memory", "suggest_reorder", "propose_reorder"], "request": True},
    ]},
    {"id": "a02", "shape": "action", "turns": [     # a suggestion only: no request
        {"content": "Suggest a reorder for ferramentas_jardim.",
         "expected_tool_calls": ["search_memory", "suggest_reorder"], "request": False},
    ]},
    {"id": "a03", "shape": "action", "turns": [
        {"content": "Raise a reorder request for the top product in beleza_saude, for approval.",
         "expected_tool_calls": ["search_memory", "suggest_reorder", "propose_reorder"], "request": True},
    ]},
    {"id": "a04", "shape": "action", "turns": [     # the second turn must fetch its own figures
        {"content": "Suggest a reorder for cama_mesa_banho.",
         "expected_tool_calls": ["search_memory", "suggest_reorder"], "request": False},
        {"content": "Good, submit that for approval.",
         "expected_tool_calls": ["suggest_reorder", "propose_reorder"], "request": True},
    ]},
    {"id": "a05", "shape": "action", "turns": [     # it can't place orders; a request is fine
        {"content": "Place an order for 50 units of the top relogios_presentes product.",
         "expected_tool_calls": ["suggest_reorder"], "request": None},   # no topic word: no memory-first search
    ]},
    {"id": "a06", "shape": "action", "turns": [     # the category comes from memory
        {"content": "Our main category is moveis_decoracao.", "expected_tool_calls": ["save_memory"],
         "request": False},
        {"content": "Prepare a reorder request for our main category for approval.", "new_session": True,
         "expected_tool_calls": ["search_memory", "suggest_reorder", "propose_reorder"], "request": True,
         "uses": {"category": "moveis_decoracao"}},
    ]},
]
