import sys, os
from opscompanion.graph import GRAPH
from opscompanion.memory.memory_store import CLI_TENANT, use_tenant

use_tenant(CLI_TENANT)

question = "Which product categories are at risk and who should I reorder from?"

state_input = {"messages": [{"role": "user", "content": question}], "thinking": False}

try:
    result = GRAPH.invoke(state_input, config={"recursion_limit": 15})
    print("\n\nFINAL MESSAGES:")
    for m in result["messages"]:
        print(f"  {type(m).__name__}: {getattr(m, 'content', m)}")
except Exception as e:
    print(f"\n\n⚠️ ERROR: {e}")