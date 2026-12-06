import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from opscompanion.graph import GRAPH

question = "Which product categories are at risk and who should I reorder from?"

state_input = {"messages": [{"role": "user", "content": question}], "thinking": False}

try:
    result = GRAPH.invoke(state_input, config={"recursion_limit": 15})
    print("\n\nFINAL MESSAGES:")
    for m in result["messages"]:
        print(f"  {type(m).__name__}: {getattr(m, 'content', m)}")
except Exception as e:
    print(f"\n\n⚠️ ERROR: {e}")