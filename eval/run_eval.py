"""
Runs the 30-question set under both reasoning modes (think off / think on).
Each question runs in its own isolated Qdrant collection (episodic_memory_eval,
wiped before every question) so eval-planted memories never leak into other
questions or into the real episodic_memory collection.
"""
import json
import os
import sys
from pathlib import Path

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
os.environ["MODEL_FALLBACK"] = "0"   # a sweep never mixes models: no Ollama -> Groq fallback
import opscompanion.graph as graph_module
import opscompanion.tools.tools as tools_module
from opscompanion.graph import GRAPH, RECURSION_LIMIT
from opscompanion.guardrails.guardrails import verify_response
from opscompanion.memory.memory_store import MemoryStore, EVAL_TENANT, use_tenant
from questions.eval_questions import QUESTIONS

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

EVAL_COLLECTION = "episodic_memory_eval"


def _install_eval_memory_store():
    """Point graph.py's module-level _memory_store at the isolated eval
    collection. Must run before any question executes, and the eval store
    must be re-wiped between questions (not just between modes)."""
    use_tenant(EVAL_TENANT)  # memory needs a tenant; copied into the eval worker threads
    eval_store = MemoryStore(collection=EVAL_COLLECTION)
    graph_module._memory_store = eval_store
    tools_module._memory_store = eval_store
    return eval_store


def _run_question(question: dict, thinking: bool) -> dict:
    history = []
    turn_results = []

    for turn in question["turns"]:
        input_messages = history + [HumanMessage(content=turn["content"])]
        state_input = {"messages": input_messages, "thinking": thinking}

        try:
            result = GRAPH.invoke(state_input, config={"recursion_limit": RECURSION_LIMIT})
        except Exception as e:
            turn_results.append({"turn_content": turn["content"], "error": str(e)})
            break

        new_messages = result["messages"][len(input_messages):]
        tool_refs = result.get("tool_refs", {})

        called_tools = [
            tc["name"]
            for m in new_messages
            if hasattr(m, "tool_calls") and m.tool_calls
            for tc in m.tool_calls
        ]

        expected = turn.get("expected_tool_calls", [])
        expected_set = set(expected)
        actual_set = set(called_tools)

        match_core_tools = expected_set.issubset(actual_set)
        missing_tools = sorted(expected_set - actual_set)
        called_extra_search_memory = (
            "search_memory" in actual_set and "search_memory" not in expected_set
        )

        final_message = next(
            (m.content for m in reversed(new_messages) if isinstance(m, AIMessage) and m.content),
            None,
        )

        verification = None
        if final_message is not None:
            verification = verify_response(str(final_message), tool_refs)

        turn_results.append({
            "turn_content": turn["content"],
            "expected_tool_calls": expected,
            "called_tools": called_tools,
            "match_core_tools": match_core_tools,       # NEW — replaces old boolean equality check
            "missing_tools": missing_tools,               # NEW — what was required but skipped
            "called_extra_search_memory": called_extra_search_memory,  # NEW — informative, not a failure
            "final_answer": final_message,
            "tool_refs": tool_refs,
            "verification": {
                "invalid_citations": getattr(verification, "invalid_citations", None),
                "orphaned_results": getattr(verification, "orphaned_results", None),
                "false_save_claims": getattr(verification, "false_save_claims", None),
            } if verification else None,
        })

        history.append(HumanMessage(content=turn["content"]))
        if final_message:
            history.append(AIMessage(content=final_message))

    return {
        "id": question["id"],
        "shape": question["shape"],
        "thinking": thinking,
        "turns": turn_results,
    }

def run_all(modes=(False, True), output_suffix=""):
    eval_store = _install_eval_memory_store()

    for thinking in modes:
        mode_label = "think_on" if thinking else "think_off"
        out_path = RESULTS_DIR / f"{mode_label}_run{output_suffix}.jsonl"
        print(f"\n=== Running eval set — mode: {mode_label} ===")

        with open(out_path, "w") as f:
            for question in QUESTIONS:
                eval_store.reset_collection()  # wipe before EVERY question, every mode
                print(f"  [{mode_label}] {question['id']} ({question['shape']})")
                record = _run_question(question, thinking=thinking)
                f.write(json.dumps(record) + "\n")

        print(f"=== Done: {out_path} ===")


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "both"
    ids_filter = sys.argv[2].split(",") if len(sys.argv) > 2 else None

    if ids_filter:
        from questions.eval_questions import QUESTIONS
        from questions import eval_questions
        eval_questions.QUESTIONS = [q for q in QUESTIONS if q["id"] in ids_filter]

    if mode == "think_off":
        run_all(modes=(False,))
    elif mode == "think_on":
        run_all(modes=(True,))
    else:
        run_all(modes=(False, True))