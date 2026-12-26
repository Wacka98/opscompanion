# eval/dry_run.py
"""
Dry run: 3 questions (the rewritten ones — q01, q03, q04), think_off only,
heavy inspection. Goal is NOT eval results — it's proving the rewritten
questions actually exercise the tools correctly before trusting them at
30x2 scale.
"""
import sys
from pathlib import Path
from langchain_core.messages import HumanMessage, AIMessage
import opscompanion.graph as graph_module
import opscompanion.tools.tools as tools_module
from opscompanion.graph import GRAPH, RECURSION_LIMIT
from opscompanion.guardrails.guardrails import verify_response
from opscompanion.memory.memory_store import MemoryStore, EVAL_TENANT, use_tenant
from questions.eval_questions import QUESTIONS

EVAL_COLLECTION = "episodic_memory_eval"
DRY_RUN_IDS = {"q01", "q03", "q04"}

DRY_RUN_QUESTIONS = [q for q in QUESTIONS if q["id"] in DRY_RUN_IDS]


def _install_eval_memory_store():
    graph_before = id(graph_module._memory_store)
    tools_before = id(tools_module._memory_store)

    use_tenant(EVAL_TENANT)  # memory needs a tenant; copied into the eval worker threads
    eval_store = MemoryStore(collection=EVAL_COLLECTION)
    graph_module._memory_store = eval_store
    tools_module._memory_store = eval_store

    print(f"[sanity] graph._memory_store swapped: {graph_before} -> {id(graph_module._memory_store)} "
          f"(should differ: {graph_before != id(graph_module._memory_store)})")
    print(f"[sanity] tools._memory_store swapped: {tools_before} -> {id(tools_module._memory_store)} "
          f"(should differ: {tools_before != id(tools_module._memory_store)})")
    print(f"[sanity] both point to same eval store: "
          f"{id(graph_module._memory_store) == id(tools_module._memory_store)}")

    return eval_store


def run():
    eval_store = _install_eval_memory_store()

    for q in DRY_RUN_QUESTIONS:
        print(f"\n{'='*60}\nQUESTION {q['id']} ({q['shape']})\n{'='*60}")
        eval_store.reset_collection()

        count = eval_store.client.count(collection_name=EVAL_COLLECTION).count
        print(f"[sanity] {EVAL_COLLECTION} point count after reset: {count} (should be 0)")

        history = []
        for turn in q["turns"]:
            print(f"\n--- turn: {turn['content']!r} ---")
            input_messages = history + [HumanMessage(content=turn["content"])]
            state_input = {"messages": input_messages, "thinking": False}

            result = GRAPH.invoke(state_input, config={"recursion_limit": RECURSION_LIMIT})
            new_messages = result["messages"][len(input_messages):]
            tool_refs = result.get("tool_refs", {})

            called_tools = [
                tc["name"] for m in new_messages
                if hasattr(m, "tool_calls") and m.tool_calls
                for tc in m.tool_calls
            ]
            final_message = next(
                (m.content for m in reversed(new_messages) if isinstance(m, AIMessage) and m.content),
                None,
            )

            # --- subset-match logic, mirrors run_eval.py ---
            expected = turn.get("expected_tool_calls", [])
            expected_set = set(expected)
            actual_set = set(called_tools)

            match_core_tools = expected_set.issubset(actual_set)
            missing_tools = sorted(expected_set - actual_set)
            called_extra_search_memory = (
                "search_memory" in actual_set and "search_memory" not in expected_set
            )
            # -------------------------------------------------

            print(f"expected tools          : {expected}")
            print(f"actual tools            : {called_tools}")
            print(f"match_core_tools        : {match_core_tools}")
            print(f"missing_tools           : {missing_tools}")
            print(f"called_extra_search_mem : {called_extra_search_memory}")
            print(f"tool_refs      : {tool_refs}")
            print(f"final answer   : {final_message}")

            if final_message:
                harness_result = verify_response(str(final_message), tool_refs)
                print(f"[sanity] harness verify_response -> "
                      f"invalid_citations={harness_result.invalid_citations}, "
                      f"orphaned_results={harness_result.orphaned_results}, "
                      f"false_save_claims={harness_result.false_save_claims}")

            post_count = eval_store.client.count(collection_name=EVAL_COLLECTION).count
            print(f"[sanity] {EVAL_COLLECTION} point count after this turn: {post_count}")

            history.append(HumanMessage(content=turn["content"]))
            if final_message:
                history.append(AIMessage(content=final_message))

if __name__ == "__main__":
    run()