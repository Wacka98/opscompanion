"""
test_phase2.py
Automated test runner for OpsCompanion Phase 2.
Runs all 7 test cases in sequence, printing reasoning trace + final answer
for each, without requiring manual input.

Usage (from project root):
    python test\\test_phase2.py

Or (from inside test folder):
    cd test
    python test_phase2.py
"""

import sys
import os

# Add project root to Python path so we can import graph.py, tools.py, etc.
# This file lives in /test/, so project root is one level up.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
import re
import time
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from opscompanion.graph import GRAPH, RECURSION_LIMIT
from groq import RateLimitError


def format_trace(messages: list) -> str:
    """Extract tool calls and results from message history for display."""
    trace = []
    for msg in messages:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                args_str = ", ".join(
                    f"{k}={repr(v)}" for k, v in tc["args"].items()
                )
                trace.append(f"  → Called : {tc['name']}({args_str})")
        elif isinstance(msg, ToolMessage):
            try:
                data = json.loads(msg.content)
                if isinstance(data, list):
                    trace.append(f"  ← Result : {len(data)} records returned")
                else:
                    trace.append(f"  ← Result : {data}")
            except Exception:
                trace.append(f"  ← Result : {str(msg.content)[:100]}...")
    return "\n".join(trace) if trace else "  (no tools called)"


def get_final_answer(messages: list) -> str:
    """Extract the last non-empty AI response, stripping think tags."""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content:
            content = re.sub(
                r"<think>.*?</think>", "", msg.content, flags=re.DOTALL
            ).strip()
            if not content and "</think>" in msg.content:
                content = msg.content.split("</think>")[-1].strip()
            if content:
                return content
    return "(no answer generated)"

def is_rate_limit_error(e: Exception) -> bool:
    msg = str(e).lower()
    return "429" in msg or "rate_limit" in msg or "rate limit" in msg

def is_request_too_large(e: Exception) -> bool:
    msg = str(e).lower()
    return "please reduce your message size" in msg or "requested" in msg and "limit 8000" in msg

def run_test(label: str, question: str, history: list, thinking: bool = False,
             show_trace: bool = True) -> list:
    """
    Runs a single test turn against the graph.
    Returns updated history (with this turn appended) for use in the next test.
    """
    print("\n" + "="*65)
    print(f"  {label}")
    print("="*65)
    print(f"You: {question}\n")

    input_messages = history + [HumanMessage(content=question)]
    state_input    = {"messages": input_messages, "thinking": thinking}

    start = time.time()
    max_retries = 10
    result = None
    for attempt in range(max_retries):
        try:
            result = GRAPH.invoke(state_input,  config={"recursion_limit": RECURSION_LIMIT})
            break
        except Exception as e:
            if is_request_too_large(e):
                print(f"⚠️  Request itself exceeds TPM limit — cannot fix by waiting: {e}\n")
                return history
            if is_rate_limit_error(e) and attempt < max_retries - 1:
                wait = 10 * (attempt + 1)  # 10s, 20s, 30s
                print(f"⚠️  Rate limited — waiting {wait}s before retry ({attempt+1}/{max_retries})...")
                time.sleep(wait)
                continue
            print(f"⚠️  ERROR: {e}\n")
            return history  # don't corrupt history on failure
    elapsed = round(time.time() - start, 1)

    new_messages  = result["messages"][len(input_messages):]
    final_answer  = get_final_answer(new_messages)

    if show_trace:
        trace = format_trace(new_messages)
        print("── Reasoning Trace ──────────────────────────────────")
        print(trace)
        print("────────────────────────────────────────────────────")

    print(f"\nOpsCompanion ({elapsed}s): {final_answer}\n")

    # Update history for next turn
    updated_history = history + [
        HumanMessage(content=question),
        AIMessage(content=final_answer),
    ]
    # Trim to last 6 turns (12 messages) — same as agent.py —
    # to prevent context window overflow across the test sequence
    if len(updated_history) > 12:
        updated_history = updated_history[-12:]
    time.sleep(5)
    return updated_history


def main():
    print("\n" + "#"*65)
    print("#  OpsCompanion — Phase 2 Automated Test Suite")
    print("#  Running 7 tests in sequence...")
    print("#"*65)

    history = []

    # Test 1 — Single tool call
    history = run_test(
        "TEST 1 — Single tool call",
        "Which sellers have the worst delivery performance?",
        history,
    )

    # Test 2 — Filtered single tool call
    history = run_test(
        "TEST 2 — Filtered single tool call",
        "What is the delivery performance of sellers in SP state?",
        history,
    )

    # Test 3 — Two tool calls chained
    history = run_test(
        "TEST 3 — Two tool calls chained",
        "Who are the best quality suppliers and are any of them also causing delays?",
        history,
    )

    # Test 4 — Three tool calls, full ReAct loop
    history = run_test(
        "TEST 4 — Multi-hop reasoning (stock risk → reorder)",
        "Which product categories are at risk and who should I reorder from?",
        history,
    )

    # Test 5 — Trace off, clean answer only
    history = run_test(
        "TEST 5 — Trace disabled",
        "Which sellers have the lowest review scores?",
        history,
        show_trace=False,
    )

    # Test 6 — Out of scope refusal
    history = run_test(
        "TEST 6 — Out-of-scope refusal",
        "What is the capital of France?",
        history,
    )

    # Test 7 — Multi-turn memory (two related questions back to back)
    history = run_test(
        "TEST 7a — Multi-turn memory (setup)",
        "Who are the worst performing sellers?",
        history,
    )
    history = run_test(
        "TEST 7b — Multi-turn memory (follow-up, tests recall)",
        "Tell me more about the top one you just mentioned",
        history,
    )

    print("\n" + "#"*65)
    print("#  All 7 tests complete.")
    print("#"*65 + "\n")


if __name__ == "__main__":
    main()