import json
from opscompanion.telemetry.observability import setup_tracing
setup_tracing()

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from opscompanion.graph import GRAPH, BACKEND, RECURSION_LIMIT, close_session, GROQ_MODEL, OLLAMA_MODEL
from opscompanion.memory.memory_store import CLI_TENANT, use_tenant
from opscompanion.storage import pii_vault


def format_reasoning_trace(messages: list) -> str:
    """
    Extract and format the tool calls + results from the message history
    so the user can see the agent's reasoning steps.
    """
    trace = []
    for msg in messages:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                args_str = ", ".join(
                    f"{k}={repr(v)}" for k, v in tc["args"].items()
                )
                trace.append(f"  → Tool called : {tc['name']}({args_str})")
        elif isinstance(msg, ToolMessage):
            try:
                data = json.loads(msg.content)
                if isinstance(data, list):
                    trace.append(f"  ← Tool returned: {len(data)} records")
                else:
                    trace.append(f"  ← Tool returned: {data}")
            except Exception:
                trace.append(f"  ← Tool returned: {msg.content[:120]}...")
    return "\n".join(trace) if trace else "  (no tools called)"

def erase_my_data(ask=input) -> None:
    """Erase every phone number and email kept for the CLI's tenant, after a yes."""
    kept = pii_vault.kept(CLI_TENANT)
    if not kept:
        print("OpsCompanion: No personal data is kept.\n")
        return
    if ask(f"Erase the {kept} kept phone number(s) and email(s) for good? Type yes: ").strip().lower() != "yes":
        print("OpsCompanion: Nothing erased.\n")
        return
    try:
        n = pii_vault.erase(CLI_TENANT)
    except Exception as e:
        print(f"OpsCompanion: Nothing erased: the database can't be reached ({type(e).__name__}).\n")
        return
    print(f"OpsCompanion: Erased {n} kept value(s). Memories keep placeholders such as [phone:1].\n")


def run():
    use_tenant(CLI_TENANT)  # the CLI is single-user: its memories live under one local tenant
    if pii_vault.enabled():
        try:
            pii_vault.ensure_schema()
        except Exception as e:  # tokenize() then masks instead
            print(f"[pii_vault] unavailable ({type(e).__name__}): personal data is masked, not kept")
    else:
        print(pii_vault.OFF_NOTICE)
    print("\n" + "="*55)
    print("  OpsCompanion")
    print(f"  Model   : {GROQ_MODEL + ' via Groq' if BACKEND == 'groq' else OLLAMA_MODEL + ' via Ollama'}")
    print("  Mode    : Agentic (LangGraph ReAct)")
    print("  Commands: 'think on/off' | 'trace on/off' | 'erase my data' | 'exit'")
    print("="*55 + "\n")

    history      = []
    thinking_on  = False
    show_trace   = True    # show reasoning trace by default

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "q"):
            close_session(history)
            print("OpsCompanion: Goodbye.")
            break
        if user_input.lower() == "think on":
            thinking_on = True
            print("OpsCompanion: Thinking mode ON.\n")
            continue
        if user_input.lower() == "think off":
            thinking_on = False
            print("OpsCompanion: Thinking mode OFF.\n")
            continue
        if user_input.lower() == "erase my data":
            erase_my_data()
            continue
        if user_input.lower() == "trace on":
            show_trace = True
            print("OpsCompanion: Reasoning trace ON.\n")
            continue
        if user_input.lower() == "trace off":
            show_trace = False
            print("OpsCompanion: Reasoning trace OFF.\n")
            continue

        # Personal data becomes the local tenant's tokens before the graph, memory or
        # traces see it; only this screen shows the values (opscompanion/storage/pii_vault.py).
        user_input = pii_vault.tokenize(user_input, CLI_TENANT)

        # Build input for the graph
        input_messages = history + [HumanMessage(content=user_input)]
        state_input    = {"messages": input_messages, "thinking": thinking_on}

        print(f"\nOpsCompanion {'🧠 ' if thinking_on else ''}(thinking...)\n")

        # Run the graph — this is the full ReAct loop
        try:
            result = GRAPH.invoke(state_input, config={"recursion_limit": RECURSION_LIMIT})
        except Exception as e:
            print(f"OpsCompanion: Error — {e}\n")
            continue

        # Extract new messages from result
        new_messages  = result["messages"][len(input_messages):]
        final_message = None

        # Show reasoning trace if enabled
        if show_trace:
            trace = format_reasoning_trace(new_messages)
            if trace.strip():
                print("── Reasoning Trace ──────────────────────────")
                print(trace)
                print("─────────────────────────────────────────────\n")

        # Find and print the final AI response
        for msg in reversed(new_messages):
            if isinstance(msg, AIMessage) and msg.content:
                content = msg.content
                # Strip thinking tags if present
                if "<think>" in content:
                    import re
                    content = re.sub(r"<think>.*?</think>", "", content,
                                     flags=re.DOTALL).strip()
                final_message = content
                break

        if final_message:
            print(f"OpsCompanion: {pii_vault.detokenize(final_message, CLI_TENANT)}\n")
        else:
            print("OpsCompanion: I wasn't able to generate a response. "
                  "Please try rephrasing.\n")

        # Update history — keep last 12 turns to avoid context overflow
        history.append(HumanMessage(content=user_input))
        if final_message:
            history.append(AIMessage(content=final_message))
        if len(history) > 12:
            history = history[-12:]

if __name__ == "__main__":
    run()