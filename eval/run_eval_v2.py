"""
Eval v2: n repeats per question per mode, deterministic trajectory/tool/outcome
metrics, per-run OpenTelemetry attributes. Writes a NEW timestamped file.
Usage: python eval/run_eval_v2.py [both|think_off|think_on] [N] [q01,q02,...]
"""
import json, re, sys, time
import os
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutTimeout
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from langchain_core.messages import HumanMessage, AIMessage
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from graph import GRAPH, RECURSION_LIMIT, BACKEND
from guardrails import verify_response
from run_eval import _install_eval_memory_store, RESULTS_DIR
from eval_questions import CATEGORIES
from eval_questions_v2 import QUESTIONS
import trace_metrics as tm
from ground_truth import must_contain, MUST_NOT_CONTAIN

CALL_TIMEOUT = 300
tracer = trace.get_tracer("opscompanion.eval")
_pool = ThreadPoolExecutor(max_workers=1)


def invoke_with_timeout(state_input):
    global _pool
    fut = _pool.submit(GRAPH.invoke, state_input, {"recursion_limit": RECURSION_LIMIT})
    try:
        return fut.result(timeout=CALL_TIMEOUT)
    except FutTimeout:
        _pool.shutdown(wait=False, cancel_futures=True)   # abandon the stuck thread
        _pool = ThreadPoolExecutor(max_workers=1)         # fresh worker for the next call
        raise TimeoutError(f"LLM call exceeded {CALL_TIMEOUT}s")


def run_turn(qid, turn_idx, turn, history, saved_texts, thinking):
    in_domain = turn.get("in_domain", True)
    msgs_in = history + [HumanMessage(content=turn["content"])]
    try:
        result = invoke_with_timeout({"messages": msgs_in, "thinking": thinking})
    except Exception as e:
        return {"turn_content": turn["content"], "error": f"{type(e).__name__}: {e}",
                "completed": False}, None

    new = result["messages"][len(msgs_in):]
    calls = tm.tool_calls(new)
    answer = tm.final_answer(new)
    d = tm.data_calls(calls)
    expected = turn.get("expected_tool_calls", [])
    expect_empty = turn.get("expect_empty_result", False)

    ver = verify_response(answer, result.get("tool_refs", {})) if answer else None
    adh = tm.adherence(answer, calls, in_domain, expect_empty)
    idg = tm.id_grounding(calls, turn["content"])
    adh["ids_grounded"] = None if idg is None else idg == 1.0

    must = must_contain(qid, turn_idx)
    must_ok = all(m in answer for m in must)
    bad_ok = not any(b in answer.lower() for b in MUST_NOT_CONTAIN)
    got_data = any(not tm.is_failure(c["result"]) for c in d)
    tools_ok = set(expected) <= {c["name"] for c in calls}
    data_ok = (not d) or (expect_empty or got_data)

    completed = bool(answer) and tools_ok and data_ok and must_ok and bad_ok

    metrics = {
        "tool_selection": tm.tool_selection(calls, expected),
        "param_accuracy": tm.param_accuracy(calls, turn["content"], list(CATEGORIES.values())),
        "id_grounding": idg,
        "retrieval": tm.retrieval(calls, saved_texts, turn["content"]),
        "error_recovery": tm.error_recovery(calls),
        "adherence": adh,
        "numeric_grounding": tm.numeric_grounding(answer, calls, turn["content"]),
        "must_contain": {"required": must, "ok": must_ok},
        "guardrail": {
            "invalid_citations": bool(getattr(ver, "invalid_citations", None)),
            "orphaned_results": bool(getattr(ver, "orphaned_results", None)),
        } if ver else None,
    }
    rec = {"turn_content": turn["content"], "called_tools": [c["name"] for c in calls],
        "expected_tool_calls": expected, "tool_refs": result.get("tool_refs", {}),
        "expect_empty": expect_empty, "in_domain": in_domain,
        "final_answer": answer, "completed": completed, "metrics": metrics}
    return rec, new


def run_question(question, thinking, run_idx, mode_label):
    with tracer.start_as_current_span("eval.question") as span:
        span.set_attribute("eval.question_id", question["id"])
        span.set_attribute("eval.mode", mode_label)
        span.set_attribute("eval.run", run_idx)
        span.set_attribute("eval.backend", BACKEND)
        history, saved, turns = [], [], []
        for i, turn in enumerate(question["turns"]):
            rec, new = run_turn(question["id"], i, turn, history, saved, thinking)
            turns.append(rec)
            if new is None:
                break
            history.append(HumanMessage(content=turn["content"]))
            if rec["final_answer"]:
                history.append(AIMessage(content=rec["final_answer"]))
            if "save_memory" in turn.get("expected_tool_calls", []):
                saved.append(turn["content"])
        completed = len(turns) == len(question["turns"]) and all(t["completed"] for t in turns)
        span.set_attribute("eval.task_completed", completed)
        span.set_status(Status(StatusCode.OK if completed else StatusCode.ERROR))
    return {"id": question["id"], "shape": question["shape"], "thinking": thinking,
            "run": run_idx, "backend": BACKEND, "completed": completed, "turns": turns}


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "both"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    ids = sys.argv[3].split(",") if len(sys.argv) > 3 else None
    qs = [q for q in QUESTIONS if not ids or q["id"] in ids]
    modes = {"think_off": (False,), "think_on": (True,)}.get(mode, (False, True))

    store = _install_eval_memory_store()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    FLAGS = ["GUARDRAIL_REPAIR", "MEMORY_FIRST", "STOCK_DESC_V2", "HYBRID_MEMORY", "CONTEXT_MGMT"]
    sweep_label = os.getenv("EVAL_LABEL", "")
    out = RESULTS_DIR / f"v2_{BACKEND}_{stamp}{'_' + sweep_label if sweep_label else ''}.jsonl"

    (RESULTS_DIR / f"{out.stem}.config.json").write_text(
        json.dumps({f: os.getenv(f, "0") for f in FLAGS}, indent=2))
    (RESULTS_DIR / f"{out.stem}.questions.json").write_text(json.dumps(qs, indent=2))
    gt = {f"{q['id']}:{i}": must_contain(q["id"], i)
          for q in qs for i in range(len(q["turns"]))}
    (RESULTS_DIR / f"{out.stem}.ground_truth.json").write_text(json.dumps(gt, indent=2))
    print(f"Writing {out}  ({len(qs)} questions x {len(modes)} modes x {n} runs)")

    with open(out, "w") as f:
        for thinking in modes:
            mode_label = "think_on" if thinking else "think_off"
            for q in qs:
                for r in range(n):
                    store.reset_collection()               # isolate memory per run
                    print(f"  [{mode_label}] {q['id']} run {r + 1}/{n}", flush=True)
                    f.write(json.dumps(run_question(q, thinking, r, mode_label)) + "\n")
                    f.flush()
    print("Done.")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)   # don't wait for abandoned LLM threads; results are already written