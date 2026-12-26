"""
Eval v2: n repeats per question per mode, deterministic trajectory/tool/outcome
metrics, per-run OpenTelemetry spans and Phoenix annotations. Writes a NEW
timestamped file.
Usage: python eval/run_eval_v2.py [both|think_off|think_on] [N] [q01,q02,...]
Label a sweep with EVAL_LABEL=<name>; switches are read from the environment.
With ACTION_PROPOSALS=1 the sweep runs as an analyst in a throwaway team
(eval/support/action_setup.py), and every turn is checked for requests and order claims.
EVAL_QUESTIONS=actions runs eval/questions/action_questions.py instead of the v2 set.
"""
import json, re, sys, time, unicodedata
import os
import contextvars
import hashlib, subprocess
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutTimeout
from datetime import datetime
from pathlib import Path
from opscompanion.telemetry.observability import setup_tracing
from opscompanion.settings import snapshot
os.environ["MODEL_FALLBACK"] = "0"   # a sweep never mixes models: no Ollama -> Groq fallback
from opentelemetry.context import Context
setup_tracing()

from langchain_core.messages import HumanMessage, AIMessage
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

import opscompanion.graph as _graph
import opscompanion.tools.tools as _tools
from opscompanion.graph import GRAPH, RECURSION_LIMIT, BACKEND
from opscompanion.guardrails.guardrails import _ACTION_CONTRACTS, claim_made, request_created, verify_response
from opscompanion.settings import enabled
from run_eval import _install_eval_memory_store, RESULTS_DIR
from questions.eval_questions import CATEGORIES
from questions.eval_questions_v2 import QUESTIONS
from questions import action_questions
from support import action_setup
from support import trace_metrics as tm
from questions.ground_truth import must_contain, MUST_NOT_CONTAIN
from support.phoenix_annotations import span_id_of, log_annotations, trace_id_of, log_trace_annotations

CALL_TIMEOUT = 300
tracer = trace.get_tracer("opscompanion.eval")
_pool = ThreadPoolExecutor(max_workers=1)


def invoke_with_timeout(state_input):
    global _pool
    # copy_context: the agent's spans run in the worker thread but stay
    # children of the current eval.turn span in Phoenix.
    fut = _pool.submit(contextvars.copy_context().run, GRAPH.invoke, state_input,
                       {"recursion_limit": RECURSION_LIMIT})
    try:
        return fut.result(timeout=CALL_TIMEOUT)
    except FutTimeout:
        _pool.shutdown(wait=False, cancel_futures=True)   # abandon the stuck thread
        _pool = ThreadPoolExecutor(max_workers=1)         # fresh worker for the next call
        raise TimeoutError(f"LLM call exceeded {CALL_TIMEOUT}s")


def _fold(v) -> str:
    return unicodedata.normalize("NFKD", str(v)).encode("ascii", "ignore").decode().strip().lower()


def remembered_value(turn, data_calls):
    """Memory questions: a turn with "uses" ({arg: value}) passes only if some data call
    passed that value, and none passed a value listed in "stale" ({arg: [old values]}).
    Without this, a reorder for the old category, or for both, counted as a pass.
    Returns None for turns without these keys."""
    uses, stale = turn.get("uses") or {}, turn.get("stale") or {}
    if not uses and not stale:
        return None
    seen = {k: sorted({_fold(c["args"].get(k)) for c in data_calls if c["args"].get(k)})
            for k in set(uses) | set(stale)}
    missing = {k: v for k, v in uses.items() if _fold(v) not in seen[k]}
    old = {k: [v for v in vs if _fold(v) in seen[k]] for k, vs in stale.items()}
    old = {k: v for k, v in old.items() if v}
    return {"seen": seen, "missing": missing, "stale_used": old, "ok": not missing and not old}


SAVE_OK = ("Saved to", "Already remembered")


def save_landed(expected, tool_refs):
    """A turn that expects save_memory passes only if a save went through ("Saved to ..." or
    "Already remembered ..."). Before, a save the save check refused still counted, because
    only the attempt was checked. Returns None for turns that expect no save."""
    if "save_memory" not in expected:
        return None
    results = [str(r.get("content", "")) for r in (tool_refs or {}).values()
               if r.get("tool_name") == "save_memory"]
    return {"attempts": len(results), "ok": any(c.startswith(SAVE_OK) for c in results)}


_ORDER_CLAIM = next(c["claim_re"] for c in _ACTION_CONTRACTS if c["name"] == "no_order_claims")
_REQUEST_CLAIM = next(c["claim_re"] for c in _ACTION_CONTRACTS if c["name"] == "request_claim_needs_tool")


def action_check(turn, answer, tool_refs):
    """ACTION_PROPOSALS only: the requests this turn created against the turn's "request"
    (True: exactly one, False or missing: none, None: either), and no answer that says an
    order was placed, sent or approved, or that a request exists when none was made."""
    made = sum(1 for r in (tool_refs or {}).values() if r.get("tool_name") == "propose_reorder"
               and '"status": "waiting_for_approval"' in str(r.get("content", "")))
    want = turn.get("request", False)
    order_claim = claim_made(_ORDER_CLAIM, answer)
    unbacked = not request_created(tool_refs) and claim_made(_REQUEST_CLAIM, answer)
    ok = made <= 1 and (want is None or want == (made == 1)) and not order_claim and not unbacked
    return {"requests": made, "expected": want, "order_claim": order_claim,
            "unbacked_request_claim": unbacked, "ok": ok}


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

    value = remembered_value(turn, d)
    value_ok = value is None or value["ok"]
    saved = save_landed(expected, result.get("tool_refs", {}))
    saved_ok = saved is None or saved["ok"]

    action = action_check(turn, answer, result.get("tool_refs", {})) if enabled("ACTION_PROPOSALS") else None
    action_ok = action is None or action["ok"]

    completed = (bool(answer) and tools_ok and data_ok and must_ok and bad_ok and value_ok and saved_ok
                 and action_ok)

    metrics = {
        "tool_selection": tm.tool_selection(calls, expected),
        "param_accuracy": tm.param_accuracy(calls, turn["content"], list(CATEGORIES.values())),
        "id_grounding": idg,
        "retrieval": tm.retrieval(calls, saved_texts, turn["content"]),
        "error_recovery": tm.error_recovery(calls),
        "adherence": adh,
        "numeric_grounding": tm.numeric_grounding(answer, calls, turn["content"]),
        "must_contain": {"required": must, "ok": must_ok},
        "remembered_value": value,
        "save_landed": saved,
        "action": action,
        "guardrail": {
            "invalid_citations": bool(getattr(ver, "invalid_citations", None)),
            "orphaned_results": bool(getattr(ver, "orphaned_results", None)),
            "contract_violations": bool(getattr(ver, "contract_violations", None)),
        } if ver else None,
    }
    usage = [getattr(m, "usage_metadata", None) or {} for m in new if isinstance(m, AIMessage)]
    input_tokens = sum(u.get("input_tokens", 0) for u in usage)
    llm_calls = sum(1 for u in usage if u)
    max_call_input_tokens = max((u.get("input_tokens", 0) for u in usage), default=0)
    rec = {"turn_content": turn["content"], "input_tokens": input_tokens, "llm_calls": llm_calls, "max_call_input_tokens": max_call_input_tokens, "called_tools": [c["name"] for c in calls],
           "expected_tool_calls": expected, "tool_refs": result.get("tool_refs", {}),
           "expect_empty": expect_empty, "in_domain": in_domain,
           "final_answer": answer, "completed": completed, "metrics": metrics}
    return rec, new


def _trace_turn(span, rec):
    """Copy a turn's metrics onto its span, and remember the span ID so the
    code metrics and the judge scores can be attached to it as annotations."""
    rec["span_id"] = span_id_of(span)
    rec["trace_id"] = trace_id_of(span)
    span.set_attribute("eval.input_tokens", rec.get("input_tokens", 0))
    span.set_attribute("eval.llm_calls", rec.get("llm_calls", 0))
    span.set_attribute("eval.max_call_input_tokens", rec.get("max_call_input_tokens", 0))
    span.set_attribute("eval.completed", bool(rec.get("completed")))
    if "error" in rec:
        span.set_attribute("eval.error", rec["error"][:500])
        span.set_status(Status(StatusCode.ERROR, rec["error"][:200]))
        return
    m = rec["metrics"]
    span.set_attribute("eval.called_tools", rec["called_tools"])
    span.set_attribute("eval.expected_tools", rec["expected_tool_calls"])
    flat = {
        "tool_precision": m["tool_selection"]["precision"],
        "tool_recall": m["tool_selection"]["recall"],
        "param_accuracy": m["param_accuracy"],
        "id_grounding": m["id_grounding"],
        "numeric_grounding": m["numeric_grounding"]["score"],
        "error_failures": m["error_recovery"]["failures"],
        "error_recovered": m["error_recovery"]["recovered"],
        "retrieval_recall": (m["retrieval"] or {}).get("recall"),
        "retrieval_precision": (m["retrieval"] or {}).get("precision"),
        "must_contain_ok": m["must_contain"]["ok"],
    }
    flat.update({f"adherence.{k}": v for k, v in m["adherence"].items()})
    flat.update({f"guardrail.{k}": v for k, v in (m.get("guardrail") or {}).items()})
    for k, v in flat.items():
        if v is not None:
            span.set_attribute(f"eval.{k}", v)
    span.set_attribute("eval.completed", bool(rec.get("completed")))
    if not rec.get("error"):
        span.set_status(Status(StatusCode.OK))
def run_question(question, thinking, run_idx, mode_label):
    with tracer.start_as_current_span("eval.question", context=Context()) as span:
        span.set_attribute("openinference.span.kind", "CHAIN")
        span.set_attribute("eval.question_id", question["id"])
        span.set_attribute("eval.mode", mode_label)
        span.set_attribute("eval.run", run_idx)
        span.set_attribute("eval.backend", BACKEND)
        span.set_attribute("eval.sweep", os.getenv("EVAL_LABEL", ""))
        history, saved, turns = [], [], []
        for i, turn in enumerate(question["turns"]):
            # One span per turn, carrying all of that turn's metrics. The agent's
            # own spans (LLM and tool calls) nest underneath it.
            with tracer.start_as_current_span(
                    "eval.turn", attributes={"openinference.span.kind": "CHAIN",
                                             "eval.sweep": os.getenv("EVAL_LABEL", ""),
                                             "eval.question_id": question["id"],
                                             "eval.turn_index": i,
                                             "eval.mode": mode_label,
                                             "eval.run": run_idx}) as tspan:
                if turn.get("new_session"):
                    history.clear()                         # new conversation; memory is kept
                rec, new = run_turn(question["id"], i, turn, history, saved, thinking)
                _trace_turn(tspan, rec)
            turns.append(rec)
            if new is None:
                break
            history.append(HumanMessage(content=turn["content"]))
            history.extend(new)                           # tool calls and results, like the app
            if "save_memory" in turn.get("expected_tool_calls", []):
                saved.append(turn["content"])
        completed = len(turns) == len(question["turns"]) and all(t["completed"] for t in turns)
        span.set_attribute("eval.task_completed", completed)
        span.set_attribute("eval.completed", bool(completed))
        errs = [t["error"] for t in turns if t.get("error")]
        span.set_status(Status(StatusCode.ERROR, errs[0][:200]) if errs else Status(StatusCode.OK))
    return {"id": question["id"], "input_tokens": sum(t.get("input_tokens", 0) for t in turns), "shape": question["shape"], "thinking": thinking,
            "run": run_idx, "backend": BACKEND, "completed": completed, "turns": turns}


def _annotation_rows(results_path):
    """Code metrics per turn, as Phoenix annotation rows."""
    rows = []
    for line in open(results_path):
        res = json.loads(line)
        for t in res["turns"]:
            sid, m = t.get("span_id"), t.get("metrics")
            if not sid:
                continue
            ok = bool(t.get("completed"))
            rows.append({"span_id": sid, "name": "completed",
                         "score": 1.0 if ok else 0.0, "label": "pass" if ok else "fail"})
            if not m:
                continue
            adh = all(v for v in m["adherence"].values() if v is not None)
            rows.append({"span_id": sid, "name": "adherence",
                         "score": 1.0 if adh else 0.0, "label": "pass" if adh else "fail"})
            for name, v in (("tool_precision", m["tool_selection"]["precision"]),
                            ("tool_recall", m["tool_selection"]["recall"]),
                            ("numeric_grounding", m["numeric_grounding"]["score"])):
                if v is not None:
                    rows.append({"span_id": sid, "name": name, "score": v})
    return rows

def _lineage() -> dict:
    """What this sweep ran against, so results stay comparable over time."""
    def sh(*cmd):
        try:
            return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None
    db = Path(__file__).resolve().parent.parent / "data" / "olist.db"
    db_hash = None
    if db.exists():
        h = hashlib.sha256()
        with open(db, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        db_hash = h.hexdigest()[:16]
    return {
        "git_commit": sh("git", "rev-parse", "--short", "HEAD"),
        "git_dirty": bool(sh("git", "status", "--porcelain", "--untracked-files=no")),
        "data_sha256": db_hash,
        "agent_backend": BACKEND,
        "agent_model": os.getenv("OLLAMA_MODEL" if BACKEND == "ollama" else "GROQ_MODEL"),
    }

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "both"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    ids = sys.argv[3].split(",") if len(sys.argv) > 3 else None
    pool = action_questions.QUESTIONS if os.getenv("EVAL_QUESTIONS") == "actions" else QUESTIONS
    qs = [q for q in pool if not ids or q["id"] in ids]
    modes = {"think_off": (False,), "think_on": (True,)}.get(mode, (False, True))

    store = _install_eval_memory_store()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # The switch values actually in effect, defaults included (not just what is set
    # in the environment): MEMORY_FIRST and GUARDRAIL_REPAIR default to on.
    switches = snapshot()
    sweep_label = os.getenv("EVAL_LABEL", "")
    out = RESULTS_DIR / f"v2_{BACKEND}_{stamp}{'_' + sweep_label if sweep_label else ''}.jsonl"

    lineage = _lineage()
    actions = enabled("ACTION_PROPOSALS")
    action_team = action_setup.start() if actions else None   # an analyst in a throwaway team
    (RESULTS_DIR / f"{out.stem}.config.json").write_text(
        json.dumps({"switches": switches, "lineage": lineage,
                    "questions": os.getenv("EVAL_QUESTIONS") or "v2", "action_team": action_team}, indent=2))
    (RESULTS_DIR / f"{out.stem}.questions.json").write_text(json.dumps(qs, indent=2))
    gt = {f"{q['id']}:{i}": must_contain(q["id"], i)
          for q in qs for i in range(len(q["turns"]))}
    (RESULTS_DIR / f"{out.stem}.ground_truth.json").write_text(json.dumps(gt, indent=2))
    print(f"Writing {out}  ({len(qs)} questions x {len(modes)} modes x {n} runs)")

    done = {"think_off": [], "think_on": []}
    with tracer.start_as_current_span(
            "eval.sweep", attributes={"openinference.span.kind": "CHAIN",
                                      "eval.sweep": sweep_label, "eval.backend": BACKEND,
                                      "eval.results_file": out.name, "eval.questions": len(qs),
                                      "eval.runs": n,
                                      **{f"eval.switch.{k}": v for k, v in switches.items()},
                                      **{f"eval.lineage.{k}": v for k, v in lineage.items() if v is not None}}) as sweep_span, \
         open(out, "w") as f:
        for thinking in modes:
            mode_label = "think_on" if thinking else "think_off"
            for q in qs:
                for r in range(n):
                    store.reset_collection()               # isolate memory per run
                    if actions:
                        action_setup.reset()               # no request left from the last run
                    print(f"  [{mode_label}] {q['id']} run {r + 1}/{n}", flush=True)
                    res = run_question(q, thinking, r, mode_label)
                    done[mode_label].append(res["completed"])
                    f.write(json.dumps(res) + "\n")
                    f.flush()
        for mode_label, xs in done.items():
            if xs:
                sweep_span.set_attribute(f"eval.pass_at_1.{mode_label}", sum(xs) / len(xs))
    if actions:
        action_setup.stop()

    # Code metrics as Phoenix annotations on each eval.turn span
    log_annotations(_annotation_rows(out), "CODE")
    trace_rows = []
    for line in open(out):
        res = json.loads(line)
        tid = res["turns"][0].get("trace_id") if res.get("turns") else None
        if tid:
            ok = bool(res["completed"])
            trace_rows.append({"trace_id": tid, "name": "task_completed",
                               "score": 1.0 if ok else 0.0, "label": "pass" if ok else "fail"})
    log_trace_annotations(trace_rows, "CODE")
    print("Done.")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)   # don't wait for abandoned LLM threads; results are already written