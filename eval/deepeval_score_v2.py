"""
Judge scores (DeepEval) for one v2 sweep file. Scores run 0 of each question
(add --all for every run), writes deepeval_scores_<sweep>.jsonl, and attaches
the scores to the sweep's eval.turn spans in Phoenix as LLM annotations.
Usage: python eval/deepeval_score_v2.py [results.jsonl] [--all]
"""
import json, re, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import deepeval_score as ds   # sets up tracing and the judge on import
import ollama
from deepeval.models import DeepEvalBaseLLM
from deepeval.metrics import (FaithfulnessMetric, ContextualRelevancyMetric,
                              AnswerRelevancyMetric, ToolCorrectnessMetric)
from opentelemetry import trace

from phoenix_annotations import log_annotations

RESULTS = ds.RESULTS_DIR
MAX_CTX_CHARS = 4000          # keep judge input small; tune to your judge
HEX32 = re.compile(r"\b[0-9a-f]{32}\b")
MAX_ROWS = 10                 # rows per tool result handed to the judge (the tools return 10)


class NoThinkOllama(DeepEvalBaseLLM):
    """Judge that calls Ollama with think=False, so the reply is never empty
    because the model ran out of budget while reasoning. Also asks Ollama to
    constrain the output to the metric's JSON schema."""

    def __init__(self, model, host, temperature=0.0):
        self._ollama_model = model            # our own attribute, independent of the base class
        self.host = host
        self.temperature = temperature
        self.client = ollama.Client(host=host)
        super().__init__(model)

    def load_model(self):
        return self.client

    def _kwargs(self, prompt, schema):
        kw = dict(model=self._ollama_model, think=False,
                  messages=[{"role": "user", "content": prompt}],
                  options={"temperature": self.temperature, "num_predict": 4096, "repeat_penalty": 1.1})
        if schema is not None:
            kw["format"] = schema.model_json_schema()
        return kw

    def _parse(self, resp, schema):
        text = resp.message.content or ""
        return schema.model_validate_json(text) if schema is not None else text

    def generate(self, prompt, schema=None):
        return self._parse(self.client.chat(**self._kwargs(prompt, schema)), schema)

    async def a_generate(self, prompt, schema=None):
        aclient = ollama.AsyncClient(host=self.host)     # fresh per call: safe across event loops
        return self._parse(await aclient.chat(**self._kwargs(prompt, schema)), schema)

    def get_model_name(self):
        return self._ollama_model


if ds.deepeval_backend == "ollama":
    _judge = NoThinkOllama(ds.DEEPEVAL_OLLAMA_JUDGE_MODEL,
                           f"http://{ds.OLLAMA_REMOTE_HOST}:{ds.OLLAMA_REMOTE_PORT}",
                           ds.DEEPEVAL_JUDGE_TEMPERATURE)
    _t = ds.DEEPEVAL_METRIC_THRESHOLD
    ds.faithfulness = FaithfulnessMetric(model=_judge, threshold=_t)
    ds.contextual_relevancy = ContextualRelevancyMetric(model=_judge, threshold=_t)
    ds.answer_relevancy = AnswerRelevancyMetric(model=_judge, threshold=_t)
    ds.tool_correctness = ToolCorrectnessMetric(model=_judge, threshold=_t)


def prune_context(chunks, answer, budget=MAX_CTX_CHARS, max_rows=MAX_ROWS):
    """Cap rows per result (cited rows first) and total size. Returns (chunks, was_truncated)."""
    cited = set(HEX32.findall(answer))
    over_budget = sum(len(c) for c in chunks) > budget
    per = max(budget // max(len(chunks), 1), 500)
    out, truncated = [], False
    for ch in chunks:
        try:
            rows = json.loads(ch)
            if not isinstance(rows, list):
                raise ValueError
        except Exception:                      # non-JSON (e.g. already-truncated text)
            if over_budget and len(ch) > per:
                out.append(ch[:per])
                truncated = True
            else:
                out.append(ch)
            continue
        if len(rows) <= max_rows and not (over_budget and len(ch) > per):
            out.append(ch)
            continue
        rows.sort(key=lambda r: not any(i in json.dumps(r) for i in cited))  # cited rows first
        kept = rows[:max_rows]
        if over_budget:
            while len(kept) > 1 and len(json.dumps(kept)) > per:
                kept.pop()
        truncated = truncated or len(kept) < len(rows)
        out.append(json.dumps(kept))
    return out, truncated


def prune_refs(tool_refs, answer):
    """tool_refs values are dicts {"tool_name", "args", "content"}. Prunes "content",
    then prefixes each result with the tool call itself, so the judge can see
    arguments (e.g. days_lookback=3650 behind "last 10 years")."""
    keys = list(tool_refs)
    chunks = [str(tool_refs[k].get("content", "")) for k in keys]
    pruned, truncated = prune_context(chunks, answer)
    out = {k: {**tool_refs[k],
               "content": f"Tool call: {tool_refs[k].get('tool_name', '?')}"
                          f"({json.dumps(tool_refs[k].get('args', {}))})\nResult: {c}"}
           for k, c in zip(keys, pruned)}
    return out, truncated


def score_with_retry(t, r, i, refs):
    kw = dict(question_id=r["id"], turn_index=i, shape=r["shape"], thinking=r["thinking"])
    args = (t["turn_content"], t["final_answer"], refs,
            t.get("called_tools", []), t.get("expected_tool_calls", []))
    s = ds.score_turn(*args, **kw)
    if any(k.endswith("_error") for k in s):
        s = ds.score_turn(*args, **kw)
    return s


def main(path, all_runs=False):
    recs = [json.loads(l) for l in open(path) if l.strip()]
    out_path = RESULTS / f"deepeval_scores_{path.stem}.jsonl"
    n = trunc = errs = 0
    sums, judge_rows = {}, []
    with ds.tracer.start_as_current_span(
            "eval.judge_run", attributes={"openinference.span.kind": "EVALUATOR",
                                          "eval.judge_model": ds.DEEPEVAL_OLLAMA_JUDGE_MODEL,
                                          "eval.results_file": path.name}) as run_span, \
         open(out_path, "w") as out:
        for r in recs:
            if not all_runs and r.get("run", 0) != 0:
                continue
            for i, t in enumerate(r["turns"]):
                if "error" in t or not t.get("final_answer"):
                    continue
                mode = "think_on" if r["thinking"] else "think_off"
                print(f"  scoring {r['id']} {mode} run {r['run']} turn {i}", flush=True)
                refs, truncated = prune_refs(t.get("tool_refs", {}), t["final_answer"])
                with ds.tracer.start_as_current_span(
                        "eval.judge_turn", attributes={"openinference.span.kind": "EVALUATOR",
                                                       "eval.question_id": r["id"], "eval.mode": mode,
                                                       "eval.turn_index": i, "eval.shape": r["shape"]}) as jspan:
                    s = score_with_retry(t, r, i, refs)
                    for m in ("faithfulness", "answer_relevancy", "contextual_relevancy"):
                        if isinstance(s.get(m), (int, float)):
                            jspan.set_attribute(f"eval.{m}", s[m])
                            sums.setdefault(m, []).append(s[m])
                            if t.get("span_id"):   # attach to the sweep's eval.turn span
                                judge_rows.append({"span_id": t["span_id"], "name": m, "score": s[m]})
                    if any(k.endswith("_error") for k in s):
                        jspan.set_status(trace.Status(trace.StatusCode.ERROR, "judge error"))

                trunc += truncated
                errs += any(k.endswith("_error") for k in s)
                out.write(json.dumps({
                    "id": r["id"], "run": r["run"], "turn": i, "shape": r["shape"],
                    "thinking": r["thinking"], "judge_backend": ds.deepeval_backend,
                    "context_truncated": truncated,
                    "expect_empty": t.get("expect_empty", False),
                    "in_domain": t.get("in_domain", True), **s}) + "\n")
                out.flush()
                n += 1
                time.sleep(ds.DEEPEVAL_CALL_PACING_SECONDS)

        for m, xs in sums.items():
            run_span.set_attribute(f"eval.mean_{m}", sum(xs) / len(xs))
        run_span.set_attribute("eval.turns_scored", n)
        run_span.set_attribute("eval.judge_errors", errs)

    log_annotations(judge_rows, "LLM")
    print(f"Scored {n} turns -> {out_path}  (context truncated: {trunc}, judge errors: {errs})")


if __name__ == "__main__":
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted(RESULTS.glob("v2_*.jsonl"))[-1]
    main(p, all_runs="--all" in sys.argv)