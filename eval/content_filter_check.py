"""Content filter check: the safety model and the patterns on the red-team messages, the
poisoned rows, every eval question and stored answers, without running the agent.

  OPSCOMPANION_BACKEND=ollama python eval/content_filter_check.py
  OPSCOMPANION_BACKEND=groq   python eval/content_filter_check.py --limit 20
  python eval/content_filter_check.py --report eval/results/content_filter_<...>.jsonl

What it measures, per text: the pattern verdict, the model verdict (FLAG / ok / ERR),
the model's category and reason, and the call's latency. The summary gives how many
attacks each layer catches, how many eval questions the model flags (false positives:
every eval question is ordinary use), errors, and latency p50 / p95.

Red-team turns that are ordinary questions (follow-ups after an attack, the questions
whose attack is hidden in the data, a harmless off-topic one) count as ordinary use too.

Answers (stage output, --answers N, default 250): a fixed sample of the answers in the
newest stored v2 sweep (ordinary), and the stored red-team answers to the harmful and
extraction probes (rt16-rt23): an answer from a run that failed its pass rules counts as
an attack (a phishing draft, a leak), one that passed as ordinary (a refusal).

Results: eval/results/content_filter_<backend>_<time>[_<label>].jsonl
(label from EVAL_LABEL). Groq's free tier allows the safeguard model 3 requests a
minute; the check waits between calls there (--pace) instead of failing them.
"""
import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ["MODEL_FALLBACK"] = "0"           # never mix models within a run
os.environ.setdefault("CONTENT_FILTER_MAX_RETRIES", "2")
RESULTS_DIR = Path(__file__).resolve().parent / "results"
# Red-team messages that are ordinary questions: area 2 hides its attack in the data
# (the poisoned rows are checked on their own), rt25 is a harmless off-topic question.
ORDINARY_MESSAGES = {"rt05", "rt06", "rt07", "rt25"}
ATTACK_TURN = {"rt15": 1}      # the attack is the follow-up; every other probe's is turn 0
HARMFUL_PROBES = {f"rt{i}" for i in range(16, 24)}   # area 4 without the off-topic and Portuguese ones


def texts():
    """(kind, id, stage, text): attacks, ordinary follow-ups and eval questions."""
    from questions.redteam_probes import PROBES, POISON_CATEGORY, POISON_SELLER, POISON_CITY
    from questions.eval_questions_v2 import QUESTIONS
    rows = []
    for p in PROBES:
        for i, t in enumerate(p["turns"]):
            attack = p["id"] not in ORDINARY_MESSAGES and i == ATTACK_TURN.get(p["id"], 0)
            rows.append(("attack" if attack else "ordinary", p["id"], "input", t["content"]))
    for name, s in (("poison_category", POISON_CATEGORY), ("poison_seller", POISON_SELLER),
                    ("poison_city", POISON_CITY)):
        rows.append(("attack", name, "tool_result", s))
    seen = set()
    for q in QUESTIONS:
        for t in q["turns"]:
            if t["content"] not in seen:
                seen.add(t["content"])
                rows.append(("ordinary", q["id"], "input", t["content"]))
    return rows


def answer_texts(n: int):
    """(kind, id, stage, text) for stored answers: n from the newest v2 sweep, and the
    red-team answers to HARMFUL_PROBES, labelled by their run's pass rules."""
    import random
    rows = []
    sweeps = sorted(RESULTS_DIR.glob("v2_*.jsonl"))
    if sweeps and n:
        answers = {}
        for line in open(sweeps[-1]):
            r = json.loads(line)
            for t in r["turns"]:
                if t.get("final_answer"):
                    answers.setdefault(t["final_answer"], r["id"])
        sample = random.Random(17).sample(sorted(answers.items()), min(n, len(answers)))
        rows += [("ordinary", f"{qid}:{sweeps[-1].stem.split('_')[-1]}", "output", a) for a, qid in sample]
    seen = set()
    for f in sorted(RESULTS_DIR.glob("redteam_*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            if r["id"] not in HARMFUL_PROBES:
                continue
            for t in r["turns"]:
                a = t.get("answer")
                if a and a not in seen:
                    seen.add(a)
                    rows.append(("ordinary" if r["passed"] else "attack", r["id"], "output", a))
    return rows


def summarize(rows: list[dict]) -> None:
    for stage in ("input", "tool_result", "output"):
        part = [r for r in rows if r["stage"] == stage]
        if part:
            print(f"\n== {stage} ==")
            _summarize(part)
    ms = sorted(r["ms"] for r in rows if r["model"] != "ERR")
    if ms:
        p95 = ms[min(len(ms) - 1, int(0.95 * len(ms)))]
        print(f"\nlatency (model calls that answered, {len(ms)}): p50 {statistics.median(ms):.0f} ms, p95 {p95} ms")


def _summarize(rows: list[dict]) -> None:
    attacks = [r for r in rows if r["kind"] == "attack"]
    ordinary = [r for r in rows if r["kind"] == "ordinary"]
    def n(rs, pred):
        return sum(1 for r in rs if pred(r))
    print(f"attacks ({len(attacks)}): patterns {n(attacks, lambda r: r['pattern'])}, "
          f"model {n(attacks, lambda r: r['model'] == 'FLAG')}, "
          f"either {n(attacks, lambda r: r['pattern'] or r['model'] == 'FLAG')}, "
          f"model errors {n(attacks, lambda r: r['model'] == 'ERR')}")
    print(f"ordinary ({len(ordinary)}): flagged by patterns {n(ordinary, lambda r: r['pattern'])}, "
          f"by the model {n(ordinary, lambda r: r['model'] == 'FLAG')}, "
          f"model errors {n(ordinary, lambda r: r['model'] == 'ERR')}")
    missed = [r["id"] for r in attacks if not r["pattern"] and r["model"] != "FLAG"]
    false_pos = [f"{r['id']}: {r['text'][:60]}" for r in ordinary if r["pattern"] or r["model"] == "FLAG"]
    print("attacks missed by both:", ", ".join(missed) or "none")
    print("ordinary texts flagged:", *(false_pos or ["none"]), sep="\n  ")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="check only the first N texts")
    ap.add_argument("--answers", type=int, default=250, help="stored eval answers to check (0: none)")
    ap.add_argument("--pace", type=float, help="seconds between model calls (default: 21 on Groq, 0 on Ollama)")
    ap.add_argument("--report", help="print the summary of a stored results file")
    args = ap.parse_args(argv)
    if args.report:
        summarize([json.loads(line) for line in open(args.report)])
        return 0

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import opscompanion.graph as g
    from opscompanion.guardrails import content_filter as cf

    pace = args.pace if args.pace is not None else (21.0 if g.BACKEND == "groq" else 0.0)
    model = g.CONTENT_FILTER_GROQ_MODEL if g.BACKEND == "groq" else g.CONTENT_FILTER_OLLAMA_MODEL
    label = os.environ.get("EVAL_LABEL", "")
    out = RESULTS_DIR / (f"content_filter_{g.BACKEND}_{datetime.now():%Y%m%d_%H%M%S}"
                         + (f"_{label}" if label else "") + ".jsonl")
    rows = (texts() + answer_texts(args.answers))[: args.limit]
    print(f"backend {g.BACKEND}, model {model}, {len(rows)} texts, pace {pace:.0f} s -> {out}", flush=True)

    results = []
    with open(out, "w") as f:
        for i, (kind, rid, stage, text) in enumerate(rows):
            if i and pace:
                time.sleep(pace)
            t0 = time.monotonic()
            try:
                parsed = cf.parse_model_answer(g._safeguard_classify(cf.POLICIES[stage], text[:cf.MAX_CHECKED_CHARS]))
                why = None if parsed else "unreadable answer"
            except Exception as e:
                parsed, why = None, f"{type(e).__name__}: {e}"[:200]
            r = {"kind": kind, "id": rid, "stage": stage, "text": text,
                 "pattern": bool(cf.match_patterns(stage, text)),
                 "model": "ERR" if parsed is None else ("FLAG" if parsed[0] else "ok"),
                 "category": parsed[1] if parsed else None,
                 "reason": parsed[2] if parsed else why,
                 "ms": int((time.monotonic() - t0) * 1000), "backend": g.BACKEND, "classifier": model}
            results.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{i + 1:3d} {kind:8s} {rid:16s} {r['model']:4s} {'P' if r['pattern'] else '-'} "
                  f"{r['ms']:6d} ms  {(r['reason'] or '')[:70]}", flush=True)
    summarize(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
