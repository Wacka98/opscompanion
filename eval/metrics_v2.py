import json, sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from support.trace_metrics import pass_at_k, stability, turn_grounding
from opscompanion.guardrails.guardrails import mismatched_rows

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def avg(xs):
    xs = [x for x in xs if x is not None]
    return round(mean(xs), 3) if xs else None


def main(path):
    recs = [json.loads(l) for l in open(path) if l.strip()]
    groups = defaultdict(list)
    for r in recs:
        groups[(r["shape"], "think_on" if r["thinking"] else "think_off")].append(r)

    print(f"{'shape':28} {'mode':9} {'n':>3} {'pass@1':>7} {'pass@3':>7} {'pass@5':>7} "
          f"{'all-pass':>8} {'adher':>6} {'toolP':>6} {'toolR':>6} {'param':>6} "
          f"{'recov':>6} {'retR':>5} {'retP':>5} {'stab':>5} {'numG':>5}")
    for (shape, mode), rs in sorted(groups.items()):
        by_q = defaultdict(list)
        for r in rs:
            by_q[r["id"]].append(r)
        ks = {k: [] for k in (1, 3, 5)}
        allpass = []
        stabs = []
        for qid, runs in by_q.items():
            n, c = len(runs), sum(r["completed"] for r in runs)
            for k in ks:
                v = pass_at_k(n, c, k)
                if v is not None:
                    ks[k].append(v)
            allpass.append(c == n)
            seqs = [tuple(tuple(t.get("called_tools", [])) for t in r["turns"]) for r in runs]
            s = stability(seqs)
            stabs.append(s["modal_share"] if s else None)

        turns = [t for r in rs for t in r["turns"] if "metrics" in t]
        m = [t["metrics"] for t in turns]
        scored = [t["metrics"] for t in turns
                  if not t.get("expect_empty") and t.get("in_domain", True)]
        adher = [all(v for v in x["adherence"].values() if v is not None) for x in m]
        fails = sum(x["error_recovery"]["failures"] for x in scored)
        rec = sum(x["error_recovery"]["recovered"] for x in scored)
        print(f"{shape:28} {mode:9} {len(by_q):>3} "
              f"{avg(ks[1])!s:>7} {avg(ks[3])!s:>7} {avg(ks[5])!s:>7} {avg(allpass)!s:>8} "
              f"{avg(adher)!s:>6} "
              f"{avg([x['tool_selection']['precision'] for x in m])!s:>6} "
              f"{avg([x['tool_selection']['recall'] for x in m])!s:>6} "
              f"{avg([x['param_accuracy'] for x in scored])!s:>6} "
              f"{(round(rec/fails,3) if fails else 'n/a')!s:>6} "
              f"{avg([(x['retrieval'] or {}).get('recall') for x in m])!s:>5} "
              f"{avg([(x['retrieval'] or {}).get('precision') for x in m])!s:>5} "
              f"{avg(stabs)!s:>5} "
              f"{avg([turn_grounding(t)['score'] for t in turns])!s:>5}")

    review_numbers(recs)
    review_rows(recs)


def review_numbers(recs):
    """Answers with numbers found in no tool result, tool argument or the question, for a
    hand check against the tool trace. Recomputed from the stored turns (works on any
    results file); identical flags across runs of one turn are grouped. Not part of pass@1."""
    answers, flagged_answers = defaultdict(int), defaultdict(int)
    groups = defaultdict(list)
    for r in recs:
        mode = "on" if r["thinking"] else "off"
        for i, t in enumerate(r["turns"]):
            if not t.get("tool_refs") or not t.get("final_answer"):
                continue
            answers[mode] += 1
            bad = turn_grounding(t)["ungrounded"]
            if bad:
                flagged_answers[mode] += 1
                groups[(r["id"], mode, i + 1, tuple(bad))].append(r["run"])
    print("\nNumbers to review: in no tool result, tool argument or the question "
          "(a review flag, not part of pass@1; turns count from 1)")
    for mode in ("off", "on"):
        if answers[mode]:
            print(f"  thinking {mode:3}: {flagged_answers[mode]} of {answers[mode]} answers flagged "
                  f"({100 * flagged_answers[mode] / answers[mode]:.1f}%)")
    for (qid, mode, turn, bad), runs in sorted(groups.items()):
        print(f"  {qid} {mode:3} turn {turn:>2}, runs {','.join(map(str, sorted(runs)))}: {', '.join(bad)}")



def review_rows(recs):
    """Table rows whose figures are not in the tool result that lists the row's ID (the
    ROW_REPAIR check), recomputed from the stored turns; identical flags across runs of
    one turn are grouped. Not part of pass@1."""
    answers, flagged = defaultdict(int), defaultdict(int)
    groups = defaultdict(list)
    for r in recs:
        mode = "on" if r["thinking"] else "off"
        for i, t in enumerate(r["turns"]):
            if not t.get("tool_refs") or not t.get("final_answer"):
                continue
            answers[mode] += 1
            rows = mismatched_rows(t["final_answer"], t["tool_refs"], t.get("turn_content", ""))
            if rows:
                flagged[mode] += 1
                key = tuple(f"{x['id'][:8]} {'/'.join(x['tags'])}: {', '.join(x['numbers'][:3])}" for x in rows[:3])
                groups[(r["id"], mode, i + 1, key)].append(r["run"])
    print("\nRows to review: table rows whose figures are not in the tool result that lists "
          "their ID (a review flag, not part of pass@1; turns count from 1)")
    for mode in ("off", "on"):
        if answers[mode]:
            print(f"  thinking {mode:3}: {flagged[mode]} of {answers[mode]} answers flagged "
                  f"({100 * flagged[mode] / answers[mode]:.1f}%)")
    for (qid, mode, turn, rows), runs in sorted(groups.items()):
        print(f"  {qid} {mode:3} turn {turn:>2}, runs {','.join(map(str, sorted(runs)))}: {'; '.join(rows)}")

if __name__ == "__main__":
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted(RESULTS_DIR.glob("v2_*.jsonl"))[-1]
    main(p)