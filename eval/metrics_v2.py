import json, sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trace_metrics import pass_at_k, stability, numeric_grounding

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
              f"{avg([x['numeric_grounding']['score'] for x in m])!s:>5}")


if __name__ == "__main__":
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted(RESULTS_DIR.glob("v2_*.jsonl"))[-1]
    main(p)