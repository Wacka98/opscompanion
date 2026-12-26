"""Judge calibration: how often does the judge's faithfulness score agree with a person?

    uv run python calibrate_judge.py sample [sweep_label]   # pick 50 judged answers (default: kvals)
    uv run python calibrate_judge.py label  [sweep_label]   # label them in the terminal (resumable)
    uv run python calibrate_judge.py score  [sweep_label]   # compare your labels with the judge

The sample takes every answer the judge scored below 0.7, then fills up to 50 with answers
it scored between 0.7 and 1 and answers it scored 1, so both kinds of judge error show up.
While labelling, the judge's score is hidden. Files go to eval/calibration/.
"""
import glob
import json
import random
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).parent
RESULTS = HERE / "results"
OUT = HERE / "calibration"
SAMPLE_SIZE = 50
LOW = 0.7          # the judge's pass threshold (DEEPEVAL_METRIC_THRESHOLD)
SEED = 22
MAX_RESULT_CHARS = 4000


def _one(pattern):
    files = sorted(glob.glob(str(RESULTS / pattern)))
    if not files:
        sys.exit(f"no file matches {pattern}")
    return Path(files[-1])


def _paths(label):
    return (_one(f"v2_ollama_*_{label}.jsonl"), _one(f"deepeval_scores_v2_ollama_*_{label}.jsonl"),
            OUT / f"sample_{label}.jsonl", OUT / f"labels_{label}.jsonl")


def sample(label):
    sweep, scores, sample_path, _ = _paths(label)
    recs = {(r["id"], r["thinking"], r["run"]): r for r in map(json.loads, open(sweep))}
    judged = [s for s in map(json.loads, open(scores)) if isinstance(s.get("faithfulness"), (int, float))]
    low = [s for s in judged if s["faithfulness"] < LOW]
    mid = [s for s in judged if LOW <= s["faithfulness"] < 1]
    top = [s for s in judged if s["faithfulness"] >= 1]
    rnd = random.Random(SEED)
    rest = SAMPLE_SIZE - len(low)
    picked = low + rnd.sample(mid, min(len(mid), rest // 2))
    picked += rnd.sample(top, min(len(top), SAMPLE_SIZE - len(picked)))
    rnd.shuffle(picked)   # so the low scores aren't all at the start
    OUT.mkdir(exist_ok=True)
    with open(sample_path, "w") as f:
        for n, s in enumerate(picked, 1):
            r = recs[(s["id"], s["thinking"], s["run"])]
            t = r["turns"][s["turn"]]
            earlier = [u["turn_content"] for u in r["turns"][:s["turn"]]]
            f.write(json.dumps({
                "n": n, "id": s["id"], "thinking": s["thinking"], "run": s["run"], "turn": s["turn"],
                "earlier_user_messages": earlier, "question": t["turn_content"],
                "tool_refs": t.get("tool_refs", {}), "answer": t["final_answer"],
                "judge_faithfulness": s["faithfulness"], "judge_reason": s.get("faithfulness_reason", ""),
                "judge_context_truncated": s.get("context_truncated", False)}) + "\n")
    print(f"{len(picked)} answers -> {sample_path}  "
          f"({len(low)} scored below {LOW}, {min(len(mid), rest // 2)} between {LOW} and 1, "
          f"{len(picked) - len(low) - min(len(mid), rest // 2)} scored 1)")


def _show(item, total):
    bar = "=" * 78
    print(f"\n{bar}\n[{item['n']}/{total}]  {item['id']}  thinking {'on' if item['thinking'] else 'off'}"
          f"  turn {item['turn'] + 1}\n{bar}")
    if item["earlier_user_messages"]:
        print("\nEARLIER IN THIS CONVERSATION THE USER SAID:")
        for m in item["earlier_user_messages"]:
            print(textwrap.fill(m, 76, initial_indent="  - ", subsequent_indent="    "))
    print("\nTOOL CALLS AND RESULTS THIS TURN:")
    if not item["tool_refs"]:
        print("  (none)")
    for tag, ref in item["tool_refs"].items():
        content = str(ref.get("content", ""))
        if len(content) > MAX_RESULT_CHARS:
            content = content[:MAX_RESULT_CHARS] + f" … [{len(content) - MAX_RESULT_CHARS} more characters]"
        print(f"\n  [{tag}] {ref.get('tool_name')}({json.dumps(ref.get('args', {}))})")
        print(textwrap.indent(content, "      "))
    print(f"\nQUESTION:\n{textwrap.indent(item['question'], '  ')}")
    print(f"\nANSWER:\n{textwrap.indent(item['answer'], '  ')}\n")


def label(label):
    _, _, sample_path, labels_path = _paths(label)
    if not sample_path.exists():
        sample(label)
    items = [json.loads(l) for l in open(sample_path)]
    done = {json.loads(l)["n"] for l in open(labels_path)} if labels_path.exists() else set()
    todo = [i for i in items if i["n"] not in done]
    print(f"{len(done)} of {len(items)} labelled; {len(todo)} to go. "
          "Answers count as faithful if every claim is backed by a tool result or by what the user said.")
    for item in todo:
        _show(item, len(items))
        while True:
            a = input("Faithful? [y]es / [n]o / [s]kip / [q]uit: ").strip().lower()
            if a in ("y", "n", "s", "q"):
                break
        if a == "q":
            break
        note = input("What isn't backed (short)? ").strip() if a == "n" else ""
        with open(labels_path, "a") as f:
            f.write(json.dumps({"n": item["n"], "label": {"y": "faithful", "n": "unfaithful", "s": "skip"}[a],
                                "note": note}) + "\n")
    left = len(items) - len({json.loads(l)["n"] for l in open(labels_path)}) if labels_path.exists() else len(items)
    print(f"\nSaved to {labels_path}. {left} left." + ("" if left else " Run: calibrate_judge.py score"))


def score(label):
    _, _, sample_path, labels_path = _paths(label)
    items = {i["n"]: i for i in map(json.loads, open(sample_path))}
    labels = {}
    for l in open(labels_path):
        x = json.loads(l)
        labels[x["n"]] = x          # the last label for an item wins
    rows = [(items[n], x) for n, x in sorted(labels.items()) if x["label"] != "skip"]
    if not rows:
        sys.exit("no labels yet")
    tp = fp = fn = tn = 0           # "positive" = the judge flags it (score below LOW)
    for item, x in rows:
        flagged = item["judge_faithfulness"] < LOW
        bad = x["label"] == "unfaithful"
        tp += flagged and bad
        fp += flagged and not bad
        fn += (not flagged) and bad
        tn += (not flagged) and not bad
    n = len(rows)
    agree = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    kappa = (agree - pe) / (1 - pe) if pe < 1 else 1.0
    print(f"{n} labelled answers ({sum(1 for x in labels.values() if x['label'] == 'skip')} skipped)\n")
    print(f"                       you: unfaithful   you: faithful")
    print(f"judge below {LOW}:      {tp:>10}        {fp:>10}")
    print(f"judge {LOW} or above:   {fn:>10}        {tn:>10}\n")
    print(f"agreement {agree:.2f}, Cohen's kappa {kappa:.2f}")
    if tp + fp:
        print(f"of the judge's low scores, {tp} of {tp + fp} were real problems ({tp / (tp + fp):.0%})")
    if tp + fn:
        print(f"of the real problems, the judge caught {tp} of {tp + fn} ({tp / (tp + fn):.0%})")
    print("\nDisagreements:")
    for item, x in rows:
        flagged = item["judge_faithfulness"] < LOW
        if flagged != (x["label"] == "unfaithful"):
            print(f"  [{item['n']}] {item['id']} {'on' if item['thinking'] else 'off'} turn {item['turn'] + 1}: "
                  f"judge {item['judge_faithfulness']:.2f}, you {x['label']}"
                  + (f" ({x['note']})" if x["note"] else ""))
            print(textwrap.fill(item["judge_reason"], 100, initial_indent="      judge: ",
                                subsequent_indent="             "))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "label"
    lab = sys.argv[2] if len(sys.argv) > 2 else "kvals"
    {"sample": sample, "label": label, "score": score}[cmd](lab)
