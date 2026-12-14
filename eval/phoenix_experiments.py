"""Publish finished eval sweeps to Phoenix as Datasets and Experiments, from the
stored results (no agent re-runs, no GPU).

  python eval/phoenix_experiments.py refq fit            # sweep labels
  python eval/phoenix_experiments.py refq --dry-run      # print what would be logged

- Dataset `opscompanion-questions-v2`: one example per question, built (if new)
  from the given sweep with the most questions, from its `.questions.json` + `.ground_truth.json` (input = the turns, output =
  expected tools and required strings per turn, metadata = id and shape).
- One experiment per sweep and mode, e.g. `refq · thinking on`, with the switches
  and lineage from `.config.json` as metadata. Each question run is an experiment
  run (repetition = run + 1) linked to its stored trace.
- Evaluations per run: completed, adherence, tool precision / recall, and the
  judge scores for run 0 where a `deepeval_scores_v2_<sweep>.jsonl` exists.
- Idempotent: an experiment whose name already exists on the dataset is skipped.
  A sweep whose questions differ from the dataset's (the older 39-question eval)
  is skipped too; question-subset sweeps whose questions match are accepted.
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean

RESULTS_DIR = Path(__file__).resolve().parent / "results"
DATASET_NAME = "opscompanion-questions-v2"
DEFAULT_URL = os.getenv("PHOENIX_BASE_URL", "http://localhost:6006")
JUDGE_METRICS = ("faithfulness", "answer_relevancy", "contextual_relevancy")


# ---- finding and loading a sweep ------------------------------------------
def find_sweep(label: str, results_dir: Path = RESULTS_DIR) -> Path:
    """Results JSONL for a sweep label (e.g. `refq`), in results/ or results/archive/.
    A path to a .jsonl file is accepted as is."""
    p = Path(label)
    if p.suffix == ".jsonl" and p.exists():
        return p
    hits = sorted(h for d in (results_dir, results_dir / "archive")
                  for h in d.glob(f"v2_*_{label}.jsonl"))
    if not hits:
        raise FileNotFoundError(f"no results file for sweep '{label}' in {results_dir}")
    if len(hits) > 1:
        raise ValueError(f"sweep '{label}' is ambiguous: {[h.name for h in hits]}")
    return hits[0]


def sweep_label(results_path: Path) -> str:
    """`v2_ollama_20261208_011102_refq.jsonl` -> `refq`."""
    parts = results_path.stem.split("_", 4)
    return parts[4] if len(parts) == 5 else results_path.stem


def sweep_time(results_path: Path) -> datetime:
    """Start time of the sweep from its file name, in the laptop's time zone; the
    file's modification time if the name carries none."""
    parts = results_path.stem.split("_")
    try:
        return datetime.strptime(f"{parts[2]}_{parts[3]}", "%Y%m%d_%H%M%S").astimezone()
    except (IndexError, ValueError):
        return datetime.fromtimestamp(results_path.stat().st_mtime).astimezone()


def _read_json(path: Path, default):
    return json.loads(path.read_text()) if path.exists() else default


def load_sweep(results_path: Path) -> dict:
    base = results_path.with_suffix("")
    judge = results_path.parent / f"deepeval_scores_{results_path.stem}.jsonl"
    return {
        "label": sweep_label(results_path),
        "path": results_path,
        "time": sweep_time(results_path),
        "rows": [json.loads(l) for l in results_path.read_text().splitlines() if l.strip()],
        "questions": _read_json(base.with_suffix(".questions.json"), None),
        "ground_truth": _read_json(base.with_suffix(".ground_truth.json"), {}),
        "config": _read_json(base.with_suffix(".config.json"), {}),
        "judge": ([json.loads(l) for l in judge.read_text().splitlines() if l.strip()]
                  if judge.exists() else []),
    }


# ---- dataset examples -----------------------------------------------------
def build_examples(questions: list[dict], ground_truth: dict) -> list[dict]:
    """One example per question: input = the user turns, output = what each turn
    is checked against, metadata = id and shape (the id is how runs find it)."""
    examples = []
    for q in questions:
        turns = q["turns"]
        examples.append({
            "input": {"turns": [t["content"] for t in turns]},
            "output": {
                "expected_tool_calls": [t.get("expected_tool_calls", []) for t in turns],
                "must_contain": [ground_truth.get(f"{q['id']}:{i}", [])
                                 for i in range(len(turns))],
            },
            "metadata": {"id": q["id"], "shape": q["shape"]},
        })
    return examples


def example_key(example: dict) -> str:
    """Canonical form of an example's content, to check a sweep uses the same question."""
    return json.dumps({"input": example["input"], "output": example["output"]}, sort_keys=True)


def match_examples(sweep_examples: list[dict], dataset_examples: list[dict]) -> dict | None:
    """{question id: dataset example id} if every question of the sweep is in the
    dataset unchanged, else None."""
    by_qid = {e["metadata"].get("id"): e for e in dataset_examples}
    ids = {}
    for e in sweep_examples:
        qid = e["metadata"]["id"]
        d = by_qid.get(qid)
        if d is None or example_key(d) != example_key(e):
            return None
        ids[qid] = d["id"]
    return ids


# ---- experiments, runs and evaluations ------------------------------------
def mode_name(thinking: bool) -> str:
    return "thinking on" if thinking else "thinking off"


def experiment_name(label: str, thinking: bool) -> str:
    return f"{label} · {mode_name(thinking)}"


def pass_at_1(rows: list[dict]) -> float | None:
    """Mean over questions of the share of passing runs (as in metrics_v2.py)."""
    by_q = defaultdict(list)
    for r in rows:
        by_q[r["id"]].append(bool(r["completed"]))
    return round(mean(sum(v) / len(v) for v in by_q.values()), 3) if by_q else None


def experiment_metadata(sweep: dict, thinking: bool, rows: list[dict]) -> dict:
    cfg = sweep["config"]
    return {
        "sweep": sweep["label"],
        "results_file": sweep["path"].name,
        "mode": mode_name(thinking),
        "pass_at_1": pass_at_1(rows),
        "questions": len({r["id"] for r in rows}),
        "runs_per_question": max(r["run"] for r in rows) + 1,
        "switches": cfg.get("switches", {}),
        **cfg.get("lineage", {}),
    }


def run_output(row: dict) -> dict:
    return {"turns": [{"final_answer": t.get("final_answer"),
                       "called_tools": t.get("called_tools", [])} for t in row["turns"]]}


def run_error(row: dict) -> str | None:
    errs = [f"turn {i}: {t['error']}" for i, t in enumerate(row["turns"]) if t.get("error")]
    return "; ".join(errs) or None


def run_trace_id(row: dict) -> str | None:
    """Each question run is one trace; its turns all carry that trace id."""
    return next((t["trace_id"] for t in row["turns"] if t.get("trace_id")), None)


def _avg(xs):
    xs = [x for x in xs if x is not None]
    return round(mean(xs), 4) if xs else None


def _per_turn(values) -> str:
    return ", ".join(f"t{i} {'n/a' if v is None else f'{v:.2f}'}" for i, v in enumerate(values))


def run_evaluations(row: dict, judge_turns: list[dict]) -> list[dict]:
    """Evaluations of one question run. Code metrics are means over the run's turns,
    like metrics_v2.py; judge scores only where the judge scored this run."""
    turns = row["turns"]
    m = [t.get("metrics") or {} for t in turns]
    evals = [{"name": "completed", "score": 1.0 if row["completed"] else 0.0,
              "label": "pass" if row["completed"] else "fail",
              "explanation": None if row["completed"] else
              "failed turns: " + ", ".join(str(i) for i, t in enumerate(turns)
                                           if not t.get("completed"))}]
    adher = [all(v for v in x["adherence"].values() if v is not None)
             if "adherence" in x else None for x in m]
    failed = [f"t{i}: " + ", ".join(k for k, v in x["adherence"].items() if v is False)
              for i, x in enumerate(m) if "adherence" in x and not adher[i]]
    evals.append({"name": "adherence", "score": _avg(adher),
                  "explanation": "; ".join(failed) or None})
    for key, name in (("precision", "tool_precision"), ("recall", "tool_recall")):
        vals = [(x.get("tool_selection") or {}).get(key) for x in m]
        evals.append({"name": name, "score": _avg(vals), "explanation": _per_turn(vals)})
    judged = sorted(judge_turns, key=lambda j: j["turn"])
    for metric in JUDGE_METRICS:
        vals = [j.get(metric) for j in judged]
        if any(v is not None for v in vals):
            evals.append({"name": metric, "annotator_kind": "LLM", "score": _avg(vals),
                          "explanation": _per_turn(vals)})
    return [e for e in evals if e["score"] is not None]


def judge_index(judge: list[dict]) -> dict:
    idx = defaultdict(list)
    for j in judge:
        idx[(j["id"], bool(j["thinking"]), j["run"])].append(j)
    return idx


# ---- talking to Phoenix ---------------------------------------------------
def get_or_create_dataset(client, examples: list[dict], name: str = DATASET_NAME):
    """The dataset if it exists (unchanged), else a new one from these examples."""
    names = {d["name"] for d in client.datasets.list()}
    if name in names:
        return client.datasets.get_dataset(dataset=name), False
    ds = client.datasets.create_dataset(
        name=name, examples=examples,
        dataset_description="OpsCompanion eval questions (full-history eval, 43 questions). "
                            "Output: expected tools and required strings per turn.")
    return ds, True


def publish_sweep(client, sweep: dict, dataset, log=print) -> list[str]:
    """Log one sweep as one experiment per mode. Returns the experiment names logged."""
    label = sweep["label"]
    if not sweep["questions"]:
        log(f"[{label}] skipped: no .questions.json")
        return []
    ids = match_examples(build_examples(sweep["questions"], sweep["ground_truth"]),
                         list(dataset.examples))
    if ids is None:
        log(f"[{label}] skipped: its questions differ from dataset '{dataset.name}' "
            "(a different eval version)")
        return []
    existing = {e["name"]: e for e in client.experiments.list(dataset_id=dataset.id)}
    judges = judge_index(sweep["judge"])
    logged = []
    for thinking in sorted({bool(r["thinking"]) for r in sweep["rows"]}):
        name = experiment_name(label, thinking)
        rows = [r for r in sweep["rows"] if bool(r["thinking"]) == thinking]
        if name in existing:
            e = existing[name]
            note = ("" if e.get("successful_run_count", len(rows)) + e.get("failed_run_count", 0)
                    >= len(rows) else
                    f" (incomplete: {e.get('successful_run_count')} of {len(rows)} runs; "
                    "delete it in Phoenix and rerun to redo it)")
            log(f"[{name}] skipped: already on the dataset{note}")
            continue
        exp = client.experiments.create(
            dataset_id=dataset.id, dataset_version_id=dataset.version_id,
            experiment_name=name,
            experiment_description=f"Sweep {label} ({sweep['path'].name}), {mode_name(thinking)}. "
                                   "Logged from stored results; run times are not recorded.",
            experiment_metadata=experiment_metadata(sweep, thinking, rows),
            repetitions=max(r["run"] for r in rows) + 1)
        n_evals = 0
        for r in sorted(rows, key=lambda r: (r["id"], r["run"])):
            run = client.experiments.log_run(
                experiment_id=exp["id"], dataset_example_id=ids[r["id"]],
                output=run_output(r), start_time=sweep["time"], end_time=sweep["time"],
                repetition_number=r["run"] + 1, trace_id=run_trace_id(r), error=run_error(r))
            for ev in run_evaluations(r, judges.get((r["id"], thinking, r["run"]), [])):
                client.experiments.log_evaluation(
                    experiment_run_id=run["id"], name=ev["name"],
                    annotator_kind=ev.get("annotator_kind", "CODE"), score=ev["score"],
                    label=ev.get("label"), explanation=ev.get("explanation"))
                n_evals += 1
        log(f"[{name}] logged {len(rows)} runs, {n_evals} evaluations, "
            f"pass@1 {pass_at_1(rows)}: {client.experiments.get_experiment_url(dataset.id, exp['id'])}")
        logged.append(name)
    return logged


# ---- dry run --------------------------------------------------------------
def describe_sweep(sweep: dict, log=print) -> None:
    judges = judge_index(sweep["judge"])
    q = sweep["questions"] or []
    log(f"[{sweep['label']}] {sweep['path'].name}: {len(q)} questions, {len(sweep['rows'])} runs, "
        f"judge file: {'yes' if sweep['judge'] else 'no'}")
    for thinking in sorted({bool(r["thinking"]) for r in sweep["rows"]}):
        rows = [r for r in sweep["rows"] if bool(r["thinking"]) == thinking]
        counts = defaultdict(int)
        for r in rows:
            for ev in run_evaluations(r, judges.get((r["id"], thinking, r["run"]), [])):
                counts[ev["name"]] += 1
        log(f"  {experiment_name(sweep['label'], thinking)}: {len(rows)} runs, "
            f"pass@1 {pass_at_1(rows)}, evaluations {dict(counts)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sweeps", nargs="+", help="sweep labels (e.g. refq fit) or results .jsonl paths")
    ap.add_argument("--base-url", default=DEFAULT_URL)
    ap.add_argument("--dataset", default=DATASET_NAME)
    ap.add_argument("--dry-run", action="store_true", help="print what would be logged; no server")
    args = ap.parse_args(argv)

    sweeps = [load_sweep(find_sweep(s)) for s in args.sweeps]
    if args.dry_run:
        for s in sweeps:
            describe_sweep(s)
        return 0

    from dotenv import load_dotenv
    from phoenix.client import Client
    load_dotenv()  # PHOENIX_API_KEY, which phoenix.client sends
    client = Client(base_url=args.base_url)
    # a new dataset is built from the sweep with the most questions (not a subset sweep)
    first = max((s for s in sweeps if s["questions"]), key=lambda s: len(s["questions"]),
                default=None)
    if first is None:
        print("no sweep has a .questions.json")
        return 1
    dataset, created = get_or_create_dataset(
        client, build_examples(first["questions"], first["ground_truth"]), args.dataset)
    print(f"dataset '{dataset.name}' {'created from ' + first['label'] if created else 'found'}: "
          f"{len(list(dataset.examples))} examples, version {dataset.version_id}")
    for s in sweeps:
        publish_sweep(client, s, dataset)
    print(f"experiments: {client.experiments.get_dataset_experiments_url(dataset.id)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())