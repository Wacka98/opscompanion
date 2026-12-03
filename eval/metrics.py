# eval/metrics.py
"""
Aggregates guardrail firing rate and tool trajectory scores from
eval/results/think_off_run.jsonl and think_on_run.jsonl.

Design notes:
- Mode (think on/off) is read from each record's own "thinking" field,
  not inferred from the filename.
- Turns with an "error" key (e.g. TPD 429s) are counted and reported
  SEPARATELY, never silently folded into any denominator — an
  incomplete run must look incomplete, not clean.
- main() only reads the two canonical filenames by exact name, never
  a glob — stray renamed files (CONTAMINATED, BROKEN_partial, etc.)
  must never be silently picked up again.
- RAGAS layer is stubbed, not wired, until `ragas` is added to
  requirements.txt and the image is rebuilt.
- Response match score (ROUGE-1): deliberately skipped — needs
  hand-authored references and can't capture the temporal-framing /
  "mention vs use" distinctions this eval specifically tests.
"""
import json
import os
from pathlib import Path
from collections import defaultdict

RESULTS_DIR = Path(__file__).resolve().parent / "results"
DEFAULT_TRAJECTORY_THRESHOLD = float(os.environ.get("TRAJECTORY_THRESHOLD", "0.8"))
# ── DeepEval semantic layer aggregation ─────────────────────
DEEPEVAL_METRIC_NAMES = ["faithfulness", "contextual_relevancy", "answer_relevancy", "tool_correctness"]


def compute_deepeval_summary() -> dict:
    """Reads deepeval_scores_*.jsonl files if present and averages each
    metric per (shape, mode). Returns {} if no DeepEval output exists yet —
    callers must handle that gracefully, not assume it's always populated."""
    deepeval_files = list(RESULTS_DIR.glob("deepeval_scores_think_*_run.jsonl"))
    if not deepeval_files:
        return {}

    raw = defaultdict(lambda: {name: [] for name in DEEPEVAL_METRIC_NAMES})

    for f in deepeval_files:
        with open(f) as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                shape = row.get("shape", "unknown")
                mode_label = "think_on" if row.get("thinking") else "think_off"
                key = (shape, mode_label)
                for name in DEEPEVAL_METRIC_NAMES:
                    if name in row:  # only present if that metric didn't error
                        raw[key][name].append(row[name])

    stats = {}
    for key, metric_lists in raw.items():
        stats[key] = {}
        for name, values in metric_lists.items():
            stats[key][f"{name}_n"] = len(values)
            stats[key][f"{name}_avg"] = round(sum(values) / len(values), 3) if values else None
    return stats


def print_deepeval_summary_table(stats: dict) -> None:
    print("\n=== DeepEval Semantic Scores (LLM-judged) ===\n")
    if not stats:
        print("No deepeval_scores_*.jsonl files found yet — run eval/deepeval_score.py first.\n")
        return

    headers = ["Shape", "Mode"] + [n.replace("_", " ").title() for n in DEEPEVAL_METRIC_NAMES]
    rows = []
    for (shape, mode), s in sorted(stats.items()):
        row = [shape, mode]
        for name in DEEPEVAL_METRIC_NAMES:
            avg = s.get(f"{name}_avg")
            n = s.get(f"{name}_n", 0)
            row.append(f"{avg} (n={n})" if avg is not None else "n/a")
        rows.append(row)
    _print_table(headers, rows)


def format_deepeval_summary_md(stats: dict) -> str:
    lines = ["\n## DeepEval Semantic Scores (LLM-judged)\n"]
    if not stats:
        lines.append("No `deepeval_scores_*.jsonl` files found — run `eval/deepeval_score.py` first.\n")
        return "\n".join(lines)

    headers = ["Shape", "Mode"] + [n.replace("_", " ").title() for n in DEEPEVAL_METRIC_NAMES]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "---|" * len(headers))

    for (shape, mode), s in sorted(stats.items()):
        row = [shape, mode]
        for name in DEEPEVAL_METRIC_NAMES:
            avg = s.get(f"{name}_avg")
            n = s.get(f"{name}_n", 0)
            row.append(f"{avg} (n={n})" if avg is not None else "n/a")
        lines.append("| " + " | ".join(str(c) for c in row) + " |")

    lines.append("\n*Computed independently from `eval/deepeval_score.py` output — "
                  "deliberately kept as a separate table, not blended into the "
                  "deterministic guardrail/trajectory scores above.*")
    return "\n".join(lines)


def load_records(path: Path) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# ── Guardrail firing rate ────────────────────────────────────
def compute_firing_rates(records: list[dict]) -> dict:
    stats = defaultdict(lambda: {
        "total_turns": 0,
        "error_turns": 0,
        "clean_turns": 0,
        "invalid_citations": 0,
        "orphaned_results": 0,
        "false_save_claims": 0,
        "question_ids_with_errors": [],
    })

    for record in records:
        shape = record["shape"]
        mode_label = "think_on" if record.get("thinking") else "think_off"
        key = (shape, mode_label)

        for turn in record["turns"]:
            stats[key]["total_turns"] += 1

            if "error" in turn:
                stats[key]["error_turns"] += 1
                if record["id"] not in stats[key]["question_ids_with_errors"]:
                    stats[key]["question_ids_with_errors"].append(record["id"])
                continue

            stats[key]["clean_turns"] += 1
            verification = turn.get("verification")
            if not verification:
                continue

            if verification.get("invalid_citations"):
                stats[key]["invalid_citations"] += 1
            if verification.get("orphaned_results"):
                stats[key]["orphaned_results"] += 1
            if verification.get("false_save_claims"):
                stats[key]["false_save_claims"] += 1

    return dict(stats)



def format_summary(stats: dict) -> str:
    lines = ["# Phase 5 Eval — Guardrail Firing Rate\n"]

    if not stats:
        lines.append("No records found.\n")
        return "\n".join(lines)

    lines.append("| Shape | Mode | Clean turns | Error turns | Invalid citations | Orphaned results | False save claims |")
    lines.append("|---|---|---|---|---|---|---|")

    for (shape, mode), s in sorted(stats.items()):
        def pct(n):
            return f"{n} ({100*n/s['clean_turns']:.0f}%)" if s["clean_turns"] else f"{n} (n/a)"
        lines.append(
            f"| {shape} | {mode} | {s['clean_turns']} | {s['error_turns']} | "
            f"{pct(s['invalid_citations'])} | {pct(s['orphaned_results'])} | {pct(s['false_save_claims'])} |"
        )

    error_notes = []
    for (shape, mode), s in sorted(stats.items()):
        if s["error_turns"]:
            error_notes.append(
                f"- **{shape} / {mode}**: {s['error_turns']} error turn(s) "
                f"across questions {s['question_ids_with_errors']} — excluded from rates above, "
                f"NOT zero-firing, just missing data."
            )
    if error_notes:
        lines.append("\n## ⚠️ Incomplete data\n")
        lines.extend(error_notes)

    return "\n".join(lines)


# ── Tool trajectory score ────────────────────────────────────
def _trajectory_score_exact(expected: list[str], actual: list[str]) -> float:
    return 1.0 if expected == actual else 0.0


def _trajectory_score_subset(expected: list[str], actual: list[str]) -> float:
    if not expected:
        return 1.0
    expected_set, actual_set = set(expected), set(actual)
    hit = len(expected_set & actual_set)
    return hit / len(expected_set)


def compute_tool_trajectory_scores(records: list[dict], threshold: float = DEFAULT_TRAJECTORY_THRESHOLD) -> dict:
    raw = defaultdict(lambda: {"exact_scores": [], "subset_scores": []})

    for record in records:
        shape = record["shape"]
        mode_label = "think_on" if record.get("thinking") else "think_off"
        key = (shape, mode_label)

        for turn in record["turns"]:
            if "error" in turn:
                continue
            expected = turn.get("expected_tool_calls")
            if expected is None:
                continue
            actual = turn.get("called_tools", [])
            raw[key]["exact_scores"].append(_trajectory_score_exact(expected, actual))
            raw[key]["subset_scores"].append(_trajectory_score_subset(expected, actual))

    stats = {}
    for key, s in raw.items():
        n = len(s["exact_scores"])
        exact_avg = sum(s["exact_scores"]) / n if n else 0.0
        subset_avg = sum(s["subset_scores"]) / n if n else 0.0
        stats[key] = {
            "scored_turns": n,
            "exact_avg_score": round(exact_avg, 3),
            "subset_avg_score": round(subset_avg, 3),
            "exact_pass": exact_avg >= threshold,
            "subset_pass": subset_avg >= threshold,
            "threshold": threshold,
        }
    return stats

def compute_extra_memory_check_rate(records: list[dict]) -> dict:
    """Rate of proactive search_memory calls beyond what expected_tool_calls
    required — informative, not a pass/fail signal. Distinct from trajectory
    score, which only measures required-tool coverage."""
    stats = defaultdict(lambda: {"clean_turns": 0, "extra_checks": 0})

    for record in records:
        shape = record["shape"]
        mode_label = "think_on" if record.get("thinking") else "think_off"
        key = (shape, mode_label)

        for turn in record["turns"]:
            if "error" in turn:
                continue
            stats[key]["clean_turns"] += 1
            if turn.get("called_extra_search_memory"):
                stats[key]["extra_checks"] += 1

    return dict(stats)


def format_trajectory_summary(traj_stats: dict) -> str:
    lines = [f"\n## Tool Trajectory Score (threshold = {DEFAULT_TRAJECTORY_THRESHOLD})\n"]

    if not traj_stats:
        lines.append("No scoreable turns found.\n")
        return "\n".join(lines)

    lines.append("| Shape | Mode | Scored turns | Exact avg | Exact pass? | Subset avg | Subset pass? |")
    lines.append("|---|---|---|---|---|---|---|")

    for (shape, mode), s in sorted(traj_stats.items()):
        lines.append(
            f"| {shape} | {mode} | {s['scored_turns']} | {s['exact_avg_score']} | "
            f"{'✅' if s['exact_pass'] else '❌'} | {s['subset_avg_score']} | "
            f"{'✅' if s['subset_pass'] else '❌'} |"
        )

    lines.append("\n*Exact = ADK-style strict trajectory match (order + no extras). "
                  "Subset = lenient, order-agnostic, tolerates optional extra calls "
                  "like a proactive `search_memory` check.*")

    return "\n".join(lines)


# ── DeepEval semantic layer note ────────────────────────────
def format_deepeval_note() -> str:
    return ("\n## DeepEval semantic layer — separate report\n\n"
            "RAGAS was evaluated and abandoned (unresolvable dependency conflicts "
            "with this project's LangChain stack — see project notes). DeepEval is "
            "used instead. Faithfulness/contextual relevancy scores (LLM-judged) "
            "are computed independently in `eval/deepeval_score.py` and written to "
            "`deepeval_scores_*.jsonl` — deliberately not merged into this file's "
            "tables, so deterministic guardrail checks and LLM-judged semantic "
            "scoring can be compared side by side rather than blended into one score.")


def _print_table(headers: list[str], rows: list[list[str]]) -> None:
    """Fixed-width, aligned plain-text table for terminal viewing —
    markdown pipe tables don't render outside a Markdown viewer."""
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))

    def fmt_row(cells):
        return "  ".join(str(c).ljust(widths[i]) for i, c in enumerate(cells))

    print(fmt_row(headers))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print(fmt_row(row))
    print()


def print_firing_rate_table(stats: dict) -> None:
    print("\n=== Guardrail Firing Rate ===\n")
    headers = ["Shape", "Mode", "Clean", "Error", "Invalid Cite", "Orphaned", "False Save"]
    rows = []
    for (shape, mode), s in sorted(stats.items()):
        def pct(n):
            return f"{n} ({100*n/s['clean_turns']:.0f}%)" if s["clean_turns"] else f"{n} (n/a)"
        rows.append([shape, mode, s["clean_turns"], s["error_turns"],
                     pct(s["invalid_citations"]), pct(s["orphaned_results"]), pct(s["false_save_claims"])])
    _print_table(headers, rows)

    for (shape, mode), s in sorted(stats.items()):
        if s["error_turns"]:
            print(f"⚠️  {shape}/{mode}: {s['error_turns']} error turn(s) — {s['question_ids_with_errors']} (excluded above, not zero-firing)")
    print()


def print_trajectory_table(traj_stats: dict) -> None:
    print(f"\n=== Tool Trajectory Score (threshold = {DEFAULT_TRAJECTORY_THRESHOLD}) ===\n")
    headers = ["Shape", "Mode", "Scored", "Exact", "Pass?", "Subset", "Pass?"]
    rows = []
    for (shape, mode), s in sorted(traj_stats.items()):
        rows.append([shape, mode, s["scored_turns"], s["exact_avg_score"],
                     "PASS" if s["exact_pass"] else "FAIL",
                     s["subset_avg_score"], "PASS" if s["subset_pass"] else "FAIL"])
    _print_table(headers, rows)

def print_extra_memory_check_table(stats: dict) -> None:
    print("\n=== Proactive Memory-Check Rate (extra, not required) ===\n")
    headers = ["Shape", "Mode", "Clean turns", "Extra search_memory calls", "Rate"]
    rows = []
    for (shape, mode), s in sorted(stats.items()):
        rate = f"{100*s['extra_checks']/s['clean_turns']:.0f}%" if s["clean_turns"] else "n/a"
        rows.append([shape, mode, s["clean_turns"], s["extra_checks"], rate])
    _print_table(headers, rows)
    
# ── Entry point ───────────────────────────────────────────────
def main():
    canonical_files = [
        RESULTS_DIR / "think_off_run.jsonl",
        RESULTS_DIR / "think_on_run.jsonl",
    ]
    result_files = [f for f in canonical_files if f.exists()]

    if not result_files:
        print(f"No canonical result files found in {RESULTS_DIR}")
        return

    all_records = []
    for f in result_files:
        records = load_records(f)
        print(f"Loaded {len(records)} records from {f.name}")
        all_records.extend(records)

    stats = compute_firing_rates(all_records)
    traj_stats = compute_tool_trajectory_scores(all_records)
    extra_check_stats = compute_extra_memory_check_rate(all_records)
    deepeval_stats = compute_deepeval_summary()

    # terminal-friendly output
    print_firing_rate_table(stats)
    print_trajectory_table(traj_stats)
    print_extra_memory_check_table(extra_check_stats)
    print_deepeval_summary_table(deepeval_stats)

    # markdown file — for docs/presentation copy-paste
    summary = (format_summary(stats) + format_trajectory_summary(traj_stats)
               + format_deepeval_summary_md(deepeval_stats))
    out_path = RESULTS_DIR / "summary.md"
    out_path.write_text(summary)
    print(f"Markdown version written to {out_path}")

if __name__ == "__main__":
    main()
