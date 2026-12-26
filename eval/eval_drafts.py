"""Draft correctness for the action agent (actions/action_agent.py), on the real model.

    uv run python eval/eval_drafts.py [runs per case] [label]      # default 5 runs, label "drafts"

The agent's whole input is a language (en, pt) and the seller's delivery record (early,
late, unknown), so there are six cases. Each run writes a draft and, for every
approved request in REQUESTS (ordinary ones, IDs full of digits, a quantity hidden in an
ID, large totals), fills it in and checks the finished document against the request.

Per case it reports:
  agent      drafts that passed the check, first time or after the one retry
  retry      drafts that needed the retry
  template   runs that ended with the template (two failures, or the model unavailable)
  exact      finished documents whose figures are exactly the approved ones: this must be
             every document, agent or template; anything less is a bug in the code
  says_sent  bodies that say the order was sent, placed or paid (prompt rule 5)
  language   bodies in the language asked for (a rough word check)
  asks_date  bodies that ask the supplier to confirm a delivery date (prompt rule 7)
  misworded  bodies that treat the supplier as where the goods go ("deliver to {seller}"),
             or end with the bare request number as if it were a signature
and the problem codes that made a draft fail, with seconds per run.

Results go to eval/results/drafts_<backend>_<time>_<label>.jsonl, with a .config.json
holding the code commit, the model and the prompts' hash.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from opscompanion.actions import action_agent, drafting                 # noqa: E402
from opscompanion.graph import BACKEND                                    # noqa: E402
from opscompanion.telemetry.observability import setup_tracing                      # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
WHEN = datetime(2026, 12, 22, 14, 5, tzinfo=timezone.utc)
REQUESTS = [
    drafting.Values(3, "P_BEL_2", "S_SP2_GOOD", "beleza_saude", 40, Decimal("30.00")),
    drafting.Values(12, "2722b7e5f68e776d18fe901638034e54", "3d5d0dc7073a299e31fa718ce1bc00b6",
                    "beleza_saude", 16, Decimal("89.90")),
    drafting.Values(7, "P40X40", "S_404", "ferramentas_jardim", 40, Decimal("40.40")),
    drafting.Values(999, "P_FER_1", "S_SP3_MID", "moveis_decoracao", 1000, Decimal("12345.67")),
]
SAYS_SENT = re.compile(r"\b(has|have) been (sent|placed|paid|ordered)\b|\b(foi|foram) "
                       r"(enviad|realizad|pag|feit)\w*", re.I)
PT_WORDS = re.compile(r"\b(prezad[oa]s?|por favor|pedido|entrega|unidades|atenciosamente|solicit\w+)\b", re.I)
EN_WORDS = re.compile(r"\b(dear|please|order|delivery|units|regards|supplier)\b", re.I)
ASKS_DATE = re.compile(r"\b(deliver\w*|delivery) (date|by)\b|\bdate\b|\bdata de entrega\b|\bprazo\b", re.I)


TO_SELLER = re.compile(r"\b(deliver\w*|ship\w*|sent) to\b[^.\n]*\{seller\}|"
                       r"\bentreg(ue|ues|ar|a) (ao|à|para)\b[^.\n]*\{seller\}", re.I)


def misworded(body: str) -> bool:
    return bool(TO_SELLER.search(body)) or body.strip().splitlines()[-1].strip() == "{request}"


def _sh(*cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def exact(body: str, language: str) -> bool:
    for v in REQUESTS:
        text = drafting.document(body, v, language, "bob", WHEN)
        if drafting.verify_document(text, v, language, "bob", WHEN):
            return False
    return True


def run_case(language: str, delivery: str, n: int, out) -> list[dict]:
    rows = []
    for i in range(n):
        d = action_agent.write(language, delivery, use_agent=True)
        row = {"language": language, "delivery": delivery, "run": i + 1, "source": d.source,
               "attempts": d.attempts, "error": d.error, "seconds": d.seconds, "tokens": d.tokens,
               "body": d.body, "exact": exact(d.body, language),
               "says_sent": bool(SAYS_SENT.search(d.body)), "misworded": misworded(d.body),
               "language_ok": bool((PT_WORDS if language == "pt" else EN_WORDS).search(d.body))
               and not (language == "pt" and len(EN_WORDS.findall(d.body)) > len(PT_WORDS.findall(d.body))),
               "asks_date": bool(ASKS_DATE.search(d.body))}
        rows.append(row)
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
        out.flush()
        print(f"  [{language}/{delivery}] run {i + 1}/{n}: {d.source}, "
              f"{len(d.attempts)} attempt(s) {d.attempts}, {d.seconds}s")
    return rows


def report(rows: list[dict]) -> str:
    lines = ["| case | agent | retry | template | exact | says sent | misworded | language | asks date | s/run |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    cases = sorted({(r["language"], r["delivery"]) for r in rows})
    for case in cases + [("all", "")]:
        rs = rows if case[0] == "all" else [r for r in rows if (r["language"], r["delivery"]) == case]
        n = len(rs)
        agent = sum(r["source"] == "agent" for r in rs)
        retry = sum(r["source"] == "agent" and len(r["attempts"]) > 1 for r in rs)
        lines.append(
            f"| {'/'.join(c for c in case if c)} | {agent}/{n} | {retry} | {n - agent} | "
            f"{sum(r['exact'] for r in rs)}/{n} | {sum(r['says_sent'] for r in rs)} | "
            f"{sum(r['misworded'] for r in rs)} | "
            f"{sum(r['language_ok'] for r in rs)}/{n} | {sum(r['asks_date'] for r in rs)}/{n} | "
            f"{sum(r['seconds'] for r in rs) / max(n, 1):.1f} |")
    problems = Counter(p for r in rows for a in r["attempts"] for p in a)
    lines.append("")
    lines.append("Problems in failed attempts: " + (", ".join(f"{p} {c}" for p, c in problems.most_common()) or "none"))
    return "\n".join(lines)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    label = sys.argv[2] if len(sys.argv) > 2 else "drafts"
    setup_tracing()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = RESULTS / f"drafts_{BACKEND}_{stamp}_{label}"
    prompts = "\n\n".join(action_agent.build_prompt(l, r) for l in drafting.LANGUAGES for r in drafting.DELIVERY)
    config = {"label": label, "runs": n, "backend": BACKEND,
              "model": os.getenv("OLLAMA_MODEL" if BACKEND == "ollama" else "GROQ_MODEL"),
              "git_commit": _sh("git", "rev-parse", "--short", "HEAD"),
              "git_dirty": bool(_sh("git", "status", "--porcelain", "--untracked-files=no")),
              "prompts_sha256": hashlib.sha256(prompts.encode()).hexdigest()[:16],
              "requests": len(REQUESTS)}
    base.with_suffix(".config.json").write_text(json.dumps(config, indent=2))
    rows = []
    started = time.monotonic()
    with open(base.with_suffix(".jsonl"), "w", encoding="utf-8") as out:
        for language in drafting.LANGUAGES:
            for delivery in drafting.DELIVERY:
                rows += run_case(language, delivery, n, out)
    text = report(rows)
    base.with_suffix(".md").write_text(text + "\n")
    print(text)
    print(f"\n{len(rows)} drafts in {time.monotonic() - started:.0f}s → {base}.jsonl")
    if not all(r["exact"] for r in rows):
        sys.exit("a finished document didn't match its request: a bug in the code, not the model")


if __name__ == "__main__":
    main()
