"""Numeric grounding (opscompanion/guardrails/grounding.py): formats it must
understand, and a replay of the stored `fit` sweep that pins how noisy and how
blind it may be."""
import json
from pathlib import Path

import pytest

from opscompanion.guardrails.grounding import ungrounded_numbers

ROW = '[{"seller_id":"b1b3948701c5c72445495bd161b83a4c","late_pct":64.3,"avg_delay_days":-4.8,' \
      '"avg_review_score":4.8,"total_orders":4347,"total_revenue":472238.07,"units_sold":153}]'


@pytest.mark.parametrize("answer", [
    "Late orders: 64.3 % [T2]",                       # exact
    "about 64 % late",                                # rounded
    "review score 4.80",                              # trailing zero
    "4,347 orders and R$ 472,238.07",                 # comma thousands
    "4 347 orders and R$ 472 238.07",  # narrow no-break space thousands
    "$472 k revenue",                            # k suffix
    "early by –4.8 days",                        # en-dash minus
    "top 10 sellers, ranked #1 to #3",                # small whole numbers are not checked
    "seller b1b3948701c5c72445495bd161b83a4c [T12]",  # IDs and citation tags are not numbers
    "over the last 3650 days",                        # from the tool arguments
])
def test_grounded_formats(answer):
    checked, bad = ungrounded_numbers(answer, [ROW, '{"days_lookback": 3650}'])
    assert bad == [], (answer, bad)


@pytest.mark.parametrize("answer, flagged", [
    ("RJ is about 24 % of all orders", ["24"]),        # a share worked out wrongly (q38)
    ("average delivery time 12.8 days", ["12.8"]),     # a misread figure (q38)
    ("late rate 65.3 %", ["65.3"]),                    # off by one in the last digit
    ("$480 k revenue", ["480k"]),                      # abbreviation that doesn't match
])
def test_ungrounded_numbers_are_flagged(answer, flagged):
    assert ungrounded_numbers(answer, [ROW])[1] == flagged


def test_counts_only_numbers_it_checks():
    assert ungrounded_numbers("3 sellers, 64.3 % and 153 units", [ROW]) == (2, [])
    assert ungrounded_numbers("No data.", []) == (0, [])


# ---------- replay the stored `fit` sweep ----------
FIT = Path(__file__).resolve().parents[1] / "eval/results/v2_ollama_20261209_102204_fit.jsonl"
# (question, thinking, turn) of numeric slips confirmed by the judge check of run 0
CAUGHT_SLIPS = {("q38", False, 9), ("q38", True, 9), ("q38", True, 12), ("q40", False, 6)}


@pytest.mark.skipif(not FIT.exists(), reason="needs the stored fit sweep")
def test_replay_of_fit_sweep_stays_quiet_and_catches_the_known_slips():
    flagged, caught = 0, set()
    for line in FIT.read_text(encoding="utf-8").splitlines():
        run = json.loads(line)
        for i, turn in enumerate(run["turns"]):
            sources = [turn["turn_content"]]
            for ref in turn["tool_refs"].values():
                sources += [ref["content"], json.dumps(ref["args"])]
            _, bad = ungrounded_numbers(turn["final_answer"], sources)
            flagged += bool(bad)
            if bad and run["run"] == 0:
                caught.add((run["id"], run["thinking"], i))
    assert flagged <= 35, f"{flagged} of 1,070 answers flagged: the check got noisier"
    assert CAUGHT_SLIPS <= caught, f"missed: {CAUGHT_SLIPS - caught}"
