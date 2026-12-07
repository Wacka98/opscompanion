"""SAVE_REPAIR: wider save-claim detection and the save_claim_needs_tool repair."""
import pytest

from opscompanion.guardrails.guardrails import _makes_save_claim, verify_response

Q28 = "Got it—I’ll record that seller **4a3ca9315b744ce9f8e9374361493884** is deprioritized."
SAVED = {"M1": {"tool_name": "save_memory", "args": {"content": "x"}, "content": "saved"}}

CLAIMS = [
    Q28,
    "Got it—I'll record that seller 4a3ca9315b744ce9f8e9374361493884 is deprioritized.",
    "I'll remember that for next time.",
    "I will remember that you prefer weekly summaries.",
    "I'll make a note of that.",
    "I'll note that down.",
    "I'll keep that in mind going forward.",
    "Noted.",
    "**Noted.** Category 5 is out of scope.",
    "Noted — seller X is deprioritized.",
    "Got it, recorded!",
    "I've saved that.",
    "I have recorded the change.",
    "I’ve noted that seller X is deprioritized.",
    "That's been saved to memory.",
    "Saved to memory: seller X is deprioritized.",
    "I'm saving this now.",
    "Understood. I'll save it so we can use it later.",
    "I'm going to store that preference.",
]

NOT_CLAIMS = [
    "Would you like me to save this to memory?",
    "Do you want me to remember this preference?",
    "If you'd like, I'll save that for later.",
    "I can save this to memory if you want.",
    "Shall I record that?",
    "Let me know if I should remember this.",
    "Nothing was saved to memory.",
    "This hasn't been saved to memory yet.",
    "I did not save anything.",
    "As noted above, revenue fell 12% in Q3 [T1].",
    "Orders recorded in 2017 totalled 45,101 [T1].",
    "Revenue, noted earlier, was flat.",
    "I'll note that revenue dropped 12% in Q3.",
    "Remember that delivery times vary by state.",
    "Note that the top seller is in SP.",
    "The seller saved 10% on freight.",
    "I'll check the latest reviews for that seller.",
    "Is this saved to memory?",
    "Recorded deliveries averaged 12 days.",
    "No prior decisions about these sellers have been recorded in memory.",
    "- No prior decisions or notes about supplier quality are stored in memory.",
    "Consider the backup supplier **cc419e0650a3c5ba77189a1882b7556a** (saved in memory) as an alternative.",
    "*(Your team now covers SP – recorded in memory)*",
]


@pytest.mark.parametrize("text", CLAIMS)
def test_wide_pattern_flags_claims(text):
    assert _makes_save_claim(text)


@pytest.mark.parametrize("text", NOT_CLAIMS)
def test_wide_pattern_ignores_offers_negations_and_data(text):
    assert not _makes_save_claim(text)


def test_save_repair_flags_unbacked_claim(monkeypatch):
    monkeypatch.setenv("SAVE_REPAIR", "1")
    r = verify_response(Q28, {})
    assert r.false_save_claims
    names = [v["name"] for v in r.contract_violations]
    assert names == ["save_claim_needs_tool"]
    assert "save_memory" in r.contract_violations[0]["repair"]


def test_save_repair_accepts_claim_with_save_memory(monkeypatch):
    monkeypatch.setenv("SAVE_REPAIR", "1")
    r = verify_response(Q28, SAVED)
    assert not r.false_save_claims
    assert not any(v["name"] == "save_claim_needs_tool" for v in r.contract_violations)


def test_save_repair_repairs_old_pattern_claims(monkeypatch):
    monkeypatch.setenv("SAVE_REPAIR", "1")
    r = verify_response("I have saved that for next time.", {})
    assert r.false_save_claims
    assert [v["name"] for v in r.contract_violations] == ["save_claim_needs_tool"]


def test_save_repair_off_by_default(monkeypatch):
    monkeypatch.delenv("SAVE_REPAIR", raising=False)
    r = verify_response(Q28, {})
    assert not r.false_save_claims
    assert not any(v["name"] == "save_claim_needs_tool" for v in r.contract_violations)
