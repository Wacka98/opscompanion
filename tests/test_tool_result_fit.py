"""TOOL_RESULT_FIT: typical tool results fit whole; a cut result doesn't invite another call."""
import json

from opscompanion.graph import MAX_TOOL_RESULT_CHARS, TOOL_RESULT_FIT_CHARS, _truncate_tool_content
from opscompanion.settings import enabled


def rows(n):
    return json.dumps([{"seller_id": f"{i:032x}", "state": "SP", "total_orders": 33, "avg_delay_days": -23.8,
                        "late_pct": 0.0, "avg_review_score": 5.0, "reviewed_orders": 33, "quality_tier": "TIER_1"}
                       for i in range(n)])


TOP10 = rows(10)


def test_top10_is_between_the_two_caps():
    assert MAX_TOOL_RESULT_CHARS < len(TOP10) <= TOOL_RESULT_FIT_CHARS


def test_off_cuts_top10_and_invites_a_narrower_call(monkeypatch):
    monkeypatch.setenv("TOOL_RESULT_FIT", "0")
    out = _truncate_tool_content(TOP10)
    assert out != TOP10 and "Ask a narrower question" in out


def test_on_keeps_top10_whole(monkeypatch):
    monkeypatch.setenv("TOOL_RESULT_FIT", "1")
    assert _truncate_tool_content(TOP10) == TOP10


def test_on_cut_note_does_not_invite_another_call(monkeypatch):
    monkeypatch.setenv("TOOL_RESULT_FIT", "1")
    big = rows(20)
    out = _truncate_tool_content(big)
    assert len(big) > TOOL_RESULT_FIT_CHARS and out.startswith(big[:100])
    assert "Ask a narrower question" not in out and "don't call the tool again" in out
    body = out.split("\n[... truncated")[0]
    assert json.loads(body)        # still a valid JSON list of whole rows


def test_explicit_max_chars_still_honoured(monkeypatch):
    monkeypatch.setenv("TOOL_RESULT_FIT", "1")
    assert _truncate_tool_content("x" * 50, max_chars=100) == "x" * 50


def test_tool_result_fit_off_by_default(monkeypatch):
    monkeypatch.delenv("TOOL_RESULT_FIT", raising=False)
    assert not enabled("TOOL_RESULT_FIT")
