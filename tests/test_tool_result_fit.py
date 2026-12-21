"""Tool results up to 2,500 characters (a top-10 result) fit whole; a cut result doesn't
invite another call (TOOL_RESULT_FIT, built in since 21 Dec)."""
import json

from opscompanion.graph import TOOL_RESULT_FIT_CHARS, _truncate_tool_content


def rows(n):
    return json.dumps([{"seller_id": f"{i:032x}", "state": "SP", "total_orders": 33, "avg_delay_days": -23.8,
                        "late_pct": 0.0, "avg_review_score": 5.0, "reviewed_orders": 33, "quality_tier": "TIER_1"}
                       for i in range(n)])


TOP10 = rows(10)


def test_top10_is_kept_whole():
    assert len(TOP10) <= TOOL_RESULT_FIT_CHARS
    assert _truncate_tool_content(TOP10) == TOP10


def test_cut_note_does_not_invite_another_call():
    big = rows(20)
    out = _truncate_tool_content(big)
    assert len(big) > TOOL_RESULT_FIT_CHARS and out.startswith(big[:100])
    assert "Ask a narrower question" not in out and "don't call the tool again" in out
    body = out.split("\n[... truncated")[0]
    assert json.loads(body)        # still a valid JSON list of whole rows


def test_explicit_max_chars_still_honoured():
    assert _truncate_tool_content("x" * 50, max_chars=100) == "x" * 50
