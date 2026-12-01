# test/test_guardrails.py
from guardrails import verify_response


def test_clean_answer_no_issues():
    r = verify_response(
        "Seller X has 12 late deliveries [T1].",
        {"T1": {"tool_name": "get_delivery_performance", "args": {}, "content": "..."}},
    )
    assert not r.has_issues


def test_orphaned_result_flagged():
    r = verify_response(
        "Seller X looks fine overall.",
        {"T1": {"tool_name": "get_delivery_performance", "args": {}, "content": "..."}},
    )
    assert r.orphaned_results == ["T1"]


def test_invalid_citation_flagged():
    r = verify_response(
        "Seller X has 12 late deliveries [T9].",
        {"T1": {"tool_name": "get_delivery_performance", "args": {}, "content": "..."}},
    )
    assert r.invalid_citations == ["T9"]


def test_false_save_claim_flagged():
    r = verify_response(
        "I've saved that for next time.",
        {"T1": {"tool_name": "check_stock_risk", "args": {}, "content": "..."}},
    )
    assert r.false_save_claims is True


def test_legitimate_save_claim_not_flagged():
    r = verify_response(
        "I've saved that for next time [M1].",
        {"M1": {"tool_name": "save_memory", "args": {}, "content": "..."}},
    )
    assert r.false_save_claims is False


def test_search_memory_no_hits_not_orphaned():
    r = verify_response(
        "No prior context found for this seller.",
        {"M1": {"tool_name": "search_memory", "args": {}, "content": "[]"}},
    )
    assert r.orphaned_results == []