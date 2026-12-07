# test/test_guardrails.py
from opscompanion.guardrails.guardrails import verify_response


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

def test_reorder_advice_without_tool_flagged():
    r = verify_response(
        "Proceed with a reorder for cama_mesa_banho [T1].",
        {"T1": {"tool_name": "check_stock_risk", "args": {}, "content": "..."}},
    )
    assert r.unbacked_reorder is True
    assert r.has_issues


def test_reorder_advice_with_tool_not_flagged():
    r = verify_response(
        "Reorder 634 units from seller X [T1].",
        {"T1": {"tool_name": "suggest_reorder", "args": {}, "content": "..."}},
    )
    assert r.unbacked_reorder is False


def test_approximate_order_quantity_flagged():
    # Wording taken from a real q13 answer in the eval
    r = verify_response(
        "Consider ordering enough to cover sales (≈ 500 units) [T1].",
        {"T1": {"tool_name": "check_stock_risk", "args": {}, "content": "..."}},
    )
    assert r.unbacked_reorder is True


def test_answer_without_reorder_wording_not_flagged():
    r = verify_response(
        "Seller X has a late rate of 11% [T1].",
        {"T1": {"tool_name": "get_delivery_performance", "args": {}, "content": "..."}},
    )
    assert r.unbacked_reorder is False

def test_reorder_offer_not_flagged():
    r = verify_response(
        "Seller X is TIER_2 [T1].\n\nIf you need regional demand insights or "
        "reorder recommendations, let me know!",
        {"T1": {"tool_name": "analyze_supplier_quality", "args": {}, "content": "..."}},
    )
    assert r.unbacked_reorder is False


ASK = "Delivery performance for nonexistent-seller-id."
def _refs(seller):
    return {"T1": {"tool_name": "get_delivery_performance", "args": {"seller_id": seller, "state": ""}, "result": "[]"}}


def test_id_passthrough_flags_dropped_id(monkeypatch):
    monkeypatch.setenv("ID_PASSTHROUGH", "1")
    r = verify_response("No data found [T1].", _refs(""), question=ASK)
    assert "id_passthrough" in [v["name"] for v in r.contract_violations]


def test_id_passthrough_accepts_passed_id(monkeypatch):
    monkeypatch.setenv("ID_PASSTHROUGH", "1")
    r = verify_response("No data found [T1].", _refs("nonexistent-seller-id"), question=ASK)
    assert "id_passthrough" not in [v["name"] for v in r.contract_violations]


def test_id_passthrough_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("ID_PASSTHROUGH", "0")
    r = verify_response("No data found [T1].", _refs(""), question=ASK)
    assert "id_passthrough" not in [v["name"] for v in r.contract_violations]


def _data_refs():
    return {"T1": {"tool_name": "get_delivery_performance", "args": {"seller_id": "", "state": ""}, "result": "[]"}}


def test_citation_repair_flags_uncited_answer(monkeypatch):
    monkeypatch.setenv("CITATION_REPAIR", "1")
    r = verify_response("Average delay is 3 days.", _data_refs())
    assert "citations_missing" in [v["name"] for v in r.contract_violations]


def test_citation_repair_accepts_cited_answer(monkeypatch):
    monkeypatch.setenv("CITATION_REPAIR", "1")
    r = verify_response("Average delay is 3 days [T1].", _data_refs())
    assert "citations_missing" not in [v["name"] for v in r.contract_violations]


def test_citation_repair_ignores_memory_only_turns(monkeypatch):
    monkeypatch.setenv("CITATION_REPAIR", "1")
    refs = {"T1": {"tool_name": "search_memory", "args": {"query_text": "x"}, "result": "No relevant memories found"}}
    r = verify_response("Nothing saved about that yet.", refs)
    assert "citations_missing" not in [v["name"] for v in r.contract_violations]


def test_citation_repair_off_by_default(monkeypatch):
    monkeypatch.delenv("CITATION_REPAIR", raising=False)
    r = verify_response("Average delay is 3 days.", _data_refs())
    assert "citations_missing" not in [v["name"] for v in r.contract_violations]
