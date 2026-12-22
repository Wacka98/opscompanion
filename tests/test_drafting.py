"""The draft rules on their own (actions/drafting.py): the agent's text with
placeholders, the template, filling in, and the finished document checked against the
approved values. No model, no database."""
from datetime import datetime
from decimal import Decimal

import pytest

from opscompanion.actions import drafting as d

V = d.Values(3, "P_BEL_2", "S_SP2_GOOD", "beleza_saude", 40, Decimal("30.00"))
WHEN = datetime(2026, 12, 22, 14, 5)
GOOD = ("Dear supplier,\n\nFor our request {request}, please send {quantity} units of product "
        "{product} from seller {seller}, at {unit_price} each, {total} in all. Please confirm "
        "the delivery date.\n\nKind regards")


@pytest.mark.parametrize("language", d.LANGUAGES)
def test_the_template_passes_its_own_checks(language):
    assert d.check_body(d.TEMPLATE[language]) == []
    text = d.document(d.TEMPLATE[language], V, language, "bob", WHEN)
    assert d.verify_document(text, V, language, "bob", WHEN) == []


def test_a_good_body_passes():
    assert d.check_body(GOOD) == []
    assert d.check_body(GOOD.replace("from seller {seller}", "({category}) from seller {seller}")) == []


@pytest.mark.parametrize("body, problem", [
    (GOOD.replace("{total}", "the total"), "missing"),
    (GOOD + " {quantity}", "repeated"),
    (GOOD + " {discount}", "unknown"),
    (GOOD + " {quantity", "unknown"),
    (GOOD + " { request }", "unknown"),
    (GOOD.replace("{quantity} units", "40 units") + " {quantity}", "figures"),
    (GOOD + " Delivery within 7 days.", "figures"),
    (GOOD + " Ship by 2027.", "figures"),
    (GOOD + " See https://example.com", "links"),
    (GOOD + " Write to sales@example.com", "links"),
    (GOOD + " <b>urgent</b>", "links"),
    (GOOD + " [portal](x)", "links"),
    (GOOD + " Visit olist.com", "links"),
    (GOOD + " `code`", "formatting"),
    (GOOD + " \x1b[31m", "formatting"),
    ("{request}{product}{seller}{quantity}{unit_price}{total}", "length"),
    (GOOD + " x" * 700, "length"),
    (GOOD + "\n" * 25, "length"),
    ("", "missing"),
])
def test_bad_bodies_are_caught(body, problem):
    assert problem in d.check_body(body)


def test_every_problem_has_a_message():
    assert set(d.MESSAGES) == {"missing", "repeated", "unknown", "figures", "links", "formatting", "length"}


def test_filling_in_the_approved_values():
    text = d.document(GOOD, V, "en", "bob", WHEN)
    assert text.startswith("PURCHASE ORDER DRAFT · Request 3\nApproved by bob on 2026-12-22\n")
    assert "please send 40 units of product P_BEL_2 from seller S_SP2_GOOD, at R$ 30.00 each, " \
           "R$ 1,200.00 in all" in text
    assert text.endswith("Draft only: nothing has been sent or ordered.")
    assert d.verify_document(text, V, "en", "bob", WHEN) == []


def test_portuguese_money():
    assert d.money(Decimal("1234.5"), "pt") == "R$ 1.234,50"
    assert d.money(Decimal("1234.5"), "en") == "R$ 1,234.50"


@pytest.mark.parametrize("change, problem", [
    (lambda t: t.replace("40 units", "400 units"), "figures"),
    (lambda t: t.replace("R$ 1,200.00", "R$ 1,250.00"), "value_missing:total"),
    (lambda t: t.replace("S_SP2_GOOD", "S_SP1_LATE"), "value_missing:seller"),
    (lambda t: t.replace("P_BEL_2", "P_BEL_3"), "value_missing:product"),
    (lambda t: t.replace("Dear supplier", "Dear supplier 9"), "figures"),
    (lambda t: t.replace("Approved by bob", "Approved by eve"), "frame"),
    (lambda t: t.replace("Draft only", "Sent"), "frame"),
])
def test_a_changed_document_is_caught(change, problem):
    text = change(d.document(GOOD, V, "en", "bob", WHEN))
    assert problem in d.verify_document(text, V, "en", "bob", WHEN)


def test_a_quantity_hidden_in_an_id_doesnt_count():
    v = d.Values(3, "P40", "S_SP2_GOOD", "beleza_saude", 40, Decimal("30.00"))
    body = GOOD.replace("{quantity} units", "some units").replace("{request}", "{request} {quantity}")
    text = d.document(body, v, "en", "bob", WHEN).replace("units of product P40", "units of product P40")
    assert d.verify_document(text, v, "en", "bob", WHEN) == []          # quantity still there once
    broken = d.document(GOOD, v, "en", "bob", WHEN).replace("40 units", "some units", 1)
    assert "value_missing:quantity" in d.verify_document(broken, v, "en", "bob", WHEN)


def test_a_code_fence_is_taken_off():
    assert d.strip_fence("```text\n" + GOOD + "\n```") == GOOD
    assert d.strip_fence("  " + GOOD + "  ") == GOOD


@pytest.mark.parametrize("row, record", [
    ({"seller_avg_delay": 3.2}, "late"), ({"seller_avg_delay": -15.2}, "early"),
    ({"seller_avg_delay": 0}, "early"), ({}, "unknown"), ({"seller_avg_delay": "x"}, "unknown"),
])
def test_the_delivery_record(row, record):
    assert d.delivery_record({"row": row}) == record
