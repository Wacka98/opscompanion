from opscompanion.guardrails.guardrails import validate_tool_input


@validate_tool_input
def dummy(seller_id: "str | int" = "") -> str:
    return f"{seller_id!r} ({type(seller_id).__name__})"


def test_int_coerced_to_str():
    result = dummy(seller_id=12345)
    assert "str" in result


def test_str_left_unchanged():
    result = dummy(seller_id="abc")
    assert "'abc'" in result