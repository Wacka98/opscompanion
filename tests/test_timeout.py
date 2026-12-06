import time
import pytest
from opscompanion.graph import _invoke_with_hard_timeout


class _Slow:
    def invoke(self, messages):
        time.sleep(2)
        return "late"


class _Fast:
    def invoke(self, messages):
        return "ok"


def test_slow_call_times_out():
    with pytest.raises(TimeoutError):
        _invoke_with_hard_timeout(_Slow(), [], timeout=0.5)


def test_fast_call_returns_result():
    assert _invoke_with_hard_timeout(_Fast(), [], timeout=5) == "ok"