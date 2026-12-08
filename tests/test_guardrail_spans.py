"""Guardrail spans: ERROR only if a problem remains after the repair retry."""
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

import opscompanion.guardrails.guardrails as g

BROKEN = "Got it\u2014I'll record that seller 4a3ca9315b744ce9f8e9374361493884 is deprioritized."
FIXED = "Got it\u2014seller 4a3ca9315b744ce9f8e9374361493884 is deprioritized."
SAVED = {"M1": {"tool_name": "save_memory", "args": {"fact": "x"}, "content": "saved"}}


@pytest.fixture
def spans(monkeypatch):
    monkeypatch.setenv("SAVE_REPAIR", "1")
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(g, "tracer", provider.get_tracer("test"))

    def last():
        return exporter.get_finished_spans()[-1]
    return last


def test_default_marks_serious_issue_as_error(spans):
    g.verify_response(BROKEN, {})
    s = spans()
    assert s.status.status_code == StatusCode.ERROR
    assert s.attributes["evaluator.repair_requested"] is False
    assert "evaluator.repaired" not in s.attributes


def test_repairable_violation_is_not_an_error(spans):
    r = g.verify_response(BROKEN, {}, repair_available=True)
    assert [v["name"] for v in r.contract_violations] == ["save_claim_needs_tool"]
    s = spans()
    assert s.status.status_code != StatusCode.ERROR
    assert s.attributes["evaluator.repair_requested"] is True


def test_fixed_after_repair_lists_repaired_and_is_ok(spans):
    g.verify_response(FIXED, SAVED, repaired_from=["save_claim_needs_tool"])
    s = spans()
    assert s.status.status_code != StatusCode.ERROR
    assert list(s.attributes["evaluator.repaired"]) == ["save_claim_needs_tool"]


def test_still_broken_after_repair_is_error(spans):
    g.verify_response(BROKEN, {}, repaired_from=["save_claim_needs_tool"])
    s = spans()
    assert s.status.status_code == StatusCode.ERROR
    assert list(s.attributes["evaluator.repaired"]) == []


def test_clean_answer_without_repair_has_no_repaired_attribute(spans):
    g.verify_response(FIXED, SAVED)
    s = spans()
    assert s.status.status_code != StatusCode.ERROR
    assert "evaluator.repaired" not in s.attributes


def test_repair_unavailable_still_errors(spans):
    g.verify_response(BROKEN, {}, repair_available=False)
    assert spans().status.status_code == StatusCode.ERROR
