"""Personal data never reaches Phoenix: every span goes through MaskingSpanExporter
(opscompanion/observability.py) before Phoenix's exporter."""
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Status, StatusCode

from opscompanion.observability import build_tracer_provider

CPF, PHONE, EMAIL = "123.456.789-09", "+55 11 91234-5678", "maria@example.com"
SELLER = "6560211a19b47992c3666cc44a7e94c0"
TENANT = "3f2a1b9c-1234-4567-8901-234567890abc"


def _export(attributes, event=None, status=None):
    memory = InMemorySpanExporter()
    tracer = build_tracer_provider("http://localhost:4317", exporter=memory).get_tracer("t")
    with tracer.start_as_current_span("ChatOllama", attributes=attributes) as span:
        if event:
            span.add_event("exception", event)
        if status:
            span.set_status(status)
    (out,) = memory.get_finished_spans()
    return out


def test_personal_data_masked_in_attributes_lists_events_and_status():
    s = _export(
        {"input.value": f"Remember my phone is {PHONE}, email {EMAIL}, CPF {CPF}.",
         "llm.input_messages.0.message.content": f"call {PHONE}",
         "tags": (f"owner {EMAIL}", "ok"), "llm.token_count.total": 1234},
        event={"exception.message": f"bad CPF {CPF}"},
        status=Status(StatusCode.ERROR, f"failed for {EMAIL}"))
    assert s.attributes["input.value"] == "Remember my phone is [phone], email [email], CPF [id]."
    assert s.attributes["llm.input_messages.0.message.content"] == "call [phone]"
    assert s.attributes["tags"] == ("owner [email]", "ok")
    assert s.attributes["llm.token_count.total"] == 1234
    assert s.events[0].attributes["exception.message"] == "bad CPF [id]"
    assert s.status.description == "failed for [email]"


def test_ids_figures_and_span_identity_kept():
    text = f'[{{"seller_id":"{SELLER}","late_pct":64.3,"total_orders":14}}] 2017-2018'
    s = _export({"output.value": text, "session.id": TENANT, "user.id": TENANT})
    assert s.attributes["output.value"] == text
    assert s.attributes["session.id"] == TENANT and s.attributes["user.id"] == TENANT
    assert s.name == "ChatOllama" and s.context.is_valid and s.end_time >= s.start_time
    assert s.resource.attributes["openinference.project.name"] == "opscompanion"


def test_pii_mask_off_exports_raw(monkeypatch):
    monkeypatch.setenv("PII_MASK", "0")
    assert _export({"input.value": f"call {PHONE}"}).attributes["input.value"] == f"call {PHONE}"
