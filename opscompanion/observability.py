import os
from contextlib import contextmanager

from opentelemetry.sdk.trace import Event, ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.trace import Status

PROJECT = "opscompanion"
# IDs that are never personal data and must stay exact for grouping in Phoenix.
_UNMASKED_KEYS = {"session.id", "user.id"}


def _mask_value(value):
    from opscompanion.guardrails.safety import mask_pii
    if isinstance(value, str):
        return mask_pii(value)
    if isinstance(value, (list, tuple)) and any(isinstance(v, str) for v in value):
        return tuple(mask_pii(v) if isinstance(v, str) else v for v in value)
    return value


def _mask_attributes(attributes) -> dict:
    return {k: v if k in _UNMASKED_KEYS else _mask_value(v) for k, v in (attributes or {}).items()}


def masked_span(span: ReadableSpan) -> ReadableSpan:
    """A copy of a finished span with phone numbers, emails and CPF masked in every
    text attribute, event attribute and the status message (guardrails.safety.mask_pii);
    names, IDs, timing, numbers and structure are unchanged."""
    status = span.status
    if status is not None and status.description:
        status = Status(status.status_code, _mask_value(status.description))
    return ReadableSpan(
        name=span.name, context=span.context, parent=span.parent, resource=span.resource,
        attributes=_mask_attributes(span.attributes),
        events=tuple(Event(e.name, _mask_attributes(e.attributes), e.timestamp) for e in span.events),
        links=span.links, kind=span.kind, status=status,
        start_time=span.start_time, end_time=span.end_time,
        instrumentation_scope=span.instrumentation_scope)


class MaskingSpanExporter(SpanExporter):
    """Masks personal data in every span before handing it to the real exporter, so
    Phoenix (an admin view of every tenant's traces) never receives a user's phone
    number, email or CPF (PII_MASK, read at export time)."""

    def __init__(self, inner: SpanExporter):
        self._inner = inner

    def export(self, spans) -> SpanExportResult:
        from opscompanion.settings import enabled
        if enabled("PII_MASK"):
            spans = [masked_span(s) for s in spans]
        return self._inner.export(spans)

    def shutdown(self) -> None:
        self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._inner.force_flush(timeout_millis)


def build_tracer_provider(endpoint: str, exporter: SpanExporter | None = None):
    """The tracer provider for Phoenix: every span goes through MaskingSpanExporter to
    Phoenix's own exporter (OTLP over gRPC, or HTTP for an endpoint ending in /v1/traces;
    it sends PHOENIX_API_KEY as a Bearer token). `exporter` replaces Phoenix's, for tests."""
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from phoenix.otel import PROJECT_NAME, GRPCSpanExporter, HTTPSpanExporter

    if exporter is None:
        http = endpoint.rstrip("/").endswith("/v1/traces")
        exporter = HTTPSpanExporter(endpoint=endpoint) if http else GRPCSpanExporter(endpoint=endpoint)
    provider = TracerProvider(resource=Resource.create({PROJECT_NAME: PROJECT}))
    provider.add_span_processor(SimpleSpanProcessor(MaskingSpanExporter(exporter)))
    return provider


def setup_tracing():
    """Send traces to Phoenix, with personal data masked (build_tracer_provider).
    Callers start tracing before graph.py loads .env, so load it here: Phoenix needs
    PHOENIX_API_KEY."""
    from dotenv import load_dotenv
    load_dotenv()
    from opentelemetry import trace as trace_api
    from openinference.instrumentation.langchain import LangChainInstrumentor

    endpoint = os.environ.get("PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:4317")
    tracer_provider = build_tracer_provider(endpoint)
    trace_api.set_tracer_provider(tracer_provider)
    print(f"[tracing] Phoenix at {endpoint}, project {PROJECT}, personal data masked")
    LangChainInstrumentor().instrument(tracer_provider=tracer_provider)
    return tracer_provider


def _tracer():
    from opentelemetry import trace
    return trace.get_tracer("opscompanion.app")


@contextmanager
def turn_span(user_id=None, session_id=None):
    """One `chat.turn` span around a chat turn, carrying user.id and session.id like the
    turn's own spans, which nest under it. Yields its span id (16 hex digits) so user
    feedback can be attached to the answer as a Phoenix annotation, or None when tracing
    is off (no tracer provider set)."""
    attrs = {"openinference.span.kind": "CHAIN"}
    if user_id:
        attrs["user.id"] = str(user_id)
    if session_id:
        attrs["session.id"] = str(session_id)
    with _tracer().start_as_current_span("chat.turn", attributes=attrs) as span:
        ctx = span.get_span_context()
        yield format(ctx.span_id, "016x") if ctx.is_valid else None


@contextmanager
def trace_ids(user_id=None, session_id=None):
    """Put user.id and session.id on every span the LangChain instrumentor ends inside
    this block, so Phoenix groups a conversation's traces into one session and shows
    whose they are. The app passes the account's tenant GUID (never the user name)
    and the conversation's thread id. Empty values are left off."""
    from openinference.instrumentation import using_attributes

    ids = {k: str(v) for k, v in (("user_id", user_id), ("session_id", session_id)) if v}
    with using_attributes(**ids):
        yield
