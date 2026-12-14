import os
from contextlib import contextmanager


def setup_tracing():
    """Send traces to Phoenix. Callers start tracing before graph.py loads .env, so load it
    here: Phoenix needs PHOENIX_API_KEY, which phoenix.otel sends as a Bearer token."""
    from dotenv import load_dotenv
    load_dotenv()
    from phoenix.otel import register
    from openinference.instrumentation.langchain import LangChainInstrumentor

    tracer_provider = register(
        project_name="opscompanion",
        endpoint=os.environ.get(
            "PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:4317"
        ),
    )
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
