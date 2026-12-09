import os
from contextlib import contextmanager


def setup_tracing():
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
