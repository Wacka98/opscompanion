import os
from phoenix.otel import register
from openinference.instrumentation.langchain import LangChainInstrumentor


def setup_tracing():
    tracer_provider = register(
        project_name="opscompanion",
        endpoint=os.environ.get(
            "PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:4317"
        ),
    )
    LangChainInstrumentor().instrument(tracer_provider=tracer_provider)
    return tracer_provider