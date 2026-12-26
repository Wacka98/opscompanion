"""User feedback: thumbs up or down on an answer, sent to Phoenix as a `user_feedback`
span annotation on the turn's chat.turn span, and kept with the turn.

Here: the annotation and the request (no Phoenix server), the chat.turn span, and the
widget (Streamlit AppTest). Storage and the app's turn run are in test_threads.py.
"""
import json

import httpx
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from opscompanion.telemetry import feedback, observability

SPAN = "5e0c49b97286e01a"


# ---------- the annotation ----------
def test_votes_become_labels_and_scores():
    assert feedback.annotation(SPAN, "up") == {
        "span_id": SPAN, "name": "user_feedback", "annotator_kind": "HUMAN",
        "result": {"label": "up", "score": 1.0}}
    assert feedback.annotation(SPAN, "down")["result"] == {"label": "down", "score": 0.0}
    assert feedback.annotation(SPAN, "withdrawn")["result"] == {"label": "withdrawn"}


def test_a_comment_is_kept_on_a_thumbs_down_only_tidied_and_capped():
    down = feedback.annotation(SPAN, "down", "  MG row\n doesn't   match  ")["result"]
    assert down["explanation"] == "MG row doesn't match"
    assert "explanation" not in feedback.annotation(SPAN, "up", "great")["result"]
    assert len(feedback.annotation(SPAN, "down", "x" * 900)["result"]["explanation"]) == feedback.COMMENT_MAX


def test_an_unknown_vote_is_refused():
    with pytest.raises(ValueError):
        feedback.annotation(SPAN, "meh")
    with pytest.raises(ValueError):
        feedback.send(SPAN, "meh")


@pytest.mark.parametrize("env, url", [
    ({}, "http://localhost:6006"),
    ({"PHOENIX_COLLECTOR_ENDPOINT": "http://phoenix:4317"}, "http://phoenix:6006"),
    ({"PHOENIX_COLLECTOR_ENDPOINT": "http://phoenix:4317", "PHOENIX_BASE_URL": "http://px:9/"}, "http://px:9"),
])
def test_phoenix_address(monkeypatch, env, url):
    for k in ("PHOENIX_BASE_URL", "PHOENIX_COLLECTOR_ENDPOINT"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert feedback.phoenix_base_url() == url


# ---------- sending ----------
def _client(handler):
    return httpx.Client(base_url="http://phoenix:6006", transport=httpx.MockTransport(handler))


def test_send_posts_one_annotation():
    seen = []

    def handler(request):
        seen.append((request.method, request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"data": []})

    assert feedback.send(SPAN, "down", "MG row is wrong", client=_client(handler)) is True
    assert seen == [("POST", "/v1/span_annotations", {"data": [feedback.annotation(SPAN, "down", "MG row is wrong")]})]


@pytest.mark.parametrize("handler", [
    lambda request: httpx.Response(500),
    lambda request: (_ for _ in ()).throw(httpx.ConnectError("refused")),
])
def test_phoenix_down_or_failing_never_raises(handler):
    assert feedback.send(SPAN, "up", client=_client(handler)) is False


def test_send_carries_the_phoenix_api_key(monkeypatch):
    seen = []

    def handler(request):
        seen.append(request.headers.get("authorization"))
        return httpx.Response(200, json={"data": []})

    monkeypatch.setenv("PHOENIX_API_KEY", "k-123")
    assert feedback.send(SPAN, "up", client=_client(handler)) is True
    assert seen == ["Bearer k-123"]


def test_send_without_key_sends_no_authorization(monkeypatch):
    seen = []

    def handler(request):
        seen.append(request.headers.get("authorization"))
        return httpx.Response(200, json={"data": []})

    monkeypatch.delenv("PHOENIX_API_KEY", raising=False)
    assert feedback.send(SPAN, "up", client=_client(handler)) is True
    assert seen == [None]


def test_no_span_sends_nothing():
    def handler(request):
        raise AssertionError("no request expected")
    assert feedback.send(None, "up", client=_client(handler)) is False


# ---------- the chat.turn span ----------
@pytest.fixture
def app_spans(monkeypatch):
    exporter, provider = InMemorySpanExporter(), TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(observability, "_tracer", lambda: provider.get_tracer("test"))
    return exporter, provider


def test_turn_span_yields_its_id_and_carries_the_ids(app_spans):
    exporter, _ = app_spans
    with observability.turn_span("tenant-a", "thread-1") as span_id:
        pass
    (span,) = exporter.get_finished_spans()
    assert span.name == "chat.turn" and span_id == format(span.context.span_id, "016x")
    assert (span.attributes["user.id"], span.attributes["session.id"]) == ("tenant-a", "thread-1")


def test_the_graph_run_nests_under_the_turn_span(app_spans):
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda
    from langgraph.graph import END, START, MessagesState, StateGraph
    from openinference.instrumentation.langchain import LangChainInstrumentor

    exporter, provider = app_spans
    instrumentor = LangChainInstrumentor()
    instrumentor.instrument(tracer_provider=provider)
    try:
        g = StateGraph(MessagesState)
        g.add_node("agent", lambda s: {"messages": [RunnableLambda(lambda _: AIMessage("hi")).invoke("q")]})
        g.add_edge(START, "agent")
        g.add_edge("agent", END)
        with observability.turn_span("tenant-a", "thread-1") as span_id:
            list(g.compile().stream({"messages": []}))
    finally:
        instrumentor.uninstrument()
    spans = exporter.get_finished_spans()
    turn = next(s for s in spans if s.name == "chat.turn")
    assert {s.context.trace_id for s in spans} == {turn.context.trace_id}   # one trace per turn
    (graph,) = [s for s in spans if s.name == "LangGraph"]
    assert format(graph.parent.span_id, "016x") == span_id


def test_without_tracing_there_is_no_span_id():
    with observability.turn_span("tenant-a", "thread-1") as span_id:
        assert span_id is None


# ---------- the widget ----------
def _page():
    import streamlit as st
    from ui.feedback import render_feedback

    ss = st.session_state
    if "turns" not in ss:
        ss.tenant_id, ss.thread_id = "0b6c7a3e-2f1d-4c5b-9a8e-7d6f5e4c3b2a", "thread-1"
        ss.turns = [{"role": "user", "content": "q"},
                    {"role": "assistant", "content": "answer", "checkpoint_id": "cp1",
                     "span_id": "5e0c49b97286e01a", "feedback": ss.get("preset")},
                    {"role": "assistant", "content": "old answer", "checkpoint_id": "cp0"}]
    render_feedback(1, ss.turns[1])
    render_feedback(2, ss.turns[2])  # saved before feedback existed: no span, no buttons


@pytest.fixture
def page(monkeypatch):
    from streamlit.testing.v1 import AppTest
    import ui.feedback as ui_feedback

    sent, kept = [], []
    monkeypatch.setattr(feedback, "send", lambda span_id, vote, comment="": sent.append((span_id, vote, comment)) or True)

    class Store:
        def set_feedback(self, thread_id, checkpoint_id, rec):
            from opscompanion.memory.memory_store import current_tenant
            current_tenant()  # like the real store: a callback must set the tenant first
            kept.append((thread_id, checkpoint_id, dict(rec)))

    monkeypatch.setattr(ui_feedback, "store", lambda: Store())

    def make(preset=None):
        at = AppTest.from_function(_page, default_timeout=30)
        if preset:
            at.session_state["preset"] = preset
        return at.run()
    return make, sent, kept


def test_thumbs_up_is_sent_and_kept(page):
    make, sent, kept = page
    at = make()
    assert len(at.feedback) == 1          # none under the answer without a span
    at.feedback[0].set_value(1).run()
    assert sent == [(SPAN, "up", "")]
    assert kept == [("thread-1", "cp1", {"vote": "up", "comment": "", "commented": False, "sent": True})]
    assert any("Thanks for the feedback" in c.value for c in at.caption)


def test_thumbs_down_then_a_comment_replaces_the_vote(page):
    make, sent, kept = page
    at = make()
    at.feedback[0].set_value(0).run()
    assert sent == [(SPAN, "down", "")]
    at.text_input[0].input("MG row doesn't match the data")
    at.button[0].click().run()
    assert sent[-1] == (SPAN, "down", "MG row doesn't match the data")
    assert kept[-1][2] == {"vote": "down", "comment": "MG row doesn't match the data",
                           "commented": True, "sent": True}
    assert len(at.text_input) == 0       # the comment box closes once sent


def test_a_saved_vote_shows_again_when_the_conversation_is_reopened(page):
    make, sent, _ = page
    at = make(preset={"vote": "down", "comment": "x", "commented": True, "sent": True})
    assert at.feedback[0].value == 0 and len(at.text_input) == 0 and sent == []


def test_clearing_a_vote_withdraws_it(page):
    make, sent, kept = page
    at = make(preset={"vote": "up", "comment": "", "commented": False, "sent": True})
    at.feedback[0].set_value(None).run()
    assert sent == [(SPAN, "withdrawn", "")] and kept[-1][2]["vote"] == "withdrawn"
