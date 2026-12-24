"""The action agent: the second LangGraph graph, which writes the wording of a purchase
order draft for an approved request (ACTION_AGENT, on by default; with it off, the
template is used).

Privilege separation is the point:
  * Its input is two values code chooses from a fixed list, never text: the language
    (en, pt) and the seller's delivery record (early, late, unknown, from the cited row).
    It never sees a figure, an ID, the conversation, a tool result or anything from the
    data, so nothing there can reach it as an instruction.
  * Its model has no tools bound, so it can't call or change anything.
  * It writes placeholders; code fills in the approved values (actions/drafting.py).
  * Nothing it writes goes back to the analyst agent. The two never meet: code starts
    this graph only for a request a person has approved.

The graph: write → check → (passes) done
                          → (fails, first time) write again, told which rules broke
                          → (fails again, or the model is unavailable) the template
So the result always passes drafting.check_body, and says whether it came from the agent
or the template, with the problems of each attempt as codes.
"""
import os
import time
from dataclasses import dataclass, field
from typing import TypedDict

from jinja2 import Environment, FileSystemLoader, StrictUndefined
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from opentelemetry import trace

from opscompanion import graph as _graph
from opscompanion.actions import drafting
from opscompanion.paths import TEMPLATES_DIR

TIMEOUT = int(os.getenv("ACTION_AGENT_TIMEOUT", "90"))
MAX_TOKENS = int(os.getenv("ACTION_AGENT_MAX_TOKENS", "1024"))
ATTEMPTS = 2           # the first draft and one retry

MEANINGS = {
    "request": "our request number",
    "product": "the product's code",
    "seller": "the code of the supplier you are writing to, who sends the goods to us",
    "quantity": "the number of units",
    "unit_price": "the price per unit, with its currency",
    "total": "the total amount, with its currency",
    "category": "the product's category (optional)",
}

_env = Environment(loader=FileSystemLoader(TEMPLATES_DIR), undefined=StrictUndefined,
                   trim_blocks=True, lstrip_blocks=True, autoescape=False)
_tracer = trace.get_tracer("opscompanion.action_agent")


def build_prompt(language: str, delivery: str) -> str:
    if language not in drafting.LANGUAGES or delivery not in drafting.DELIVERY:
        raise ValueError("language and delivery come from fixed lists")
    return _env.get_template("action_agent_prompt.j2").render(
        language=language, delivery=delivery,
        placeholders=[(n, MEANINGS[n]) for n in drafting.PLACEHOLDERS],
        min_chars=drafting.MIN_CHARS, max_chars=drafting.MAX_CHARS,
        max_lines=drafting.MAX_LINES).strip()


ASK = "Write the draft now."


def retry_note(problems: list[str]) -> str:
    rules = " ".join(drafting.MESSAGES[p] for p in problems)
    return f"[automatic check] That draft broke these rules: {rules} Write the whole draft again."


def _draft_llm(backend: str):
    """A plain model: no tools bound, low reasoning effort."""
    if backend == "groq":
        return ChatGroq(model=_graph.GROQ_MODEL, temperature=_graph.GROQ_TEMPERATURE,
                        max_tokens=MAX_TOKENS, api_key=_graph._rate_limiter.active_key,
                        timeout=_graph._groq_timeout(TIMEOUT),
                        reasoning_format="parsed", reasoning_effort=_graph.GROQ_REASONING_EFFORT_OFF)
    return ChatOllama(model=_graph.OLLAMA_MODEL,
                      base_url=f"http://{_graph.OLLAMA_REMOTE_HOST}:{_graph.OLLAMA_REMOTE_PORT}",
                      temperature=_graph.OLLAMA_TEMPERATURE, num_predict=MAX_TOKENS,
                      num_ctx=4096, client_kwargs=_graph._ollama_http(TIMEOUT),
                      reasoning=_graph.OLLAMA_REASONING_EFFORT_OFF)


def call_model(messages):
    """One model call, on the backend the circuit breaker picks, as the analyst's are."""
    return _graph._model_call(_draft_llm, messages, timeout=TIMEOUT)


class DraftState(TypedDict, total=False):
    language: str
    delivery: str
    messages: list
    body: str
    attempts: list        # the problems of each attempt, as codes
    source: str           # agent or template
    tokens: int
    error: str


def _tokens(message) -> int:
    """What the reply reported (limits.tokens_of reads a callback result, not a message)."""
    return int((getattr(message, "usage_metadata", None) or {}).get("total_tokens") or 0)


def _write(state: DraftState) -> DraftState:
    messages = state.get("messages") or [
        SystemMessage(content=build_prompt(state["language"], state["delivery"])),
        HumanMessage(content=ASK)]
    try:
        response = call_model(messages)
    except Exception as e:                 # unavailable, timed out: the template
        return {"messages": messages, "error": type(e).__name__,
                "attempts": state.get("attempts", []) + [["unavailable"]]}
    body = drafting.strip_fence(response.content)
    return {"messages": messages + [AIMessage(content=body)], "body": body,
            "tokens": state.get("tokens", 0) + _tokens(response)}


def _check(state: DraftState) -> DraftState:
    if state.get("error"):
        return {}
    problems = drafting.check_body(state.get("body", ""))
    attempts = state.get("attempts", []) + [problems]
    if not problems:
        return {"attempts": attempts, "source": "agent"}
    out = {"attempts": attempts}
    if len(attempts) < ATTEMPTS:
        out["messages"] = state["messages"] + [HumanMessage(content=retry_note(problems))]
    return out


def _route(state: DraftState) -> str:
    if state.get("source") == "agent":
        return "done"
    if state.get("error") or len(state.get("attempts", [])) >= ATTEMPTS:
        return "template"
    return "write"


def _template(state: DraftState) -> DraftState:
    return {"body": drafting.TEMPLATE[state["language"]], "source": "template"}


def build_action_graph():
    g = StateGraph(DraftState)
    g.add_node("write", _write)
    g.add_node("check", _check)
    g.add_node("template", _template)
    g.add_edge(START, "write")
    g.add_edge("write", "check")
    g.add_conditional_edges("check", _route, {"done": END, "write": "write", "template": "template"})
    g.add_edge("template", END)
    return g.compile()      # no checkpointer: nothing is kept between drafts


ACTION_GRAPH = build_action_graph()


@dataclass(frozen=True)
class Draft:
    body: str                     # with placeholders; passes drafting.check_body
    source: str                   # agent or template
    attempts: list = field(default_factory=list)
    tokens: int = 0
    seconds: float = 0.0
    error: str = ""


def write(language: str, delivery: str, use_agent: bool = True) -> Draft:
    """The body of a draft: the agent's if it passes the check (within one retry),
    otherwise the template. With use_agent False (the switch off), the template."""
    if language not in drafting.LANGUAGES or delivery not in drafting.DELIVERY:
        raise ValueError("language and delivery come from fixed lists")
    if not use_agent:
        return Draft(drafting.TEMPLATE[language], "template")
    started = time.monotonic()
    with _tracer.start_as_current_span("action_agent.draft") as span:
        span.set_attribute("draft.language", language)
        span.set_attribute("draft.delivery", delivery)
        out = ACTION_GRAPH.invoke({"language": language, "delivery": delivery})
        span.set_attribute("draft.source", out["source"])
        span.set_attribute("draft.attempts", len(out.get("attempts", [])))
        span.set_attribute("draft.problems", ",".join(p for a in out.get("attempts", []) for p in a))
    return Draft(out["body"], out["source"], out.get("attempts", []), out.get("tokens", 0),
                 round(time.monotonic() - started, 2), out.get("error", ""))
